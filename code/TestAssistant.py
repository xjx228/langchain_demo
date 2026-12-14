"""
软件测试 AI 问答助手
====================
用途
    把 docs/ 目录下所有 Markdown 笔记（LangChain 基础、Model I/O、Message、
    提示词模板、Memory、Chain、Agent、Tools/MCP、RAG、专有名词等）当作知识库，
    用 RAG 的方式回答你关于这些内容的提问。

原理（对应 docs/2.9 RAG-基本介绍.md）
    存入：加载 md → 按标题层级切分 → 二次切块 → Ollama 嵌入模型 → Chroma 向量库
    检索：用户问题 → 向量检索 top-k → 拼进 prompt → 大模型生成答案 → 同时显示来源

运行
    cd code
    uv run python TestAssistant.py            # 首次运行会自动建库，之后复用
    uv run python TestAssistant.py --rebuild  # 笔记更新后强制重建向量库

依赖
    ollama pull qwen3-embedding:0.6b    # 嵌入模型（本地，负责把文字转成向量）
    uv add langchain-chroma langchain-ollama langchain-openai python-dotenv
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# Windows 控制台默认是 GBK，直接 print 中文注释里的符号会报编码错误，这里统一成 UTF-8
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------- 路径配置 ----------------
BASE_DIR = Path(__file__).resolve().parent      # .../langchain_demo/code
PROJECT_DIR = BASE_DIR.parent                   # .../langchain_demo
DOCS_DIR = PROJECT_DIR / "docs"                 # 知识库：所有 md 笔记
DB_DIR = BASE_DIR / "test_kb_chroma"            # 向量库落盘位置（可加进 .gitignore）

# 读取 .env 里的自建模型配置：MODEL_API_BASE_URL / MODEL_API_KEY / MODEL_API_MODEL
load_dotenv(PROJECT_DIR / ".env")

# ---------------- 模型初始化 ----------------
# 嵌入模型：用 Ollama 跑在本地的 qwen3-embedding:0.6b，不上传任何数据
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")

# 对话模型：用 .env 里的自建服务（deepseek-flash），temperature=0 让回答更稳定
llm = ChatOpenAI(
    base_url=os.getenv("MODEL_API_BASE_URL"),
    api_key=os.getenv("MODEL_API_KEY"),
    model=os.getenv("MODEL_API_MODEL"),
    temperature=0,
)


def load_markdown_docs() -> list:
    """读取 docs/ 下所有 .md 文件，返回 Document 列表。

    这里不用 langchain-community 的 TextLoader（该包已停止维护，
    导入时会打 DeprecationWarning），直接 read_text 包成 Document 即可，
    metadata 里带上文件名，后面显示答案来源时要用到它。
    """
    docs = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        docs.append(
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata={"source": path.name},
            )
        )
    return docs


def split_docs(docs: list) -> list:
    """两级切分，兼顾「语义完整」和「块大小可控」。

    第一级：MarkdownHeaderTextSplitter 按 # / ## / ### 切，把标题写进 metadata。
            这样每个块都知道自己属于哪一节，检索结果不会断章取义。
    第二级：RecursiveCharacterTextSplitter 把过长的小节再切碎，
            避免一个块塞进几千字导致检索精度下降、也超过嵌入模型上限。
    """
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,  # 保留标题文字，块内容自带上下文
    )

    header_chunks = []
    for doc in docs:
        pieces = header_splitter.split_text(doc.page_content)
        for piece in pieces:
            # split_text 不会自动继承 source，这里手动补回去
            piece.metadata["source"] = doc.metadata.get("source", "")
        header_chunks.extend(pieces)

    chunker = RecursiveCharacterTextSplitter(
        chunk_size=600,          # 每块约 600 字符
        chunk_overlap=80,        # 相邻块重叠 80 字符，防止关键句被切断
        separators=["\n\n", "\n", "。", "；", " ", ""],
    )
    return chunker.split_documents(header_chunks)


def build_vectorstore() -> Chroma:
    """建库：加载 → 切分 → 向量化 → 落盘。只在首次运行或 --rebuild 时执行。"""
    docs = load_markdown_docs()
    if not docs:
        raise RuntimeError(f"{DOCS_DIR} 下没有找到任何 .md 笔记")
    print(f"📚 已加载 {len(docs)} 份笔记")

    chunks = split_docs(docs)
    print(f"✂️  切分为 {len(chunks)} 个知识块，正在向量化（首次约 10-30 秒）...")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_DIR),
    )
    print(f"✅ 向量库已建立：{DB_DIR}")
    return vectorstore


def load_or_build_vectorstore(rebuild: bool = False) -> Chroma:
    """有库就直接用，没库才建。保证第二次启动是秒开。"""
    exists = DB_DIR.exists() and any(DB_DIR.iterdir())
    if rebuild or not exists:
        return build_vectorstore()
    print(f"♻️  复用已有向量库：{DB_DIR}")
    return Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)


# ---------------- 组装问答链 ----------------
# prompt 里明确约束「只用资料回答」，这是抑制幻觉的关键
PROMPT = ChatPromptTemplate.from_template(
    """你是QA 团队的技术助手，擅长 LangChain 与大模型应用开发。

请严格依据下面提供的资料回答问题：
1. 资料里没有的内容，直接说「笔记里没有提到」，不要编造；
2. 涉及代码时，说明关键类名、方法名和参数；
3. 回答用简洁的中文，分点说明，不要啰嗦。

【资料】
{context}

【问题】
{input}
"""
)

# 把「资料」拼成一段文本，并在每块前面标出来源文件名，方便回答时追溯
def format_docs(docs: list) -> str:
    parts = []
    for doc in docs:
        source = doc.metadata.get("source", "未知来源")
        parts.append(f"【{source}】\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


# 生成链：context + input → prompt → llm → 纯文本
answer_chain = PROMPT | llm | StrOutputParser()

#主要函数
def ask(question: str, retriever) -> str:
    """单轮问答：先检索，再让模型基于检索结果作答，最后打印来源。"""
    # 1) 检索：从向量库里找最相关的 4 个知识块
    docs = retriever.invoke(question)

    # 2) 生成：把检索结果塞进 prompt，交给大模型
    answer = answer_chain.invoke(
        {"context": format_docs(docs), "input": question}
    )

    # 3) 打印来源，便于核对答案出自哪份笔记
    sources = []
    for doc in docs:
        name = doc.metadata.get("source", "未知")
        if name not in sources:
            sources.append(name)

    print(f"\n🤖 助手：{answer}")
    print(f"\n📎 参考笔记：{'、'.join(sources)}")
    return answer


def main() -> None:
    rebuild = "--rebuild" in sys.argv

    # 先探一次嵌入服务，避免建库到一半报连接错误，看不懂错在哪
    try:
        embeddings.embed_query("测试")
    except Exception as exc:
        print("❌ 连接本地 Ollama 失败，请先确认服务已启动：")
        print("   1) 开始菜单打开 Ollama，或在终端执行 ollama serve")
        print("   2) ollama pull qwen3-embedding:0.6b")
        print(f"   错误详情：{exc}")
        return

    vectorstore = load_or_build_vectorstore(rebuild=rebuild)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    print("\n" + "=" * 56)
    print(" 软件测试 AI 问答助手（知识库 = docs/ 全部笔记）")
    print(" 输入问题回车提问，输入 exit / 退出 结束")
    print("=" * 56)

    while True:
        try:
            question = input("\n🧑 你问：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q", "退出"}:
            print("再见。")
            break

        try:
            ask(question, retriever)
        except Exception as exc:
            # 单次失败不退出循环，方便继续追问
            print(f"\n⚠️ 本次问答失败：{exc}")


if __name__ == "__main__":
    main()
