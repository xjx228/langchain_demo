from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------- 1. 加载文档 ----------
loader = TextLoader("einstein.txt", encoding="utf-8")
docs = loader.load()
print("✅ 文档加载完成")

# ---------- 2. 分割文档 ----------
text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = text_splitter.split_documents(docs)
print(f"✅ 文档分割完成，共 {len(chunks)} 块")

# ---------- 3. 存储：创建嵌入模型 + 存入向量数据库 ----------
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")   # 创建嵌入模型（确保已用 ollama）
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)
print("✅ 向量数据库创建完成")

# ---------- 4. 简单验证 ----------
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})    # 创建检索器，返回 top 3 结果
results = retriever.invoke("爱因斯坦")
print(f"✅ 检索测试成功，返回 {len(results)} 条结果")

for i, doc in enumerate(results, 1):  # 从 1 开始计数
    print(f"块{i}: {doc.page_content[:60]}...")
    print(f"完整长度: {len(doc.page_content)} 字符\n")
