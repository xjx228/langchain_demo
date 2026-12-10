import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from pydantic import SecretStr

load_dotenv()

# 指定已有的向量数据库
embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

api_key = os.getenv("MODEL_API_KEY")
if not api_key:
    raise RuntimeError("未读取到 MODEL_API_KEY，请检查 .env 文件")

llm = ChatOpenAI(
    base_url=os.getenv("MODEL_API_BASE_URL", "http://your-llm-gateway:9180/v1"),
    api_key=SecretStr(api_key),
    model=os.getenv("MODEL_API_MODEL", "deepseek-flash"),
)

# 创建检索器
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

prompt = PromptTemplate.from_template("请根据资料 {context} 回答问题：{input}")#提示词模板

# 用于格式化 retriever 检索到的数据
def format_docs(docs):
    return "\n".join(doc.page_content for doc in docs)

# 创建 RAG 链
rag_chain = {"context": retriever | format_docs, "input": RunnablePassthrough()} | prompt | llm

# 调用 RAG 链
response = rag_chain.invoke("爱因斯坦的国籍是什么？")

# 打印
print(f"💡 {response.content}")
