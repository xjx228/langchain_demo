import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# 获取大模型对象
llm = ChatOpenAI(
    base_url=os.getenv("MODEL_API_BASE_URL", "http://your-llm-gateway:9180/v1"),
    api_key=os.getenv("MODEL_API_KEY"),
    model=os.getenv("MODEL_API_MODEL", "deepseek-flash"),
)

# 调用模型
response = llm.invoke("你好，请简单介绍一下自己")

# 输出响应结果
print(response.content)
