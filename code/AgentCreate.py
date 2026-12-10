import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    base_url=os.getenv("MODEL_API_BASE_URL", "http://your-llm-gateway:9180/v1"),  # 大模型 API 服务地址
    api_key=os.getenv("MODEL_API_KEY"),  # 用于身份验证的密钥
    model=os.getenv("MODEL_API_MODEL", "deepseek-flash"),  # 大模型名称
)

# 创建 Agent (暂时不给工具，让它先简单对话)
agent = create_agent(
    model=llm,
    tools=[],  # 先不给工具
    system_prompt="你是一个友好的助手，用中文回答。 ",
)

# 运行 Agent
response = agent.invoke({"messages": HumanMessage(content="你好！请介绍一下你自己")})

print(response["messages"])
print(response["messages"][-1].content)
