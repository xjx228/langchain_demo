import os

from dotenv import load_dotenv
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_openai import ChatOpenAI

load_dotenv()

# 连接大模型
llm = ChatOpenAI(
    base_url=os.getenv("MODEL_API_BASE_URL", "http://your-llm-gateway:9180/v1"),  # 大模型 API 服务地址
    api_key=os.getenv("MODEL_API_KEY"),  # 用于身份验证的密钥
    model=os.getenv("MODEL_API_MODEL", "deepseek-flash"),  # 大模型名称
)

# 创建历史记录对象
history = InMemoryChatMessageHistory()

while True:
    # 获取用户输入
    user_input = input("你: ")

    # 添加用户消息到历史
    history.add_user_message(user_input)

    # 调用模型（传入完整历史）
    response = llm.invoke(history.messages)

    # 添加AI 回复到历史
    history.add_ai_message(response.content)

    # 显示 AI 回复
    print(f"AI: {response.content}\n")
