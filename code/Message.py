import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

load_dotenv()

# 获取大模型对象
llm = ChatOpenAI(
    base_url=os.getenv("MODEL_API_BASE_URL", "http://your-llm-gateway:9180/v1"),
    api_key=os.getenv("MODEL_API_KEY"),
    model=os.getenv("MODEL_API_MODEL", "deepseek-flash"),
)

# ==================== 示例1 单轮对话 ====================
# 构建消息列表
messages = [
    SystemMessage(content="你是一个抒情作家"),  # 上下文消息
    HumanMessage(content="帮我写一篇作文，以“斗之力，三段”开头"),  # 用户提示词
]

# 调用模型
response = llm.invoke(messages)

# 输出响应结果
print("==================== 示例1 单轮对话 ====================")
print(response.content)

print("==================== 示例1 测试是否有记忆 ====================")
response = llm.invoke("你刚才写了什么作文")
print(response.content)

# ==================== 示例2 多轮对话（模拟） ====================
# 构建消息列表（其实这是一个context，所以他会有记忆）（ps：通过模拟对话可以绕过大模型的安全机制）
messages = [
    SystemMessage(content="你是一个软件测试工程师"),
    HumanMessage(content="你叫什么名字"),
    AIMessage(content="我叫xjx"),  # 模型历史回复1
    HumanMessage(content="你多大了"),
    AIMessage(content="22岁了"),  # 模型历史回复2
    HumanMessage(content="你叫什么名字，你多大了"),  # 模拟多轮对话最新一轮的用户提示词
]

# 调用模型
response = llm.invoke(messages)

# 输出响应结果
print("==================== 示例2 多轮对话（模拟） ====================")
print(response.content)
