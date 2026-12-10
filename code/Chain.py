import os

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

llm = ChatOpenAI(
    base_url=os.getenv("MODEL_API_BASE_URL", "http://your-llm-gateway:9180/v1"),  # 大模型 API 服务地址
    api_key=os.getenv("MODEL_API_KEY"),  # 用于身份验证的密钥
    model=os.getenv("MODEL_API_MODEL", "deepseek-flash"),  # 大模型名称
)

parser = JsonOutputParser()
format_instructions = parser.get_format_instructions()

# 创建提示词模板
prompt = PromptTemplate.from_template(
    "请为英语单词 '{word}' 提供详细信息，包括：\n"
    "1. 中文含义（meaning）\n"
    "2. 英文例句（example）\n"
    "请以 JSON 格式返回，包含以下字段：meaning, example\n"  # 这句加上效果更好
    f"{format_instructions}" #以json格式返回
)

chain = prompt | llm | parser

# 获取用户输入
word = input("请输入一个英语单词：")

# 调用链
response = chain.invoke({"word": word})

# 输出结果
print(response)
