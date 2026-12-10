import os

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI

load_dotenv()
# 获取用户输入
# name = input("姓名: ").strip()
# age = input("年龄: ").strip()
# dept = input("部门: ").strip()
# gender = input("性别: ").strip()

llm = ChatOpenAI(
    base_url=os.getenv("MODEL_API_BASE_URL", "http://your-llm-gateway:9180/v1"),
    api_key=os.getenv("MODEL_API_KEY"),
    model=os.getenv("MODEL_API_MODEL", "deepseek-flash"),
)

# 创建 JSON 解析器
parser = JsonOutputParser()

# 获取输出格式（会告诉模型输出 JSON）
format_instructions = parser.get_format_instructions()

# 构建提示词
prompt = (
    "请为人物 '暗黑弦卷心' 生成信息，包含以下字段：姓名、年龄、部门、性别，\n"
    f"{format_instructions}"
)

response = llm.invoke(prompt)

# 解析模型输出的 JSON 字符串为 python 字典（输出解析器解析后的结果）
parsed = parser.parse(response.content)

# 打印结果
print(parsed)
