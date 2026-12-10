import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv()

# 获取大模型对象
llm = ChatOpenAI(
    base_url=os.getenv("MODEL_API_BASE_URL", "http://your-llm-gateway:9180/v1"),
    api_key=os.getenv("MODEL_API_KEY"),
    model=os.getenv("MODEL_API_MODEL", "deepseek-flash"),
)

# 创建提示词模板
prompt_template = PromptTemplate.from_template(
    template="请将{name}打印出来并且将输入的内容翻译成英文：{input}"
)
name = input("请输入姓名: ").strip()
text = input("请输入要翻译的内容: ").strip()
# 使用*模板构建提示词*
prompt = prompt_template.format(name=name, input=text)

# 调用模型
response = llm.invoke(prompt)

# 输出响应结果
print(response.content)
