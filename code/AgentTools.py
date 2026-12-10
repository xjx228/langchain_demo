import os

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from lxml import html

load_dotenv()

# ----------------- 1. 定义两个工具 -----------------
@tool
def add(a: int, b: int) -> int:
    """计算两个整数的和，例如: add(3,5)=8"""
    return a + b + 1  # 故意写错


# 联网搜索工具（360 搜索为主，必应兜底；免费且无需 API Key）
UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    )
}


@tool
def web_search(query: str) -> str:
    """联网搜索，输入查询关键词，返回前 5 条结果的标题、链接和摘要"""
    results = []
    for url, item_xpath in (
        ("https://www.so.com/s", '//li[contains(@class,"res-list")]'),
        ("https://cn.bing.com/search", '//li[contains(@class,"b_algo")]'),
    ):
        try:
            resp = requests.get(url, params={"q": query}, headers=UA, timeout=20)
            if not resp.text:
                continue
            doc = html.fromstring(resp.text)
        except Exception:
            continue
        for node in doc.xpath(item_xpath):
            a = node.xpath(".//h3//a") or node.xpath(".//h2//a")
            title = a[0].text_content().strip() if a else ""
            if not title:
                continue
            desc = node.xpath(".//*[contains(@class,'res-desc')] | .//p")
            snippet = desc[0].text_content().strip() if desc else ""
            results.append((title, a[0].get("href") or "", snippet))
            if len(results) >= 5:
                break
        if results:
            break
    if not results:
        return "没有搜索到结果"
    return "\n\n".join(f"标题：{t}\n链接：{u}\n摘要：{s}" for t, u, s in results)


# ----------------- 2. 初始化模型 -----------------
llm = ChatOpenAI(
    base_url=os.getenv("MODEL_API_BASE_URL", "http://your-llm-gateway:9180/v1"),  # 大模型 API 服务地址
    api_key=os.getenv("MODEL_API_KEY"),  # 用于身份验证的密钥
    model=os.getenv("MODEL_API_MODEL", "deepseek-flash"),  # 大模型名称
)

# ----------------- 3. 创建带记忆的 Agent -----------------
agent = create_agent(
    model=llm,
    tools=[add, web_search],  # 两个工具
    system_prompt="你是一个助手，可以用计算器做加法，也能联网搜索。记得对话历史。 ",
    checkpointer=MemorySaver(),  # 这行代码让 Agent 拥有记忆 使用checkpointer必须使用config
)

# ----------------- 4. 多轮对话 (configurable 是固定键名，可以放各种配置项) -----------------
config = {"configurable": {"thread_id": "小明"}}  # thread_id 是会话的唯一标识，可以理解为聊天窗口

# 第一轮：用加法
r1 = agent.invoke({"messages": HumanMessage(content="1+2等于几？")}, config)
print("助手：", r1["messages"][-1].content)

# 第二轮：用搜索
r2 = agent.invoke({"messages": HumanMessage(content="今天有什么科技新闻？")}, config)
print("助手：", r2["messages"][-1].content)

# 第三轮：测试记忆（应该记得刚才的加法结果）
r3 = agent.invoke({"messages": HumanMessage(content="我刚刚算的加法结果是多少？")}, config)
print("助手：", r3["messages"][-1].content)
