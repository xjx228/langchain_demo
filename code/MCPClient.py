import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

SERVER = str(Path(__file__).with_name("mcp_server_sqlite.py"))
DB_PATH = str(Path(__file__).with_name("demo.db"))


async def main():
    # 使用 MCP 客户端加载工具
    client = MultiServerMCPClient(
        {
            "sqlite": {
                "command": sys.executable,  # 启动服务端的命令
                "args": [
                    SERVER,  # 服务端脚本
                ],
                "env": {"DB_PATH": DB_PATH},
                "transport": "stdio",  # 传输方式为本地进程通信
            }
        }
    )

    tools = await client.get_tools()
    print(f"加载了 {len(tools)} 个 SQLite 工具")

    llm = ChatOpenAI(
        base_url=os.getenv("MODEL_API_BASE_URL", "http://your-llm-gateway:9180/v1"),  # 大模型 API 服务地址
        api_key=os.getenv("MODEL_API_KEY"),  # 用于身份验证的密钥
        model=os.getenv("MODEL_API_MODEL", "deepseek-flash"),  # 大模型名称
    )

    agent = create_agent(
        model=llm,
        tools=tools,  # 使用 MCP 工具
        system_prompt="你是一个可以操作 SQLite 数据库的助手，使用工具查询数据。",
        checkpointer=MemorySaver(),  
    )

    # 同一个 thread_id 才算是同一个会话，第二轮才能接上第一轮
    config = {"configurable": {"thread_id": "sqlite-demo"}}

    # 调用 (需要 await)
    response1 = await agent.ainvoke(
        {"messages": [HumanMessage(content="查询数据库都有哪些表")]}, config
    )
    print(f"助手：{response1['messages'][-1].content}")

    # 第二轮：靠 checkpointer 记住上一轮，模型才知道“该表”指哪张表
    response2 = await agent.ainvoke(
        {"messages": [HumanMessage(content="查询该表中有哪些数据")]}, config
    )
    print(f"助手：{response2['messages'][-1].content}")

if __name__ == "__main__":
    asyncio.run(main())
