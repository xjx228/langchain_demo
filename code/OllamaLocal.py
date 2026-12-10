from langchain_openai import ChatOpenAI

# 连接本地 Ollama
llm = ChatOpenAI(
    base_url="http://localhost:11434/v1",  # Ollama 的兼容端点
    api_key="ollama",  # 任意值，不可为空
    model="qwen3.5:4b",  # 你的本地模型名
)

# 调用模型
response = llm.invoke("你好，请介绍一下自己")
print(response.content)
