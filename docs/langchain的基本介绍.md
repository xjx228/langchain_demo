# 2 LangChain

## 2.1 LangChain 总体介绍

### 关于 LangChain

- LLM 驱动的编程框架并不唯一，但 LangChain 是出现最早、目前最成熟的框架。
- LangChain 出现的意义，就是补全了 LLM 在**无法联网 / 调工具 / 连数据库 / 接知识库**等方面的短板。
- LangChain 的直观用途：把它和 JDBC 放在一起对比就清楚了 —— 见下图。

```mermaid
flowchart TD
    Java["Java 应用"]
    AI["AI 应用"]
    JDBC["JDBC"]
    LC["LangChain"]
    MySQL["mysql"]
    Oracle["oracle"]
    DB2["DB2"]
    OpenAI["openai"]
    DS["deepseek"]
    QW["qwen"]

    Java -.->|"可以，但不建议"| JDBC
    AI -.->|"可以，但不建议"| LC
    JDBC --> MySQL
    JDBC --> Oracle
    JDBC --> DB2
    LC --> OpenAI
    LC --> DS
    LC --> QW
```

> 对比关系：Java 应用直连各种数据库「可以但不建议」，所以中间加了 JDBC；
> AI 应用直连各大模型「可以但不建议」，所以中间加了 LangChain。
> 作用都是**屏蔽底层差异、统一调用方式**。
>
> 注：原文该处文字被浮层遮挡，此结论据架构图推得。

### 组成（广义）

广义上说，LangChain 系列的产品有三个：

| 产品 | 定位 | 说明 |
| --- | --- | --- |
| **LangChain** | 基础框架 | 包含 Model I/O、Chains、Memory、Tools、Agents、RAG 等核心组件 |
| **LangGraph** | 高级编排引擎 | 基于 LangChain，用来处理多 Agent 协作等复杂场景 |
| **LangSmith** | 运维平台 | 提供调试、测试、监控、部署等能力 |

### 典型的大模型应用开发场景

- **纯 Prompt 对话**：最基础的形式，只做提示词与模型交互。
- **Agent + 工具调用**：比如你的 Agent 能实时获取天气数据，并告诉你要不要带伞。
- **结合 RAG**：主要是为了解决**知识冻结**和**大模型幻觉**问题。
- **模型微调**：相比于 RAG，相当于把外挂的知识库**内化**了。

---

整理日期：2026-12-09
