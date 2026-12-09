# Deep Research 仓库概览

## 项目简介

Deep Research 是一个可配置的、完全开源的深度研究智能体，可跨多个模型提供商、搜索工具和 MCP（模型上下文协议）服务器工作。它支持自动化研究、并行处理以及全面的报告生成。

## 仓库结构

### 根目录

- `README.md` - 全面的项目文档，包含快速入门指南
- `pyproject.toml` - Python 项目配置与依赖
- `langgraph.json` - LangGraph 配置，定义主图（graph）入口点
- `LICENSE` - MIT 许可证
- `.env.example` - 环境变量模板（不被版本跟踪）

### 核心实现 (`src/deep_research/`)

- `agents/` - 主要的 LangGraph 实现（入口点：`deep_researcher`）
- `configs/configuration.py` - 配置管理与设置
- `schemas/` - 图状态定义与数据结构
- `prompts/` - 系统提示词与提示词模板
- `skills/` - 技能包
- `tools/` - 工具函数
- `utils/` - 辅助函数
- `files/` - 研究输出与示例文件

### 测试 (`tests/`)

- `run_evaluate.py` - 主评估脚本，配置为在深度研究基准（bench）上运行
- `evaluators.py` - 专门的评估函数
- `prompts.py` - 评估提示词与评估标准
- `pairwise_evaluation.py` - 对比评估工具
- `supervisor_parallel_evaluation.py` - 多线程评估

### 示例 (`examples/`)

- `arxiv.md` - ArXiv 研究示例
- `pubmed.md` - PubMed 研究示例
- `inference-market.md` - 推理市场分析示例

## 关键技术

- **LangGraph** - 工作流编排与图执行
- **LangChain** - LLM 集成与工具调用
- **Multiple LLM Providers** - 支持 OpenAI、Anthropic、Google、Groq、DeepSeek
- **Search APIs** - Tavily、OpenAI/Anthropic 原生搜索、DuckDuckGo、Exa
- **MCP Servers** - 模型上下文协议，用于扩展能力

## 开发命令

- `uvx langgraph dev` - 启动开发服务器，附带 LangGraph Studio
- `python tests/run_evaluate.py` - 运行全面的评估
- `ruff check` - 代码静态检查
- `mypy` - 类型检查

## 配置

所有设置均可通过以下方式进行配置：

- 环境变量 (`.env` 文件)
- LangGraph Studio 中的 Web UI
- 直接修改配置

关键设置包括模型选择、搜索 API 选择、并发限制，以及 MCP 服务器配置。
