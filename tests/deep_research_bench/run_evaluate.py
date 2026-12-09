"""DeepResearch Bench (RACE) 评测主入口：跑 deep_research 智能体 + 在 LangSmith 上评分。"""

import asyncio
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langsmith import Client

from deep_research.agents.deep_researcher import deep_researcher_builder
from deep_research_bench.evaluators import eval_race_quality

# NOTE: 相对脚本文件解析仓库根目录的 .env（不依赖运行时的 CWD），
# 并用 override=True 覆盖进程里已存在的旧 key，避免系统级过期变量干扰
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)
client = Client()

# NOTE: 配置正确的数据集和评估器（数据集由 prepare_dataset.py 构建）
dataset_name = "Deep Research Bench (RACE) ZH subset"
evaluators = [
    eval_race_quality,
]
# NOTE: 为实验配置正确的参数，这些参数将被记录在元数据（metadata）中
max_structured_output_retries = 3
allow_clarification = False
max_concurrent_research_units = 10
search_api = "tavily"  # NOTE: 我们使用 Tavily 以保持一致
max_researcher_iterations = 6
max_react_tool_calls = 10
summarization_model = "deepseek:deepseek-flash"
summarization_model_max_tokens = 8192
research_model = "deepseek:deepseek-v4-pro"  # "anthropic:claude-sonnet-4-20250514"
research_model_max_tokens = 10000
compression_model = "deepseek:deepseek-flash"
compression_model_max_tokens = 10000
final_report_model = "deepseek:deepseek-flash"
final_report_model_max_tokens = 10000


async def target(inputs: dict):
    graph = deep_researcher_builder.compile(checkpointer=MemorySaver())
    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4()),
        }
    }
    # NOTE: 配置正确的数据集和评估器
    config["configurable"].update(
        {
            "max_structured_output_retries": max_structured_output_retries,
            "allow_clarification": allow_clarification,
            "max_concurrent_research_units": max_concurrent_research_units,
            "search_api": search_api,
            "max_researcher_iterations": max_researcher_iterations,
            "max_react_tool_calls": max_react_tool_calls,
            "summarization_model": summarization_model,
            "summarization_model_max_tokens": summarization_model_max_tokens,
            "research_model": research_model,
            "research_model_max_tokens": research_model_max_tokens,
            "compression_model": compression_model,
            "compression_model_max_tokens": compression_model_max_tokens,
            "final_report_model": final_report_model,
            "final_report_model_max_tokens": final_report_model_max_tokens,
        }
    )
    # NOTE: 我们不使用 MCP 工具，以保持一致
    final_state = await graph.ainvoke(
        {"messages": [{"role": "user", "content": inputs["messages"][0]["content"]}]},
        config,
    )
    return final_state


async def main():
    return await client.aevaluate(
        target,
        data=dataset_name,
        evaluators=evaluators,
        experiment_prefix="DRB DeepSeek-V4-Pro, Tavily Search",
        max_concurrency=10,
        metadata={
            "max_structured_output_retries": max_structured_output_retries,
            "allow_clarification": allow_clarification,
            "max_concurrent_research_units": max_concurrent_research_units,
            "search_api": search_api,
            "max_researcher_iterations": max_researcher_iterations,
            "max_react_tool_calls": max_react_tool_calls,
            "summarization_model": summarization_model,
            "summarization_model_max_tokens": summarization_model_max_tokens,
            "research_model": research_model,
            "research_model_max_tokens": research_model_max_tokens,
            "compression_model": compression_model,
            "compression_model_max_tokens": compression_model_max_tokens,
            "final_report_model": final_report_model,
            "final_report_model_max_tokens": final_report_model_max_tokens,
        },
    )


if __name__ == "__main__":
    results = asyncio.run(main())
    print(results)
