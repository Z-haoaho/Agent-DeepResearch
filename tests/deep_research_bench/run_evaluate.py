"""DeepResearch Bench (RACE) 评测主入口：跑 deep_research 智能体 + 在 LangSmith 上评分。"""

import asyncio
import uuid
from collections.abc import Iterable
from pathlib import Path

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langsmith import Client
from langsmith.schemas import Example

from deep_research.agents.deep_researcher import deep_researcher_builder
from deep_research_bench.evaluators import eval_race_quality

# NOTE: 相对脚本文件解析仓库根目录的 .env（不依赖运行时的 CWD），
# 并用 override=True 覆盖进程里已存在的旧 key，避免系统级过期变量干扰
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)
client = Client()

# NOTE: 配置正确的数据集和评估器（数据集由 prepare_dataset.py 构建）
dataset_name = "Deep Research Bench (RACE) ZH subset"
# Benchmark 任务 ID，不是 LangSmith example 的 UUID。
fixed_task_ids = (1, 8, 21, 31, 47)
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


def _select_fixed_examples(examples: Iterable[Example]) -> list[Example]:
    selected = {}
    topics: set[str] = set()
    for example in examples:
        task_id = (example.metadata or {}).get("id")
        if task_id not in fixed_task_ids:
            continue
        if task_id in selected:
            raise ValueError(f"LangSmith 数据集里有重复的任务 ID：{task_id}")
        topic = example.inputs.get("topic")
        if example.inputs.get("language") != "zh" or not topic or topic in topics:
            raise ValueError(f"任务 {task_id} 必须是中文，且所属领域不能重复。")
        if not {"answer", "criteria"}.issubset(example.outputs or {}):
            raise ValueError(f"任务 {task_id} 缺少参考文章或评分标准。")
        selected[task_id] = example
        topics.add(topic)

    missing = [task_id for task_id in fixed_task_ids if task_id not in selected]
    if missing:
        raise ValueError(f"LangSmith 数据集 {dataset_name!r} 缺少固定任务：{missing}")
    return [selected[task_id] for task_id in fixed_task_ids]


async def main():
    examples = _select_fixed_examples(client.list_examples(dataset_name=dataset_name))
    return await client.aevaluate(
        target,
        data=examples,
        evaluators=evaluators,
        experiment_prefix="DRB DeepSeek-V4-Pro, Tavily Search (ZH 5 fixed)",
        max_concurrency=10,
        metadata={
            "benchmark_task_ids": list(fixed_task_ids),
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
