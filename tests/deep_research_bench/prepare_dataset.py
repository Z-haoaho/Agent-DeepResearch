#!/usr/bin/env python3
"""把 DeepResearch Bench 的 query + 参考文章 + criteria 构建成 LangSmith 数据集。

参考文章（reference_outputs.answer）与任务专属评估标准（reference_outputs.criteria）
一起上传到 LangSmith 云端，评估器运行时从云端取回，不依赖本地数据文件。
"""

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from langsmith import Client

from deep_research_bench.schemas import CriteriaData

# NOTE: 相对脚本文件解析仓库根目录的 .env（不依赖运行时的 CWD），
# 并用 override=True 覆盖进程里已存在的旧 key，避免系统级过期变量干扰
load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)
client = Client()

# NOTE: 复用原始 benchmark 数据
_BENCH_DATA_DIR = Path(__file__).resolve().parent / "data"
QUERY_FILE = _BENCH_DATA_DIR / "prompt_data" / "query.jsonl"
CRITERIA_FILE = _BENCH_DATA_DIR / "criteria_data" / "criteria.jsonl"
REFERENCE_FILE = _BENCH_DATA_DIR / "test_data" / "cleaned_data" / "reference.jsonl"

# NOTE: 与 run_evaluate.py 中的 dataset_name 保持一致
DATASET_NAME = "Deep Research Bench (RACE) ZH subset"


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _select_tasks(tasks: list[dict], language: str, one_per_topic: bool) -> list[dict]:
    """按语言过滤任务；one_per_topic 时每个领域（topic）只保留第一条（id 最小）。"""
    if language != "all":
        tasks = [t for t in tasks if t.get("language") == language]
    if one_per_topic:
        seen_topics: set[str] = set()
        deduped = []
        for task in tasks:
            topic = task.get("topic")
            if topic and topic not in seen_topics:
                seen_topics.add(topic)
                deduped.append(task)
        tasks = deduped
    return tasks


def _build_examples(
    tasks: list[dict],
    criteria_map: dict[str, CriteriaData],
    references: dict[str, str],
) -> tuple[list[dict], list[dict], list[dict]]:
    """把任务行组装成 LangSmith 的 inputs / reference_outputs / metadata 三列表。"""
    inputs, outputs, metadata = [], [], []
    for task in tasks:
        prompt = task["prompt"]
        if prompt not in references:
            print(f"skip task {task['id']}: reference article not found")
            continue
        criteria_data = criteria_map.get(prompt)
        if criteria_data is None:
            print(f"skip task {task['id']}: criteria not found")
            continue
        inputs.append(
            {
                "messages": [{"role": "user", "content": prompt}],
                "prompt": prompt,
                # NOTE: topic（领域）与 language（语言）都放进 inputs，
                # 评估器 / 统计脚本可直接按领域、语言分组或打 tag
                "topic": task.get("topic"),
                "language": task["language"],
            }
        )
        # NOTE: 参考文章 + 任务专属标准都走云端（reference_outputs），
        # 评估器从云端取回后用 pydantic 校验，不再读本地文件
        outputs.append(
            {
                "answer": references[prompt],
                "criteria": criteria_data.model_dump(),
            }
        )
        metadata.append(
            {
                "id": task["id"],
                "topic": task.get("topic"),
                "language": task["language"],
            }
        )
    return inputs, outputs, metadata


def main():
    parser = argparse.ArgumentParser(
        description="Build the Deep Research Bench (RACE) LangSmith dataset."
    )
    parser.add_argument(
        "--dataset-name",
        default=DATASET_NAME,
        help="LangSmith dataset name (must match run_evaluate.py).",
    )
    parser.add_argument(
        "--language",
        choices=["all", "zh", "en"],
        default="all",
        help="Only keep tasks of this language (default: all).",
    )
    parser.add_argument(
        "--one-per-topic",
        action="store_true",
        help="Only keep one task per topic (first by id), for quick subset runs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete the existing dataset with the same name and rebuild it.",
    )
    args = parser.parse_args()

    tasks = _select_tasks(_load_jsonl(QUERY_FILE), args.language, args.one_per_topic)
    # NOTE: 子集要用独立的 dataset-name，避免覆盖完整数据集；run_evaluate.py 的
    # dataset_name 也要改成同一个名字
    if args.language != "all" or args.one_per_topic:
        print(
            f"subset selected: {len(tasks)} tasks "
            f"(language={args.language}, one_per_topic={args.one_per_topic})"
        )
        if args.dataset_name == DATASET_NAME:
            print(
                f"hint: 当前 dataset-name 与完整数据集相同（'{DATASET_NAME}'），"
                "建议用 --dataset-name 指定子集名称，并把 run_evaluate.py 里的 "
                "dataset_name 改成一致的值"
            )
    references = {row["prompt"]: row["article"] for row in _load_jsonl(REFERENCE_FILE)}
    # NOTE: criteria 先在本机用 pydantic 校验一遍再打包上传，坏数据在构建期就暴露
    criteria_map = {
        row.prompt: row
        for row in (CriteriaData.model_validate(x) for x in _load_jsonl(CRITERIA_FILE))
    }
    inputs, outputs, metadata = _build_examples(tasks, criteria_map, references)

    existing = list(client.list_datasets(dataset_name=args.dataset_name))
    if existing:
        if not args.force:
            print(
                f"dataset '{args.dataset_name}' already exists "
                f"({len(existing)}), use --force to rebuild"
            )
            return
        for ds in existing:
            client.delete_dataset(dataset_id=ds.id)
            print(f"deleted existing dataset '{ds.name}'")

    dataset = client.create_dataset(
        args.dataset_name,
        description=(
            "DeepResearch Bench RACE 数据集：100 条 PhD 级调研任务；"
            "reference_outputs.answer 为 cleaned 参考文章，"
            "reference_outputs.criteria 为任务专属评估标准（均随数据集上传云端）"
        ),
    )
    client.create_examples(
        inputs=inputs, outputs=outputs, metadata=metadata, dataset_id=dataset.id
    )
    print(f"created dataset '{args.dataset_name}' with {len(inputs)} examples")


if __name__ == "__main__":
    main()
