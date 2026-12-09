"""把 query + criteria + 参考文章灌进 LangSmith 数据集。"""

import json

from dotenv import load_dotenv
from langsmith import Client

load_dotenv(".env")
client = Client()

QUERY_FILE = "tests/deep_research_bench/race/data/prompt_data/query.jsonl"
CRITERIA_FILE = "tests/deep_research_bench/race/data/criteria_data/criteria.jsonl"
REFERENCE_FILE = (
    "tests/deep_research_bench/race/data/test_data/cleaned_data/reference.jsonl"
)
DATASET_NAME = "Deep Research Bench (RACE)"


def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    tasks = _load_jsonl(QUERY_FILE)
    criteria = {c["prompt"]: c for c in _load_jsonl(CRITERIA_FILE)}
    references = {r["prompt"]: r["article"] for r in _load_jsonl(REFERENCE_FILE)}

    inputs, outputs, metadata = [], [], []
    for t in tasks:
        prompt = t["prompt"]
        c = criteria[prompt]
        lang = t.get("language", "en")
        inputs.append({"messages": [{"role": "user", "content": prompt}]})
        outputs.append(
            {
                "language": lang,
                "reference_article": references[prompt],
                "dimension_weight": c["dimension_weight"],
                "criterions": c["criterions"],
            }
        )
        metadata.append({"id": t["id"], "language": lang})

    dataset = client.create_dataset(
        DATASET_NAME, description="Deep Research Bench RACE 数据集"
    )
    client.create_examples(
        inputs=inputs, outputs=outputs, metadata=metadata, dataset_id=dataset.id
    )
    print(f"created dataset '{DATASET_NAME}' with {len(inputs)} examples")


if __name__ == "__main__":
    main()
