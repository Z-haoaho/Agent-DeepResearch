"""离线生成每个任务的维度权重 + 各维度细则，写入 criteria.jsonl。"""

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from deepresearch.tests.deep_research_bench.race.prompts import (
    generate_eval_criteria_prompt_Inst_en,
    generate_eval_criteria_prompt_Inst_zh,
    generate_eval_criteria_prompt_comp_en,
    generate_eval_criteria_prompt_comp_zh,
    generate_eval_criteria_prompt_insight_en,
    generate_eval_criteria_prompt_insight_zh,
    generate_eval_criteria_prompt_readability_en,
    generate_eval_criteria_prompt_readability_zh,
    generate_eval_dimension_weight_prompt_en,
    generate_eval_dimension_weight_prompt_zh,
)
from deepresearch.tests.deep_research_bench.race.utils.api import AIClient

INPUT_FILE = "tests/deep_research_bench/race/data/prompt_data/query.jsonl"
OUTPUT_FILE = "tests/deep_research_bench/race/data/criteria_data/criteria.jsonl"

RETRY_ATTEMPTS = 5
RETRY_DELAY = 5
MAX_WORKERS = 25
DEFAULT_SAMPLE_COUNT = 5

ai_client = AIClient()


def _load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _parse_json(text, expected_type):
    m = re.search(r"<json_output>(.*?)</json_output>", text, re.DOTALL | re.IGNORECASE)
    s = m.group(1).strip() if m else text.strip()
    s = s.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(s)
    if not isinstance(data, expected_type) or (
        isinstance(data, (list, dict)) and not data
    ):
        return None
    return data


def _validate_weights(data, expected_sum=1.0, tol=1e-6):
    if isinstance(data, dict) and data:
        return abs(sum(float(v) for v in data.values()) - expected_sum) < tol
    if (
        isinstance(data, list)
        and data
        and all(isinstance(i, dict) and "weight" in i for i in data)
    ):
        return abs(sum(float(i["weight"]) for i in data) - expected_sum) < tol
    return False


def _round_weights(weights):
    rounded = {d: round(float(w), 2) for d, w in weights.items()}
    diff = 1.0 - sum(rounded.values())
    if abs(diff) > 1e-10:
        rounded["readability"] = round(rounded["readability"] + diff, 2)
    return rounded


def _prompts_by_language(language):
    if language == "zh":
        return {
            "weight_prompt": generate_eval_dimension_weight_prompt_zh,
            "criteria_prompts": {
                "comprehensiveness": generate_eval_criteria_prompt_comp_zh,
                "insight": generate_eval_criteria_prompt_insight_zh,
                "instruction_following": generate_eval_criteria_prompt_Inst_zh,
                "readability": generate_eval_criteria_prompt_readability_zh,
            },
        }
    return {
        "weight_prompt": generate_eval_dimension_weight_prompt_en,
        "criteria_prompts": {
            "comprehensiveness": generate_eval_criteria_prompt_comp_en,
            "insight": generate_eval_criteria_prompt_insight_en,
            "instruction_following": generate_eval_criteria_prompt_Inst_en,
            "readability": generate_eval_criteria_prompt_readability_en,
        },
    }


def _generate_weights(prompt, language):
    template = _prompts_by_language(language)["weight_prompt"]
    samples = []
    for _ in range(DEFAULT_SAMPLE_COUNT):
        for attempt in range(RETRY_ATTEMPTS):
            out = ai_client.generate(template.format(task_prompt=prompt))
            parsed = _parse_json(out, dict)
            if parsed and _validate_weights(parsed):
                samples.append(parsed)
                break
            time.sleep(RETRY_DELAY if attempt < RETRY_ATTEMPTS - 1 else 0)
    if not samples:
        return None
    dims = set().union(*[set(s) for s in samples])
    avg = {
        d: sum(s.get(d, 0) for s in samples if d in s)
        / len([s for s in samples if d in s])
        for d in dims
        if all(d in s for s in samples)
    }
    s = sum(avg.values())
    avg = {d: v / s for d, v in avg.items()}
    return _round_weights(avg)


def _process_one(item):
    item_id, prompt, language = item["id"], item["prompt"], item.get("language", "en")
    weights = _generate_weights(prompt, language)
    prompts = _prompts_by_language(language)["criteria_prompts"]
    criterions = {}
    for dim, template in prompts.items():
        for attempt in range(RETRY_ATTEMPTS):
            out = ai_client.generate(template.format(task_prompt=prompt))
            parsed = _parse_json(out, list)
            if parsed and _validate_weights(parsed):
                criterions[dim] = parsed
                break
            time.sleep(RETRY_DELAY if attempt < RETRY_ATTEMPTS - 1 else 0)
    return {
        "id": item_id,
        "prompt": prompt,
        "dimension_weight": weights,
        "criterions": criterions,
    }


def main():
    import os

    items = [i for i in _load_jsonl(INPUT_FILE) if i.get("id") and i.get("prompt")]
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for fut in as_completed([ex.submit(_process_one, it) for it in items]):
            try:
                results.append(fut.result())
            except Exception as e:
                print(f"failed: {e}")
    results.sort(key=lambda x: x.get("id", ""))
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(results)} records to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
