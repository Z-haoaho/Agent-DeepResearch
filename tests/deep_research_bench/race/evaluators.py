"""RACE 评分评估器（LangSmith evaluator）。"""

import json
from typing import cast

from langchain_openai import ChatOpenAI

from deep_research_bench.race.prompts import (
    generate_merged_score_prompt_en,
    generate_merged_score_prompt_zh,
)
from deep_research_bench.race.schemas.output import MergedScoreOutput
from deep_research_bench.race.utils.clean_article import ArticleCleaner
from deep_research_bench.race.utils.score_calculator import calculate_weighted_scores

eval_model = ChatOpenAI(model="gpt-5.5")
clean_model = ChatOpenAI(model="gpt-5.6-luna")
cleaner = ArticleCleaner(clean_model)

DIMS = ["comprehensiveness", "insight", "instruction_following", "readability"]


def _format_input_query(inputs: dict) -> str:
    messages = inputs["messages"]
    if len(messages) == 1:
        return messages[0]["content"]

    role_to_string_format_map = {
        "user": "<user_input>\n{content}\n</user_input>",
        "assistant": "<assistant_follow_up>\n{content}\n</assistant_follow_up>",
    }

    return "\n\n".join(
        [
            role_to_string_format_map[message["role"]].format(
                content=message["content"]
            )
            for message in messages
        ]
    )


def _format_criteria_list(criteria_data: dict) -> str:
    """Format criteria as JSON string, dropping weights (keep criterion + explanation)."""
    out = {}
    for dim, items in criteria_data.get("criterions", {}).items():
        if not isinstance(items, list):
            continue
        out[dim] = [
            {"criterion": it["criterion"], "explanation": it["explanation"]}
            for it in items
            if isinstance(it, dict) and "criterion" in it and "explanation" in it
        ]
    return json.dumps(out, ensure_ascii=False, indent=2)


def race_evaluator(inputs: dict, outputs: dict, reference_outputs: dict) -> list[dict]:
    """Clean target article, score against reference, return overall + 4 dims."""
    query = _format_input_query(inputs)
    final_report = outputs["final_report"]
    reference_article = reference_outputs["reference_article"]
    language = reference_outputs["language"]

    # 1) 清洗目标文章（失败则回退原文）
    cleaned_target = cleaner.clean(final_report, language) or final_report

    # 2) 组装 criteria
    criteria_data = {
        "dimension_weight": reference_outputs["dimension_weight"],
        "criterions": reference_outputs["criterions"],
    }
    criteria_list_str = _format_criteria_list(criteria_data)

    # 3) 选语言对应的评分 prompt
    score_prompt = (
        generate_merged_score_prompt_zh
        if language == "zh"
        else generate_merged_score_prompt_en
    )
    user_input_content = score_prompt.format(
        task_prompt=query,
        article_1=cleaned_target,
        article_2=reference_article,
        criteria_list=criteria_list_str,
    )

    # 4) 评判模型对比打分（结构化输出）
    eval_result = cast(
        MergedScoreOutput,
        eval_model.with_structured_output(MergedScoreOutput)
        .with_retry(stop_after_attempt=3)
        .invoke([{"role": "user", "content": user_input_content}]),
    )

    # 5) 加权计算
    scores = calculate_weighted_scores(eval_result.model_dump(), criteria_data)
    target_total = scores["target"]["total"]
    reference_total = scores["reference"]["total"]
    overall = (
        target_total / (target_total + reference_total)
        if target_total + reference_total > 0
        else 0.0
    )

    results = [{"key": "race_overall_score", "score": overall}]
    for dim in DIMS:
        dim_key = f"{dim}_weighted_avg"
        target_score = scores["target"]["dims"].get(dim_key, 0.0)
        reference_score = scores["reference"]["dims"].get(dim_key, 0.0)
        results.append(
            {
                "key": f"race_{dim}",
                "score": (
                    target_score / (target_score + reference_score)
                    if target_score + reference_score > 0
                    else 0.0
                ),
            }
        )
    return results
