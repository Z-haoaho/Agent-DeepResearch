"""DeepResearch Bench RACE 评分评估器（LangSmith evaluator）。

对照官方 RACE（Reference-based Adaptive Criteria-driven Evaluation）协议：
1. 清洗目标文章（去除引用标记与参考文献列表）；
2. 让评判模型按任务专属标准逐条对比目标文章与参考文章并打分（结构化输出，pydantic 校验）；
3. 按官方加权算法汇总，输出 overall + 4 个维度的归一化分数。

参考文章（reference_outputs.answer）与任务专属标准（reference_outputs.criteria）
都随数据集上传到 LangSmith，评估时从云端取回并做 pydantic 校验，不依赖本地数据文件。
"""

import json
import logging
import re
from typing import cast
from pathlib import Path
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from deep_research_bench.prompts_en import (
    CLEAN_ARTICLE_PROMPT as CLEAN_ARTICLE_PROMPT_EN,
    RACE_SCORE_PROMPT as RACE_SCORE_PROMPT_EN,
)
from deep_research_bench.prompts_zh import (
    CLEAN_ARTICLE_PROMPT as CLEAN_ARTICLE_PROMPT_ZH,
    RACE_SCORE_PROMPT as RACE_SCORE_PROMPT_ZH,
)
from deep_research_bench.schemas import DIMENSIONS, CriteriaData

logger = logging.getLogger(__name__)

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=True)

# NOTE: 与官方 RACE 协议保持一致：评判模型用 GPT-6.1 Terra，清洗模型用 GPT-6 Luna
eval_model = ChatOpenAI(model="gpt-6.1-terra")
clean_model = ChatOpenAI(model="gpt-6-luna")

# 清洗后文章的最短有效长度（低于该长度视为清洗失败，回退原文）
MIN_CLEANED_LENGTH = 100
# 超过该字符数的文章跳过清洗，直接评分
MAX_CLEAN_LENGTH = 300_000


class CriterionScore(BaseModel):
    """The judge's comparative score of one criterion."""

    criterion: str = Field(description="The evaluation criterion text.")
    analysis: str = Field(
        description="Comparative analysis of the two articles on this criterion."
    )
    article_1_score: float = Field(
        description="Target article score on this criterion, 0-10.", ge=0.0, le=10.0
    )
    article_2_score: float = Field(
        description="Reference article score on this criterion, 0-10.",
        ge=0.0,
        le=10.0,
    )


class RaceScores(BaseModel):
    """Complete structured output of the merged RACE score prompt."""

    comprehensiveness: list[CriterionScore] = Field(
        description="Scores for the Comprehensiveness dimension."
    )
    insight: list[CriterionScore] = Field(
        description="Scores for the Insight dimension."
    )
    instruction_following: list[CriterionScore] = Field(
        description="Scores for the Instruction Following dimension."
    )
    readability: list[CriterionScore] = Field(
        description="Scores for the Readability dimension."
    )


class CleanedArticle(BaseModel):
    """The cleaned article (structured output of the cleaning step)."""

    article: str = Field(
        description="The cleaned article text with all citation markers and reference lists removed."
    )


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


def _detect_language(inputs: dict) -> str:
    """Take the language from the dataset row; fall back to detecting Chinese."""
    language = inputs.get("language")
    if language in ("zh", "en"):
        return language
    content = inputs["messages"][0]["content"]
    return "zh" if re.search(r"[\u4e00-\u9fff]", content) else "en"


def _format_criteria_list(criteria_data: CriteriaData) -> str:
    """Official RACE protocol: hand the judge criterion + explanation only (no weights)."""
    out = {
        dim: [
            {"criterion": item.criterion, "explanation": item.explanation}
            for item in criteria_data.criterions[dim]
        ]
        for dim in DIMENSIONS
    }
    return json.dumps(out, ensure_ascii=False, indent=2)


def _clean_article(article: str, language: str) -> str:
    """Clean the target article per the official RACE protocol; fall back to the raw article."""
    if len(article) > MAX_CLEAN_LENGTH:
        logger.warning(f"Article too long ({len(article):,} chars), skipping cleaning")
        return article

    clean_prompt = (
        CLEAN_ARTICLE_PROMPT_ZH if language == "zh" else CLEAN_ARTICLE_PROMPT_EN
    )
    try:
        result = cast(
            CleanedArticle,
            clean_model.with_structured_output(CleanedArticle).invoke(
                clean_prompt.format(article=article)
            ),
        )
    except Exception:
        logger.warning(
            "Article cleaning failed, falling back to the raw article", exc_info=True
        )
        return article

    cleaned = result.article.strip()
    # 整段都是参考文献时清洗结果为"", 此时回退原文
    return cleaned if len(cleaned) >= MIN_CLEANED_LENGTH else article


def _match_weight(weights_map: dict[str, float], criterion_text: str) -> float:
    """Three-tier match: exact -> case-insensitive -> substring; else average weight."""
    if criterion_text in weights_map:
        return weights_map[criterion_text]

    criterion_lower = criterion_text.lower()
    for key, weight in weights_map.items():
        if key.lower() == criterion_lower:
            return weight
    for key, weight in weights_map.items():
        if criterion_lower in key.lower() or key.lower() in criterion_lower:
            return weight
    return sum(weights_map.values()) / len(weights_map)


def calculate_weighted_scores(
    race_scores: RaceScores, criteria_data: CriteriaData
) -> dict:
    """Compute target/reference weighted dimension averages and totals (official RACE algorithm)."""
    results: dict = {
        "target": {"dims": {}, "total": 0.0},
        "reference": {"dims": {}, "total": 0.0},
    }
    total_target = 0.0
    total_reference = 0.0

    for dim in DIMENSIONS:
        scored_items = getattr(race_scores, dim)
        weights_map = {
            criterion.criterion: criterion.weight
            for criterion in criteria_data.criterions[dim]
        }

        target_weighted_sum = 0.0
        reference_weighted_sum = 0.0
        total_weight = 0.0

        for item in scored_items:
            weight = _match_weight(weights_map, item.criterion)
            target_weighted_sum += item.article_1_score * weight
            reference_weighted_sum += item.article_2_score * weight
            total_weight += weight

        if total_weight > 0:
            target_avg = target_weighted_sum / total_weight
            reference_avg = reference_weighted_sum / total_weight
        else:
            target_avg = reference_avg = 0.0

        results["target"]["dims"][f"{dim}_weighted_avg"] = target_avg
        results["reference"]["dims"][f"{dim}_weighted_avg"] = reference_avg

        dim_weight = criteria_data.dimension_weight.get(dim, 0.0)
        total_target += target_avg * dim_weight
        total_reference += reference_avg * dim_weight

    results["target"]["total"] = total_target
    results["reference"]["total"] = total_reference
    return results


def _normalize(target_score: float, reference_score: float) -> float:
    """Normalize to 0-1: target / (target + reference); 0 when both are 0."""
    if target_score + reference_score > 0:
        return target_score / (target_score + reference_score)
    return 0.0


def _format_comment(
    dim: str,
    race_scores: RaceScores,
    target_avg: float,
    reference_avg: float,
) -> str:
    analyses = [
        f"- {item.criterion}: {item.analysis[:200]}"
        for item in getattr(race_scores, dim)
    ]
    return f"target={target_avg:.3f}, reference={reference_avg:.3f}\n" + "\n".join(
        analyses
    )


def eval_race_quality(inputs: dict, outputs: dict, reference_outputs: dict):
    """RACE evaluator: score the target article against the reference article criterion by criterion.

    reference_outputs.answer 是 cleaned 参考文章，reference_outputs.criteria 是任务专属
    评估标准——两者都随数据集上传到 LangSmith，这里从云端取回并做 pydantic 校验，
    不读任何本地数据文件。

    Returns the normalized (target / (target + reference), 0-1) overall score and
    the four dimension scores, matching the official RACE algorithm.
    """
    query = _format_input_query(inputs)
    final_report = outputs["final_report"]
    answer = reference_outputs["answer"]
    language = _detect_language(inputs)

    # NOTE: criteria 从云端取回；旧数据集没有该字段时提示用 --force 重建
    if "criteria" not in reference_outputs:
        raise ValueError(
            "reference_outputs 缺少 'criteria' 字段：数据集是旧版 prepare_dataset.py "
            "构建的，请执行 `python deep_research_bench/prepare_dataset.py --force` 重建。"
        )
    criteria_data = CriteriaData.model_validate(reference_outputs["criteria"])

    # 1) 官方 RACE 协议：先清洗目标文章（去引用标记与参考文献）
    cleaned_target = _clean_article(final_report, language)

    # 2) 组装评分 prompt（zh/en）
    score_prompt = RACE_SCORE_PROMPT_ZH if language == "zh" else RACE_SCORE_PROMPT_EN
    user_input_content = score_prompt.format(
        task_prompt=query,
        article_1=cleaned_target,
        article_2=answer,
        criteria_list=_format_criteria_list(criteria_data),
    )

    # 3) 评判模型对比打分（pydantic 结构化输出 + 3 次重试）
    eval_result = cast(
        RaceScores,
        eval_model.with_structured_output(RaceScores)
        .with_retry(stop_after_attempt=3)
        .invoke([{"role": "user", "content": user_input_content}]),
    )

    # 4) 官方加权算法 + 归一化
    scores = calculate_weighted_scores(eval_result, criteria_data)
    target_total = scores["target"]["total"]
    reference_total = scores["reference"]["total"]

    results = [
        {
            "key": "race_overall_score",
            "score": _normalize(target_total, reference_total),
        }
    ]
    for dim in DIMENSIONS:
        dim_key = f"{dim}_weighted_avg"
        target_score = scores["target"]["dims"].get(dim_key, 0.0)
        reference_score = scores["reference"]["dims"].get(dim_key, 0.0)
        results.append(
            {
                "key": f"race_{dim}_score",
                "score": _normalize(target_score, reference_score),
                "comment": _format_comment(
                    dim, eval_result, target_score, reference_score
                ),
            }
        )
    return results
