from .clean_prompt_en import clean_article_prompt_en
from .clean_prompt_zh import clean_article_prompt_zh

from .criteria_prompt_en import (
    generate_eval_dimension_weight_prompt as generate_eval_dimension_weight_prompt_en,
    generate_eval_criteria_prompt_comp as generate_eval_criteria_prompt_comp_en,
    generate_eval_criteria_prompt_insight as generate_eval_criteria_prompt_insight_en,
    generate_eval_criteria_prompt_Inst as generate_eval_criteria_prompt_Inst_en,
    generate_eval_criteria_prompt_readability as generate_eval_criteria_prompt_readability_en,
)
from .criteria_prompt_zh import (
    generate_eval_dimension_weight_prompt as generate_eval_dimension_weight_prompt_zh,
    generate_eval_criteria_prompt_comp as generate_eval_criteria_prompt_comp_zh,
    generate_eval_criteria_prompt_insight as generate_eval_criteria_prompt_insight_zh,
    generate_eval_criteria_prompt_Inst as generate_eval_criteria_prompt_Inst_zh,
    generate_eval_criteria_prompt_readability as generate_eval_criteria_prompt_readability_zh,
)

from .score_prompt_en import (
    generate_merged_score_prompt as generate_merged_score_prompt_en,
    generate_static_score_prompt as generate_static_score_prompt_en,
    point_wise_score_prompt as point_wise_score_prompt_en,
    vanilla_prompt as vanilla_prompt_en,
)
from .score_prompt_zh import (
    generate_merged_score_prompt as generate_merged_score_prompt_zh,
    generate_static_score_prompt as generate_static_score_prompt_zh,
    point_wise_score_prompt as point_wise_score_prompt_zh,
    vanilla_prompt as vanilla_prompt_zh,
)

__all__ = [
    "clean_article_prompt_en",
    "clean_article_prompt_zh",
    "generate_eval_dimension_weight_prompt_en",
    "generate_eval_dimension_weight_prompt_zh",
    "generate_eval_criteria_prompt_comp_en",
    "generate_eval_criteria_prompt_comp_zh",
    "generate_eval_criteria_prompt_insight_en",
    "generate_eval_criteria_prompt_insight_zh",
    "generate_eval_criteria_prompt_Inst_en",
    "generate_eval_criteria_prompt_Inst_zh",
    "generate_eval_criteria_prompt_readability_en",
    "generate_eval_criteria_prompt_readability_zh",
    "generate_merged_score_prompt_en",
    "generate_merged_score_prompt_zh",
    "generate_static_score_prompt_en",
    "generate_static_score_prompt_zh",
    "point_wise_score_prompt_en",
    "point_wise_score_prompt_zh",
    "vanilla_prompt_en",
    "vanilla_prompt_zh",
]
