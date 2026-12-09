"""DeepResearch Bench 数据结构（pydantic 校验）。

供 prepare_dataset.py（建数据集时校验、打包）与 evaluators.py（云端取回后校验）共用，
避免两个模块互相导入时把 ChatOpenAI 等重依赖带进来。
"""

from pydantic import BaseModel, Field, model_validator

# 官方 RACE 的四个评估维度
DIMENSIONS = ["comprehensiveness", "insight", "instruction_following", "readability"]


class Criterion(BaseModel):
    """A single evaluation criterion from criteria.jsonl."""

    criterion: str = Field(description="The evaluation criterion text.")
    explanation: str = Field(
        description="Why this criterion matters for assessing the task."
    )
    weight: float = Field(
        description="Weight of this criterion within its dimension, 0-1.",
        ge=0.0,
        le=1.0,
    )


class CriteriaData(BaseModel):
    """One row of criteria.jsonl: the task-specific evaluation criteria (pydantic validated).

    随数据集一起上传到 LangSmith（reference_outputs.criteria），评估时从云端取回
    后再次用本模型校验。
    """

    id: int = Field(description="Task id.")
    prompt: str = Field(description="The research task prompt.")
    dimension_weight: dict[str, float] = Field(
        description="Weight of each evaluation dimension; sum must be exactly 1.0."
    )
    criterions: dict[str, list[Criterion]] = Field(
        description="Detailed criteria per dimension; weights sum to 1.0 per dimension."
    )

    @model_validator(mode="after")
    def validate_weights(self) -> "CriteriaData":
        if set(self.dimension_weight) != set(DIMENSIONS):
            raise ValueError(
                f"dimension_weight must cover exactly {DIMENSIONS} "
                f"(id={self.id}), got {sorted(self.dimension_weight)}"
            )
        if abs(sum(self.dimension_weight.values()) - 1.0) > 1e-6:
            raise ValueError(
                f"dimension_weight must sum to 1.0 (id={self.id}), "
                f"got {self.dimension_weight}"
            )
        for dim in DIMENSIONS:
            items = self.criterions.get(dim)
            if not items:
                raise ValueError(
                    f"missing criteria for dimension '{dim}' (id={self.id})"
                )
            if abs(sum(item.weight for item in items) - 1.0) > 1e-6:
                raise ValueError(
                    f"criterion weights for dimension '{dim}' must sum to 1.0 "
                    f"(id={self.id})"
                )
        return self
