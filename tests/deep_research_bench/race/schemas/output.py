from pydantic import BaseModel, Field


class CriterionScore(BaseModel):
    """Score of one criterion, comparing target vs reference article."""

    criterion: str = Field(description="The evaluation criterion text.")
    analysis: str = Field(
        description="Comparative analysis of the two articles on this criterion."
    )
    article_1_score: float = Field(
        description="Target article score on this criterion, 0-10."
    )
    article_2_score: float = Field(
        description="Reference article score on this criterion, 0-10."
    )


class MergedScoreOutput(BaseModel):
    """Complete structured output of generate_merged_score_prompt."""

    comprehensiveness: list[CriterionScore] = Field(
        description="Comprehensiveness scores."
    )
    insight: list[CriterionScore] = Field(description="Insight scores.")
    instruction_following: list[CriterionScore] = Field(
        description="Instruction-following scores."
    )
    readability: list[CriterionScore] = Field(description="Readability scores.")
