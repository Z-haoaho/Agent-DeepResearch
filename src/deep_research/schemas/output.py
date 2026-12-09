"""Deep Research Agent 的数据结构。"""

from pydantic import BaseModel, Field


###################
# 结构化输出
###################
class ConductResearch(BaseModel):
    """调用此工具以针对特定主题开展研究。"""

    research_topic: str = Field(
        description="要研究的主题。应是单一主题，并且应以较高的详细程度进行描述（至少一段）。",
    )


class ResearchComplete(BaseModel):
    """调用此工具以表示研究已完成。"""


class Summary(BaseModel):
    """包含关键发现的研究摘要。"""

    summary: str
    key_excerpts: str


class ClarifyWithUser(BaseModel):
    """用户澄清请求的模型。"""

    need_clarification: bool = Field(
        description="是否需要向用户提出澄清问题。",
    )
    question: str = Field(
        description="用于请用户澄清报告范围的问题。",
    )
    verification: str = Field(
        description="在用户提供了必要信息之后，表示我们将开始研究的确认消息。",
    )


class ResearchQuestion(BaseModel):
    """用于指导研究的研究问题和简报。"""

    research_brief: str = Field(
        description="用于指导研究的研究问题。",
    )
