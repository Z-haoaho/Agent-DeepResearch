"""Deep Research Agent 的 GraphState 定义。"""

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import MessageLikeRepresentation
from langgraph.graph import MessagesState
from pydantic import BaseModel


###################
# 状态定义
###################
def override_reducer(current_value, new_value):
    """用于覆盖状态中值的 Reducer 函数。"""

    if isinstance(new_value, dict) and new_value.get("type") == "override":
        return new_value.get("value", new_value)
    else:
        return operator.add(current_value, new_value)


class AgentInputState(MessagesState):
    """InputState 仅为 'messages'。"""


class AgentState(MessagesState):
    """包含消息和研究数据的主要智能体状态。"""

    supervisor_messages: Annotated[list[MessageLikeRepresentation], override_reducer]
    research_brief: str | None
    raw_notes: Annotated[list[str], override_reducer] = []
    notes: Annotated[list[str], override_reducer] = []
    final_report: str


class SupervisorState(TypedDict):
    """用于负责管理研究任务的主管状态。"""

    supervisor_messages: Annotated[list[MessageLikeRepresentation], override_reducer]
    research_brief: str
    notes: Annotated[list[str], override_reducer] = []
    research_iterations: int = 0
    raw_notes: Annotated[list[str], override_reducer] = []


class ResearcherState(TypedDict):
    """用于负责开展研究的独立研究人员状态."""

    researcher_messages: Annotated[list[MessageLikeRepresentation], operator.add]
    tool_call_iterations: int = 0
    research_topic: str
    compressed_research: str
    raw_notes: Annotated[list[str], override_reducer] = []


class ResearcherOutputState(BaseModel):
    """来自独立研究人员的输出状态。"""

    compressed_research: str
    raw_notes: Annotated[list[str], override_reducer] = []
