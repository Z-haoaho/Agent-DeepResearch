"""Deep Research 系统配置管理。"""

from __future__ import annotations

import os
from enum import Enum
from typing import Any, List

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field


class SearchAPI(Enum):
    """可用搜索API提供商的枚举。"""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    DEEPSEEK = "deepseek"
    TAVILY = "tavily"
    NONE = "none"


class MCPConfig(BaseModel):
    """模型上下文协议(MCP)服务器配置。"""

    url: str | None = Field(
        default=None,
        optional=True,
    )
    """'MCP服务器的URL"""
    tools: List[str] | None = Field(
        default=None,
        optional=True,
    )
    """可供LLM调用的工具"""
    auth_required: bool | None = Field(
        default=False,
        optional=True,
    )
    """MCP服务器是否需要身份验证"""


class Configuration(BaseModel):
    """Deep Research Agent 的主要配置类。"""

    # 常规配置
    max_structured_output_retries: int = Field(
        default=3,
    )
    allow_clarification: bool = Field(
        default=True,
    )
    max_concurrent_research_units: int = Field(
        default=5,
    )
    # 研究配置
    search_api: SearchAPI = Field(
        default=SearchAPI.TAVILY,
    )
    max_researcher_iterations: int = Field(
        default=6,
    )
    max_react_tool_calls: int = Field(
        default=10,
    )
    # 模型配置
    summarization_model: str = Field(
        default="openai:gpt-4.1-mini",
    )
    summarization_model_max_tokens: int = Field(
        default=8192,
    )
    max_content_length: int = Field(
        default=50000,
    )
    research_model: str = Field(
        default="openai:gpt-4.1",
    )
    research_model_max_tokens: int = Field(
        default=10000,
    )
    compression_model: str = Field(
        default="openai:gpt-4.1",
    )
    compression_model_max_tokens: int = Field(
        default=8192,
    )
    final_report_model: str = Field(
        default="openai:gpt-4.1",
    )
    final_report_model_max_tokens: int = Field(
        default=10000,
    )
    # MCP服务器配置
    mcp_config: MCPConfig | None = Field(
        default=None,
        optional=True,
    )
    mcp_prompt: str | None = Field(
        default=None,
        optional=True,
    )

    @classmethod
    def from_runnable_config(
        cls, config: RunnableConfig | None = None
    ) -> Configuration:
        """从 RunnableConfig 创建一个 Configuration 实例。"""
        configurable = config.get("configurable", {}) if config else {}
        field_names = list(cls.model_fields.keys())
        values: dict[str, Any] = {
            field_name: os.environ.get(field_name.upper(), configurable.get(field_name))
            for field_name in field_names
        }
        return cls(**{k: v for k, v in values.items() if v is not None})

    """Pydantic配置。"""
    model_config = ConfigDict(arbitrary_types_allowed=True)
