##########################
# Tool Utils
##########################


from langchain_core.messages import (
    MessageLikeRepresentation,
    filter_messages,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import (
    tool,
)

from deep_research.configs.configuration import Configuration, SearchAPI
from deep_research.schemas.output import ResearchComplete
from deep_research.tools.search import tavily_search
from deep_research.tools.reflection import think_tool
from deep_research.utils.misc import get_config_value
from deep_research.utils.mcp import load_mcp_tools


async def get_search_tool(search_api: SearchAPI):
    """根据指定的 API 提供商配置并返回搜索工具。

    Args:
        search_api: 要使用的搜索 API 提供商（Anthropic、DeepSeek、OpenAI、Tavily 或 None）

    Returns:
        针对指定提供商的、配置好的搜索工具对象列表
    """
    if search_api == SearchAPI.ANTHROPIC:
        # Anthropic 的原生网络搜索，带有使用量限制
        return [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]

    # NOTE: 新增
    if search_api == SearchAPI.DEEPSEEK:
        # DeepSeek 的原生网络搜索，带有使用量限制
        return [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]

    elif search_api == SearchAPI.OPENAI:
        # OpenAI 的网络搜索预览功能
        return [{"type": "web_search_preview"}]

    elif search_api == SearchAPI.TAVILY:
        # 配置 Tavily 搜索工具，并附带元数据（metadata）
        search_tool = tavily_search
        search_tool.metadata = {
            **(search_tool.metadata or {}),
            "type": "search",
            "name": "web_search",
        }
        return [search_tool]

    elif search_api == SearchAPI.NONE:
        # 未配置任何搜索功能
        return []

    # 针对未知搜索 API 类型的默认回退方案
    return []


async def get_all_tools(config: RunnableConfig):
    """组装完整的工具集，包括研究工具、搜索工具和 MCP 工具。

    Args:
        config: 运行时配置，用于指定搜索 API 和 MCP 设置

    Returns:
        所有已配置且可用于研究操作的工具列表
    """

    # 从核心研究工具开始
    tools = [tool(ResearchComplete), think_tool]

    # 添加已配置的搜索工具
    configurable = Configuration.from_runnable_config(config)
    search_api = SearchAPI(get_config_value(configurable.search_api))
    search_tools = await get_search_tool(search_api)
    tools.extend(search_tools)

    # 跟踪现有的工具名称，以防止冲突
    existing_tool_names = {
        tool.name if hasattr(tool, "name") else tool.get("name", "web_search")
        for tool in tools
    }

    # 如果已配置，则添加 MCP 工具
    mcp_tools = await load_mcp_tools(config, existing_tool_names)
    tools.extend(mcp_tools)

    return tools


def get_notes_from_tool_calls(messages: list[MessageLikeRepresentation]):
    """从工具调用消息中提取笔记。"""

    return [
        tool_msg.content for tool_msg in filter_messages(messages, include_types="tool")
    ]
