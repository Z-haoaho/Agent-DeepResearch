"""Researcher Agent 的主要 LangGraph 实现。"""

import asyncio
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
    filter_messages,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command


from deep_research.configs.configuration import Configuration
from deep_research.prompts.researcher import (
    compress_research_simple_human_message,
    compress_research_system_prompt,
    research_system_prompt,
)
from deep_research.schemas.state import (
    ResearcherOutputState,
    ResearcherState,
)
from deep_research.tools.search import (
    get_api_key_for_model,
    get_today_str,
)
from deep_research.utils.model_provider_native_websearch import (
    anthropic_websearch_called,
    openai_websearch_called,
)
from deep_research.utils.token_limit_exceeded import (
    is_token_limit_exceeded,
    remove_up_to_last_ai_message,
)
from deep_research.utils.tool import get_all_tools

# 初始化一个可配置模型,供我们在整个 Agent 流程中使用
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)


async def researcher(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher_tools"]]:
    """单个研究员，负责针对特定主题进行聚焦研究。

    该研究员由 supervisor 指定一个具体的研究主题，并使用
    可用工具（搜索、think_tool、MCP 工具）来收集全面的信息。
    它可以在多次搜索之间使用 think_tool 进行策略规划。

    Args:
        state: 当前 researcher 状态，包含消息和主题上下文
        config: 运行时配置，包含模型设置和工具可用性

    Returns:
        Command，用于进入研究员工具（researcher_tools）节点以执行工具
    """

    # Step 1: 加载配置并验证工具的可用性
    configurable = Configuration.from_runnable_config(config)
    researcher_messages = state.get("researcher_messages", [])

    # 获取所有可用的研究工具（搜索、MCP、think_tool）
    tools = await get_all_tools(config)
    if len(tools) == 0:
        raise ValueError(
            "No tools found to conduct research: Please configure either your "
            "search API or add MCP tools to your configuration."
        )

    # Step 2: 为 researcher 模型配置工具
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
    }

    # 如果可用，则准备包含 MCP 上下文的系统提示词
    researcher_prompt = research_system_prompt.format(
        mcp_prompt=configurable.mcp_prompt or "", date=get_today_str()
    )

    # 配置模型工具、重试逻辑和设置
    research_model = (
        configurable_model.bind_tools(tools)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )

    # Step 3: 使用系统上下文生成 researcher 响应
    messages = [SystemMessage(content=researcher_prompt)] + researcher_messages
    response = await research_model.ainvoke(messages)

    # Step 4: 更新状态并进入工具执行阶段
    return Command(
        goto="researcher_tools",
        update={
            "researcher_messages": [response],
            "tool_call_iterations": state.get("tool_call_iterations", 0) + 1,
        },
    )


# 工具执行辅助函数
async def execute_tool_safely(tool, args, config):
    """安全地执行一个工具，并处理错误。"""

    try:
        return await tool.ainvoke(args, config)
    except Exception as e:
        return f"Error executing tool: {str(e)}"


async def researcher_tools(
    state: ResearcherState, config: RunnableConfig
) -> Command[Literal["researcher", "compress_research"]]:
    """执行 researcher 调用的工具，包括搜索工具和策略性思考。

    此函数处理 researcher 的各种类型工具调用：
    1. think_tool - 策略性反思，继续研究对话
    2. Search tools (tavily_search, web_search) - 信息收集
    3. MCP tools - 外部工具集成
    4. ResearchComplete - 发出单个研究任务完成的信号

    Args:
        state: 当前 researcher 状态，包含消息和迭代次数
        config: 运行时配置，包含研究限制和工具设置

    Returns:
        Command，用于继续研究循环或进入压缩阶段
    """

    # Step 1: 提取当前状态并检查提前退出条件
    configurable = Configuration.from_runnable_config(config)
    researcher_messages = state.get("researcher_messages", [])
    most_recent_message = researcher_messages[-1]

    # 如果没有发起任何工具调用（包括原生网络搜索），则提前退出
    has_tool_calls = bool(most_recent_message.tool_calls)
    has_native_search = openai_websearch_called(
        most_recent_message
    ) or anthropic_websearch_called(most_recent_message)

    if not has_tool_calls and not has_native_search:
        return Command(goto="compress_research")

    # Step 2: 处理其他工具调用（搜索、MCP 工具等）
    tools = await get_all_tools(config)
    tools_by_name = {
        tool.name if hasattr(tool, "name") else tool.get("name", "web_search"): tool
        for tool in tools
    }

    # 并行执行所有工具调用
    tool_calls = most_recent_message.tool_calls
    tool_execution_tasks = [
        execute_tool_safely(tools_by_name[tool_call["name"]], tool_call["args"], config)
        for tool_call in tool_calls
    ]
    observations = await asyncio.gather(*tool_execution_tasks)

    # 根据执行结果创建工具消息
    tool_outputs = [
        ToolMessage(
            content=observation, name=tool_call["name"], tool_call_id=tool_call["id"]
        )
        for observation, tool_call in zip(observations, tool_calls)
    ]

    # Step 3: 检查后续退出条件（在处理完工具之后）
    exceeded_iterations = (
        state.get("tool_call_iterations", 0) >= configurable.max_react_tool_calls
    )
    research_complete_called = any(
        tool_call["name"] == "ResearchComplete"
        for tool_call in most_recent_message.tool_calls
    )

    if exceeded_iterations or research_complete_called:
        # 结束研究并进入压缩阶段
        return Command(
            goto="compress_research", update={"researcher_messages": tool_outputs}
        )

    # 使用工具结果继续研究循环
    return Command(goto="researcher", update={"researcher_messages": tool_outputs})


async def compress_research(state: ResearcherState, config: RunnableConfig):
    """将研究结果压缩并综合成一份简洁、结构化的摘要。

    此函数收集 researcher 工作过程中产生的所有研究结果、工具输出和 AI 消息，
    并将其提炼为一份清晰、全面的摘要，同时保留所有重要信息和发现。

    Args:
        state: 当前 researcher 状态，包含累积的研究消息
        config: 运行时配置，包含压缩模型设置

    Returns:
        字典（Dictionary），包含压缩后的研究摘要和原始笔记
    """

    # Step 1: 配置压缩模型
    configurable = Configuration.from_runnable_config(config)
    synthesizer_model = configurable_model.with_config(
        {
            "model": configurable.compression_model,
            "max_tokens": configurable.compression_model_max_tokens,
            "api_key": get_api_key_for_model(configurable.compression_model, config),
            "tags": ["langsmith:nostream"],
        }
    )

    # Step 2: 准备用于压缩的消息
    researcher_messages = state.get("researcher_messages", [])

    # 添加一条指令，用于从研究模式切换到压缩模式
    researcher_messages.append(
        HumanMessage(content=compress_research_simple_human_message)
    )

    # Step 3: 尝试进行压缩，并带有针对 token 限制问题的重试逻辑
    synthesis_attempts = 0
    max_attempts = 3

    while synthesis_attempts < max_attempts:
        try:
            # 创建专注于压缩任务的系统提示词
            compression_prompt = compress_research_system_prompt.format(
                date=get_today_str()
            )
            messages = [SystemMessage(content=compression_prompt)] + researcher_messages

            # 执行压缩
            response = await synthesizer_model.ainvoke(messages)

            # 从所有工具消息和 AI 消息中提取原始笔记
            raw_notes_content = "\n".join(
                [
                    str(message.content)
                    for message in filter_messages(
                        researcher_messages, include_types=["tool", "ai"]
                    )
                ]
            )

            # 返回成功的压缩结果
            return {
                "compressed_research": str(response.content),
                "raw_notes": [raw_notes_content],
            }

        except Exception as e:
            synthesis_attempts += 1

            # 通过移除较早的消息来处理超出 token 限制的情况
            if is_token_limit_exceeded(e, configurable.research_model):
                researcher_messages = remove_up_to_last_ai_message(researcher_messages)
                continue

            # 对于其他错误，继续重试
            continue

    # Step 4: 如果所有尝试均已失败，则返回错误结果
    raw_notes_content = "\n".join(
        [
            str(message.content)
            for message in filter_messages(
                researcher_messages, include_types=["tool", "ai"]
            )
        ]
    )

    return {
        "compressed_research": "Error synthesizing research report: Maximum retries exceeded",
        "raw_notes": [raw_notes_content],
    }


# Researcher 子图构建
# 创建单个 researcher 工作流，用于针对特定主题进行聚焦研究
researcher_builder = StateGraph(
    ResearcherState, output=ResearcherOutputState, config_schema=Configuration
)

# 添加用于研究执行和压缩的 researcher 节点
researcher_builder.add_node("researcher", researcher)  # researcher 主逻辑
researcher_builder.add_node("researcher_tools", researcher_tools)  # 工具执行处理器
researcher_builder.add_node("compress_research", compress_research)  # 研究内容压缩

# 定义 researcher 工作流的边
researcher_builder.add_edge(START, "researcher")  # researcher 入口点
researcher_builder.add_edge("compress_research", END)  # 压缩之后的出口点

# 编译 researcher 子图，以便由 supervisor 并行执行
researcher_subgraph = researcher_builder.compile()
