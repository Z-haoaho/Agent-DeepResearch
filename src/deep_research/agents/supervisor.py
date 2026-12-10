"""Supervisor Agent 的主要 LangGraph 实现。"""

import asyncio
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    HumanMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from deep_research.agents.researcher import researcher_subgraph
from deep_research.configs.configuration import Configuration
from deep_research.schemas.output import (
    ConductResearch,
    ResearchComplete,
)
from deep_research.schemas.state import SupervisorState
from deep_research.tools.reflection import think_tool
from deep_research.utils.misc import get_api_key_for_model
from deep_research.utils.tool import get_notes_from_tool_calls
from deep_research.utils.token_limit_exceeded import is_token_limit_exceeded

# 初始化一个可配置模型,供我们在整个 Agent 流程中使用
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)


async def supervisor(
    state: SupervisorState, config: RunnableConfig
) -> Command[Literal["supervisor_tools"]]:
    """主导研究的监督者，负责规划研究策略并将任务委派给研究人员。

    该监督者分析研究简报，并决定如何将研究分解为可管理的任务。
    它可以使用 think_tool 进行策略规划，使用 ConductResearch 将任务委派给子研究人员，
    或在认为研究结果已满足需求时使用 ResearchComplete。

    Args:
        state: 当前 supervisor 状态，包含消息和研究上下文
        config: 运行时配置，包含模型设置

    Returns:
        Command，用于继续进入研究监督者工具（supervisor_tools）节点以执行工具
    """

    # Step 1: 为 supervisor 模型配置可用的工具
    configurable = Configuration.from_runnable_config(config)
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
    }

    # 可用工具：研究任务委派、完成信号发送，以及策略性思考
    lead_researcher_tools = [ConductResearch, ResearchComplete, think_tool]

    # 配置模型工具、重试逻辑和模型设置
    research_model = (
        configurable_model.bind_tools(lead_researcher_tools)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )

    # Step 2: 基于当前上下文生成 supervisor 的响应
    supervisor_messages = state.get("supervisor_messages", [])
    response = await research_model.ainvoke(supervisor_messages)

    # Step 3: 更新状态并进入工具执行阶段
    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": [response],
            "research_iterations": state.get("research_iterations", 0) + 1,
        },
    )


async def supervisor_tools(
    state: SupervisorState, config: RunnableConfig
) -> Command[Literal["supervisor", "__end__"]]:
    """执行 supervisor 调用的工具，包括研究任务委派和策略性思考。

    此函数处理 supervisor 的三种类型工具调用：
    1. think_tool - 策略性反思，继续对话
    2. ConductResearch - 将研究任务委派给子研究人员
    3. ResearchComplete - 发出研究阶段完成的信号

    Args:
        state: 当前 supervisor 状态，包含消息和迭代次数
        config: 运行时配置，包含研究限制和模型设置

    Returns:
        Command，用于继续监督循环或结束研究阶段
    """

    # Step 1: 提取当前状态并检查退出条件
    configurable = Configuration.from_runnable_config(config)
    supervisor_messages = state.get("supervisor_messages", [])
    research_iterations = state.get("research_iterations", 0)
    most_recent_message = supervisor_messages[-1]

    # 定义研究阶段的退出标准
    exceeded_allowed_iterations = (
        research_iterations > configurable.max_researcher_iterations
    )
    no_tool_calls = not most_recent_message.tool_calls
    research_complete_tool_call = any(
        tool_call["name"] == "ResearchComplete"
        for tool_call in most_recent_message.tool_calls
    )

    # 如果满足任一终止条件，则退出
    if exceeded_allowed_iterations or no_tool_calls or research_complete_tool_call:
        return Command(
            goto=END,
            update={
                "notes": get_notes_from_tool_calls(supervisor_messages),
                "research_brief": state.get("research_brief", ""),
            },
        )

    # Step 2: 处理所有工具调用（think_tool 和 ConductResearch 一起）
    all_tool_messages = []
    update_payload = {"supervisor_messages": []}

    # 处理 think_tool 调用（策略性反思）
    think_tool_calls = [
        tool_call
        for tool_call in most_recent_message.tool_calls
        if tool_call["name"] == "think_tool"
    ]

    for tool_call in think_tool_calls:
        reflection_content = tool_call["args"]["reflection"]
        all_tool_messages.append(
            ToolMessage(
                content=f"Reflection recorded: {reflection_content}",
                name="think_tool",
                tool_call_id=tool_call["id"],
            )
        )

    # 处理 ConductResearch 调用（研究任务委派）
    conduct_research_calls = [
        tool_call
        for tool_call in most_recent_message.tool_calls
        if tool_call["name"] == "ConductResearch"
    ]

    if conduct_research_calls:
        try:
            # 限制并发的研究单元数量，以防止资源耗尽
            allowed_conduct_research_calls = conduct_research_calls[
                : configurable.max_concurrent_research_units
            ]
            overflow_conduct_research_calls = conduct_research_calls[
                configurable.max_concurrent_research_units :
            ]

            # 并行执行研究任务
            research_tasks = [
                researcher_subgraph.ainvoke(
                    {
                        "researcher_messages": [
                            HumanMessage(content=tool_call["args"]["research_topic"])
                        ],
                        "research_topic": tool_call["args"]["research_topic"],
                    },
                    config,
                )
                for tool_call in allowed_conduct_research_calls
            ]

            tool_results = await asyncio.gather(*research_tasks)

            # 创建包含研究结果的工具消息
            for observation, tool_call in zip(
                tool_results, allowed_conduct_research_calls
            ):
                all_tool_messages.append(
                    ToolMessage(
                        content=observation.get(
                            "compressed_research",
                            "Error synthesizing research report: Maximum retries exceeded",
                        ),
                        name=tool_call["name"],
                        tool_call_id=tool_call["id"],
                    )
                )

            # 处理超出限制的研究调用，并返回错误消息
            for overflow_call in overflow_conduct_research_calls:
                all_tool_messages.append(
                    ToolMessage(
                        content=f"Error: Did not run this research as you have already exceeded the maximum number of concurrent research units. Please try again with {configurable.max_concurrent_research_units} or fewer research units.",
                        name="ConductResearch",
                        tool_call_id=overflow_call["id"],
                    )
                )

            # 聚合所有研究结果中的原始笔记
            raw_notes_concat = "\n".join(
                [
                    "\n".join(observation.get("raw_notes", []))
                    for observation in tool_results
                ]
            )

            if raw_notes_concat:
                update_payload["raw_notes"] = [raw_notes_concat]

        except Exception as e:
            # 处理研究执行错误
            if is_token_limit_exceeded(e, configurable.research_model) or True:
                # 超出 token 限制或其他错误 —— 结束研究阶段
                return Command(
                    goto=END,
                    update={
                        "notes": get_notes_from_tool_calls(supervisor_messages),
                        "research_brief": state.get("research_brief", ""),
                    },
                )

    # Step 3: 返回包含所有工具结果的命令
    update_payload["supervisor_messages"] = all_tool_messages
    return Command(goto="supervisor", update=update_payload)


# Supervisor 子图构建
# 创建 supervisor 工作流，负责管理研究任务的委派与协调
supervisor_builder = StateGraph(SupervisorState, config_schema=Configuration)

# 添加用于研究管理的 supervisor 节点
supervisor_builder.add_node("supervisor", supervisor)  # supervisor 主逻辑
supervisor_builder.add_node("supervisor_tools", supervisor_tools)  # 工具执行处理器

# 定义 supervisor 工作流的边
supervisor_builder.add_edge(START, "supervisor")  # supervisor 入口点

# 编译 supervisor 子图，以便在主工作流中使用
supervisor_subgraph = supervisor_builder.compile()
