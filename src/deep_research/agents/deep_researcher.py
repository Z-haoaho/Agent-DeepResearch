"""Deep Research Agent 的主要 LangGraph 实现。"""

from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    get_buffer_string,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from deep_research.agents.supervisor import supervisor_subgraph
from deep_research.configs.configuration import Configuration
from deep_research.prompts.deep_researcher import (
    clarify_with_user_instructions,
    final_report_generation_prompt,
    lead_researcher_prompt,
    transform_messages_into_research_topic_prompt,
)
from deep_research.schemas.state import (
    AgentInputState,
    AgentState,
)
from deep_research.schemas.output import (
    ClarifyWithUser,
    ResearchQuestion,
)
from deep_research.utils.misc import (
    get_api_key_for_model,
    get_today_str,
)
from deep_research.utils.token_limit_exceeded import (
    get_model_token_limit,
    is_token_limit_exceeded,
)

# 初始化一个可配置模型,供我们在整个 Agent 流程中使用
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)


async def clarify_with_user(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["write_research_brief", "__end__"]]:
    """分析用户消息，并在研究范围不明确时提出澄清问题。

    此函数判断用户请求在进入研究之前是否需要澄清。如果澄清功能已禁用或不需要澄清，则直接进入研究。

    Args:
        state: 当前代理状态，包含用户消息
        config: 运行时配置，包含模型设置与偏好

    Returns:
        Command，要么以澄清问题结束（__end__），要么继续进入研究简报（write_research_brief）节点
    """

    # Step 1: 检查配置中是否启用了澄清功能
    configurable = Configuration.from_runnable_config(config)
    if not configurable.allow_clarification:
        # 跳过澄清步骤,直接开展研究
        return Command(goto="write_research_brief")

    # Step 2: 为结构化澄清分析准备模型
    messages = state["messages"]
    model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
    }

    # 配置带有结构化输出和重试逻辑的模型
    clarification_model = (
        configurable_model.with_structured_output(ClarifyWithUser)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(model_config)
    )

    # Step 3: 分析是否需要作出澄清
    prompt_content = clarify_with_user_instructions.format(
        messages=get_buffer_string(messages), date=get_today_str()
    )
    response = await clarification_model.ainvoke([HumanMessage(content=prompt_content)])

    # Step 4: 根据澄清分析确定路线
    if response.need_clarification:
        # 结尾向用户提出明确的问题
        return Command(
            goto=END, update={"messages": [AIMessage(content=response.question)]}
        )
    else:
        # 携带验证消息继续开展研究
        return Command(
            goto="write_research_brief",
            update={"messages": [AIMessage(content=response.verification)]},
        )


async def write_research_brief(
    state: AgentState, config: RunnableConfig
) -> Command[Literal["research_supervisor"]]:
    """将用户消息转换为结构化的研究简报，并初始化研究主管。

    此函数分析用户消息并生成一份聚焦的研究简报，用于指导研究主管。
    它同时还会设置初始的研究主管上下文，包含相应的提示词和指令。

    Args:
        state: 当前 Agent 状态，包含用户消息
        config: 运行时配置，包含模型设置

    Returns:
        Command，用于带着已初始化的上下文继续进入研究主管（research_supervisor）节点
    """

    # Step 1: 设置研究模型以支持结构化输出
    configurable = Configuration.from_runnable_config(config)
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"],
    }

    # 配置模型以支持结构化的研究问题生成
    research_model = (
        configurable_model.with_structured_output(
            ResearchQuestion,
            strict=True,  # NOTE: 调用工具时的参数符合 schema
            extra_body={"thinking": {"type": "disabled"}},  # NOTE: 关闭思考模式
        )
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )

    # Step 2: 根据用户消息生成结构化的研究简报
    prompt_content = transform_messages_into_research_topic_prompt.format(
        messages=get_buffer_string(state.get("messages", [])), date=get_today_str()
    )
    response = await research_model.ainvoke([HumanMessage(content=prompt_content)])

    # Step 3: 使用研究简报和指令初始化研究主管
    supervisor_system_prompt = lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=configurable.max_concurrent_research_units,
        max_researcher_iterations=configurable.max_researcher_iterations,
    )

    return Command(
        goto="research_supervisor",
        update={
            "research_brief": response.research_brief,
            "supervisor_messages": {
                "type": "override",
                "value": [
                    SystemMessage(content=supervisor_system_prompt),
                    HumanMessage(content=response.research_brief),
                ],
            },
        },
    )


async def final_report_generation(state: AgentState, config: RunnableConfig):
    """生成最终的完整研究报告，并带有针对 token 限制的重试逻辑。

    此函数收集所有研究结果，并使用配置好的报告生成模型，
    将它们整理成一份结构清晰、内容完整的最终报告。

    Args:
        state: Agent 状态，包含研究结果和上下文
        config: 运行时配置，包含模型设置和 API 密钥

    Returns:
        字典（Dictionary），包含最终报告和已清空状态
    """

    # Step 1: 提取研究结果并准备清理状态
    notes = state.get("notes", [])
    cleared_state = {"notes": {"type": "override", "value": []}}
    findings = "\n".join(notes)

    # Step 2: 配置最终报告生成模型
    configurable = Configuration.from_runnable_config(config)
    writer_model_config = {
        "model": configurable.final_report_model,
        "max_tokens": configurable.final_report_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.final_report_model, config),
        "tags": ["langsmith:nostream"],
    }

    # Step 3: 尝试生成报告，并带有针对 token 限制的重试逻辑
    max_retries = 3
    current_retry = 0
    findings_token_limit = None

    while current_retry <= max_retries:
        try:
            # 创建一个包含所有研究上下文的完整提示词 prompt
            final_report_prompt = final_report_generation_prompt.format(
                research_brief=state.get("research_brief", ""),
                messages=get_buffer_string(state.get("messages", [])),
                findings=findings,
                date=get_today_str(),
            )

            # 生成最终报告
            final_report = await configurable_model.with_config(
                writer_model_config
            ).ainvoke([HumanMessage(content=final_report_prompt)])

            # 返回成功生成的报告
            return {
                "final_report": final_report.content,
                "messages": [final_report],
                **cleared_state,
            }

        except Exception as e:
            # 处理超出 token 限制的错误，并进行渐进式截断
            if is_token_limit_exceeded(e, configurable.final_report_model):
                current_retry += 1

                if current_retry == 1:
                    # 首次重试：确定初始截断限制
                    model_token_limit = get_model_token_limit(
                        configurable.final_report_model
                    )
                    if not model_token_limit:
                        return {
                            "final_report": f"Error generating final report: Token limit exceeded, however, we could not determine the model's maximum context length. Please update the model map in deep_researcher/utils.py with this information. {e}",
                            "messages": [
                                AIMessage(
                                    content="Report generation failed due to token limits"
                                )
                            ],
                            **cleared_state,
                        }
                    # 使用 token 上限的 4 倍作为截断的字符近似值
                    findings_token_limit = model_token_limit * 4
                else:
                    # 后续重试：每次减少 10%
                    findings_token_limit = int(findings_token_limit * 0.9)

                # 截断研究结果并重试
                findings = findings[:findings_token_limit]
                continue
            else:
                # 非 token 限制错误：立即返回错误
                return {
                    "final_report": f"Error generating final report: {e}",
                    "messages": [
                        AIMessage(content="Report generation failed due to an error")
                    ],
                    **cleared_state,
                }

    # Step 4: 如果所有重试均已用尽，则返回失败结果
    return {
        "final_report": "Error generating final report: Maximum retries exceeded",
        "messages": [
            AIMessage(content="Report generation failed after maximum retries")
        ],
        **cleared_state,
    }


# Deep Researcher 主图构建
# 创建完整的深度研究工作流，从用户输入到最终报告
deep_researcher_builder = StateGraph(
    AgentState, input=AgentInputState, config_schema=Configuration
)

# 为完整的研究流程添加主工作流节点
deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)  # 用户澄清阶段
deep_researcher_builder.add_node(
    "write_research_brief", write_research_brief
)  # 研究规划阶段
deep_researcher_builder.add_node(
    "research_supervisor", supervisor_subgraph
)  # 研究执行阶段
deep_researcher_builder.add_node(
    "final_report_generation", final_report_generation
)  # 报告生成阶段

# 定义主工作流的边（edges），用于顺序执行
deep_researcher_builder.add_edge(START, "clarify_with_user")  # 入口点
deep_researcher_builder.add_edge(
    "research_supervisor", "final_report_generation"
)  # 研究阶段到报告阶段
deep_researcher_builder.add_edge("final_report_generation", END)  # 最终出口点

# 编译完整的 deep_researcher 工作流
deep_researcher = deep_researcher_builder.compile()
