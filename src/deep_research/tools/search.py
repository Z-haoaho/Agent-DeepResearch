"""Search 工具。"""

import asyncio
import logging
from typing import Annotated, List, Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import (
    InjectedToolArg,
    tool,
)
from tavily import AsyncTavilyClient

from deep_research.utils.misc import (
    get_api_key_for_model,
    get_tavily_api_key,
    get_today_str,
)
from deep_research.configs.configuration import Configuration
from deep_research.prompts.researcher import summarize_webpage_prompt
from deep_research.schemas.output import Summary

TAVILY_SEARCH_DESCRIPTION = (
    "一款针对全面、准确且可信的结果进行优化的搜索引擎。"
    "适用于需要回答关于当前事件的问题。"
)


@tool(description=TAVILY_SEARCH_DESCRIPTION)
async def tavily_search(
    queries: List[str],
    max_results: Annotated[int, InjectedToolArg] = 5,
    topic: Annotated[
        Literal["general", "news", "finance"], InjectedToolArg
    ] = "general",
    config: RunnableConfig = None,
) -> str:
    """从 Tavily 搜索 API 获取并总结搜索结果。

    Args:
        queries: 要执行的搜索查询列表
        max_results: 每个查询返回的最大结果数
        topic: 搜索结果的主题过滤器（general、news 或 finance ）
        config: 运行时配置，包含 API 密钥和模型设置

    Returns:
        包含搜索结果的格式化字符串
    """

    # Step 1: 异步执行搜索查询
    search_results = await tavily_search_async(
        queries,
        max_results=max_results,
        topic=topic,
        include_raw_content=True,
        config=config,
    )

    # Step 2: 按 URL 对结果去重，以避免重复处理相同的内容
    unique_results = {}
    for response in search_results:
        for result in response["results"]:
            url = result["url"]
            if url not in unique_results:
                unique_results[url] = {**result, "query": response["query"]}

    # Step 3: 使用配置设置总结（summarization）模型
    configurable = Configuration.from_runnable_config(config)

    # 用于保持在模型 token 限制内的字符数上限（可配置）
    max_char_to_include = configurable.max_content_length

    # 初始化总结（summarization）模型，并设置重试逻辑
    model_api_key = get_api_key_for_model(configurable.summarization_model, config)
    summarization_model = (
        init_chat_model(
            model=configurable.summarization_model,
            max_tokens=configurable.summarization_model_max_tokens,
            api_key=model_api_key,
            tags=["langsmith:nostream"],
        )
        .with_structured_output(Summary)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
    )

    # Step 4: 创建总结任务（跳过空内容）
    async def noop():
        """No-op function for results without raw content."""
        return None

    summarization_tasks = [
        (
            noop()
            if not result.get("raw_content")
            else summarize_webpage(
                summarization_model, result["raw_content"][:max_char_to_include]
            )
        )
        for result in unique_results.values()
    ]

    # Step 5: 并行执行所有总结任务
    summaries = await asyncio.gather(*summarization_tasks)

    # Step 6: 将结果与其摘要合并
    summarized_results = {
        url: {
            "title": result["title"],
            "content": result["content"] if summary is None else summary,
        }
        for url, result, summary in zip(
            unique_results.keys(), unique_results.values(), summaries
        )
    }

    # Step 7: 格式化最终输出
    if not summarized_results:
        return "No valid search results found. Please try different search queries or use a different search API."

    formatted_output = "Search results: \n\n"
    for i, (url, result) in enumerate(summarized_results.items()):
        formatted_output += f"\n\n--- SOURCE {i+1}: {result['title']} ---\n"
        formatted_output += f"URL: {url}\n\n"
        formatted_output += f"SUMMARY:\n{result['content']}\n\n"
        formatted_output += "\n\n" + "-" * 80 + "\n"

    return formatted_output


async def tavily_search_async(
    search_queries,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = True,
    config: RunnableConfig = None,
):
    """异步执行多个 Tavily 搜索查询。

    Args:
        search_queries: 要执行的搜索查询字符串列表
        max_results: 每个查询返回的最大结果数
        topic: 用于过滤结果的主题类别
        include_raw_content: 是否包含完整的网页内容
        config: 运行时配置，用于访问 API 密钥

    Returns:
        来自 Tavily API 的搜索结果字典列表
    """

    # 使用配置中的 API 密钥初始化 Tavily 客户端
    tavily_client = AsyncTavilyClient(api_key=get_tavily_api_key(config))

    # 创建用于并行执行的搜索任务
    search_tasks = [
        tavily_client.search(
            query,
            max_results=max_results,
            include_raw_content=include_raw_content,
            topic=topic,
        )
        for query in search_queries
    ]

    # 并行执行所有搜索查询并返回结果
    search_results = await asyncio.gather(*search_tasks)
    return search_results


async def summarize_webpage(model: BaseChatModel, webpage_content: str) -> str:
    """使用 AI 模型总结网页内容，并带有超时保护。

    Args:
        model: 配置用于总结的聊天模型
        webpage_content: 要总结的原始网页内容

    Returns:
        包含关键摘录的格式化摘要；如果总结失败，则返回原始内容
    """

    try:
        # 创建包含当前日期上下文的提示词
        prompt_content = summarize_webpage_prompt.format(
            webpage_content=webpage_content, date=get_today_str()
        )

        # 执行总结，并设置超时以防止挂起
        summary = await asyncio.wait_for(
            model.ainvoke([HumanMessage(content=prompt_content)]),
            timeout=60.0,  # 总结操作的 60 秒超时
        )

        # 使用结构化的小节来格式化摘要
        formatted_summary = (
            f"<summary>\n{summary.summary}\n</summary>\n\n"
            f"<key_excerpts>\n{summary.key_excerpts}\n</key_excerpts>"
        )

        return formatted_summary

    except asyncio.TimeoutError:
        # 总结期间超时 —— 返回原始内容
        logging.warning(
            "Summarization timed out after 60 seconds, returning original content"
        )
        return webpage_content
    except Exception as e:
        # 总结期间发生其他错误——记录日志并返回原始内容
        logging.warning(
            f"Summarization failed with error: {str(e)}, returning original content"
        )
        return webpage_content
