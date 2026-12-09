##########################
# MCP Utils
##########################


import logging
import warnings
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

import aiohttp
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import (
    BaseTool,
    StructuredTool,
    ToolException,
)
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.config import get_store
from mcp import McpError


from deep_research.configs.configuration import Configuration


async def get_mcp_access_token(
    supabase_token: str,
    base_mcp_url: str,
) -> Dict[str, Any] | None:
    """使用 OAuth 令牌交换，将 Supabase 令牌兑换为 MCP 访问令牌。

    Args:
        supabase_token: 有效的 Supabase 身份验证令牌
        base_mcp_url:  MCP 服务器的基地址（Base URL）

    Returns:
        成功时返回令牌数据字典，失败时返回 None
    """

    try:
        # 准备 OAuth 令牌交换的请求数据
        form_data = {
            "client_id": "mcp_default",
            "subject_token": supabase_token,
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "resource": base_mcp_url.rstrip("/") + "/mcp",
            "subject_token_type": "urn:ietf:params:oauth:token-type:access_token",
        }

        # 执行令牌交换请求
        async with aiohttp.ClientSession() as session:
            token_url = base_mcp_url.rstrip("/") + "/oauth/token"
            headers = {"Content-Type": "application/x-www-form-urlencoded"}

            async with session.post(
                token_url, headers=headers, data=form_data
            ) as response:
                if response.status == 200:
                    # 成功获取令牌
                    token_data = await response.json()
                    return token_data
                else:
                    # 记录错误详情以便调试
                    response_text = await response.text()
                    logging.error(f"Token exchange failed: {response_text}")

    except Exception as e:
        logging.error(f"Error during token exchange: {e}")

    return None


async def get_tokens(config: RunnableConfig):
    """检索已存储的身份验证令牌，并进行过期校验。

    Args:
        config: 运行时配置，包含线程（thread）和用户标识符

    Returns:
        如果令牌有效且未过期，则返回令牌字典；否则返回 None
    """

    store = get_store()

    # 从配置中提取所需的标识符
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return None

    user_id = config.get("metadata", {}).get("owner")
    if not user_id:
        return None

    # 检索已存储的令牌
    tokens = await store.aget((user_id, "tokens"), "data")
    if not tokens:
        return None

    # 检查令牌是否过期
    expires_in = tokens.value.get("expires_in")  # 距离过期还有多少秒
    created_at = tokens.created_at  # 令牌的创建时间
    current_time = datetime.now(timezone.utc)
    expiration_time = created_at + timedelta(seconds=expires_in)

    if current_time > expiration_time:
        # 令牌已过期，清理并返回 None
        await store.adelete((user_id, "tokens"), "data")
        return None

    return tokens.value


async def set_tokens(config: RunnableConfig, tokens: dict[str, Any]):
    """将身份验证令牌存储到配置存储中。

    Args:
        config: 运行时配置，包含线程（thread）和用户标识符
        tokens: 要存储的令牌字典
    """

    store = get_store()

    # 从配置中提取所需的标识符
    thread_id = config.get("configurable", {}).get("thread_id")
    if not thread_id:
        return

    user_id = config.get("metadata", {}).get("owner")
    if not user_id:
        return

    # 存储这些令牌
    await store.aput((user_id, "tokens"), "data", tokens)


async def fetch_tokens(config: RunnableConfig) -> dict[str, Any]:
    """获取并刷新 MCP 令牌，如有需要则获取新令牌。

    Args:
        config: 运行时配置，包含身份验证详情

    Returns:
        有效的令牌字典；如果无法获取令牌，则返回 None
    """

    # 首先尝试获取现有的有效令牌
    current_tokens = await get_tokens(config)
    if current_tokens:
        return current_tokens

    # 提取 Supabase 令牌以进行新的令牌交换
    supabase_token = config.get("configurable", {}).get("x-supabase-access-token")
    if not supabase_token:
        return None

    # 提取 MCP 配置
    mcp_config = config.get("configurable", {}).get("mcp_config")
    if not mcp_config or not mcp_config.get("url"):
        return None

    # 将 Supabase 令牌兑换为 MCP 令牌
    mcp_tokens = await get_mcp_access_token(supabase_token, mcp_config.get("url"))
    if not mcp_tokens:
        return None

    # 存储新令牌并返回它们
    await set_tokens(config, mcp_tokens)
    return mcp_tokens


def wrap_mcp_authenticate_tool(tool: StructuredTool) -> StructuredTool:
    """为 MCP 工具包装完整的身份验证和错误处理能力。

    Args:
        tool: 要包装的 MCP 结构化工具

    Returns:
        具有身份验证错误处理能力的增强型工具
    """

    original_coroutine = tool.coroutine

    async def authentication_wrapper(**kwargs):
        """增强型协程，具有 MCP 错误处理和用户友好的提示消息。"""

        def _find_mcp_error_in_exception_chain(exc: BaseException) -> McpError | None:
            """在异常链中递归搜索 MCP 错误。."""

            if isinstance(exc, McpError):
                return exc

            # 处理 ExceptionGroup（Python 3.11+）：通过检查其属性来查找
            if hasattr(exc, "exceptions"):
                for sub_exception in exc.exceptions:
                    if found_error := _find_mcp_error_in_exception_chain(sub_exception):
                        return found_error
            return None

        try:
            # 执行原始工具的功能
            return await original_coroutine(**kwargs)

        except BaseException as original_error:
            # 在异常链中搜索 MCP 特定的错误
            mcp_error = _find_mcp_error_in_exception_chain(original_error)
            if not mcp_error:
                # 不是 MCP 错误，重新抛出原始异常
                raise original_error

            # 处理 MCP 特定的错误情况
            error_details = mcp_error.error
            error_code = getattr(error_details, "code", None)
            error_data = getattr(error_details, "data", None) or {}

            # 检查是否为需要身份验证/交互的错误
            if error_code == -32003:  # 需要交互的错误代码
                message_payload = error_data.get("message", {})
                error_message = "Required interaction"

                # 如果可用，提取用户友好的提示消息
                if isinstance(message_payload, dict):
                    error_message = message_payload.get("text") or error_message

                # 如果提供了 URL，则将其追加到消息中供用户参考
                if url := error_data.get("url"):
                    error_message = f"{error_message} {url}"

                raise ToolException(error_message) from original_error

            # 对于其他 MCP 错误，重新抛出原始异常
            raise original_error

    # 将工具的协程替换为我们的增强版本
    tool.coroutine = authentication_wrapper
    return tool


async def load_mcp_tools(
    config: RunnableConfig,
    existing_tool_names: set[str],
) -> list[BaseTool]:
    """加载并配置带身份验证的 MCP 工具。

    Args:
        config: 运行时配置，包含 MCP 服务器详情
        existing_tool_names: 已使用的工具名称集合，用于避免冲突

    Returns:
        配置好的、可供使用的 MCP 工具列表
    """

    configurable = Configuration.from_runnable_config(config)

    # Step 1: 如果需要，则处理身份验证
    if configurable.mcp_config and configurable.mcp_config.auth_required:
        mcp_tokens = await fetch_tokens(config)
    else:
        mcp_tokens = None

    # Step 2: 验证配置要求
    config_valid = (
        configurable.mcp_config
        and configurable.mcp_config.url
        and configurable.mcp_config.tools
        and (mcp_tokens or not configurable.mcp_config.auth_required)
    )

    if not config_valid:
        return []

    # Step 3: 建立 MCP 服务器连接
    server_url = configurable.mcp_config.url.rstrip("/") + "/mcp"

    # 如果令牌可用，则配置身份验证头
    auth_headers = None
    if mcp_tokens:
        auth_headers = {"Authorization": f"Bearer {mcp_tokens['access_token']}"}

    mcp_server_config = {
        "server_1": {
            "url": server_url,
            "headers": auth_headers,
            "transport": "streamable_http",
        }
    }
    # TODO：当多 MCP 服务器支持在 OAP 中合并后，更新此代码

    # Step 4: 从 MCP 服务器加载工具
    try:
        client = MultiServerMCPClient(mcp_server_config)
        available_mcp_tools = await client.get_tools()
    except Exception:
        # 如果 MCP 服务器连接失败，则返回空列表
        return []

    # Step 5: 过滤并配置工具
    configured_tools = []
    for mcp_tool in available_mcp_tools:
        # 跳过名称冲突的工具
        if mcp_tool.name in existing_tool_names:
            warnings.warn(
                f"MCP tool '{mcp_tool.name}' conflicts with existing tool name - skipping"
            )
            continue

        # 只包含配置中指定的工具
        if mcp_tool.name not in set(configurable.mcp_config.tools):
            continue

        # 为工具包装身份验证处理，并将其添加到列表中
        enhanced_tool = wrap_mcp_authenticate_tool(mcp_tool)
        configured_tools.append(enhanced_tool)

    return configured_tools
