##########################
# Model Provider Native Websearch Utils
##########################


def anthropic_websearch_called(response):
    """检测响应中是否使用了 Anthropic 的原生网络搜索。

    Args:
        response: 来自 Anthropic API 的响应对象

    Returns:
        如果调用了网络搜索则返回 True，否则返回 False
    """

    try:
        # 遍历响应元数据（metadata）结构
        usage = response.response_metadata.get("usage")
        if not usage:
            return False

        # 检查服务器端的工具使用信息
        server_tool_use = usage.get("server_tool_use")
        if not server_tool_use:
            return False

        # 查找网络搜索请求的计数
        web_search_requests = server_tool_use.get("web_search_requests")
        if web_search_requests is None:
            return False

        # 如果发起过任何网络搜索请求，则返回 True
        return web_search_requests > 0

    except (AttributeError, TypeError):
        # 处理响应结构不符合预期的情况
        return False


def openai_websearch_called(response):
    """检测响应中是否使用了 OpenAI 的网络搜索功能。

    Args:
        response: 来自 OpenAI API 的响应对象

    Returns:
        如果调用了网络搜索则返回 True，否则返回 False
    """

    # 检查响应元数据（metadata）中的工具输出
    tool_outputs = response.additional_kwargs.get("tool_outputs")
    if not tool_outputs:
        return False

    # 在工具输出中查找网络搜索调用
    for tool_output in tool_outputs:
        if tool_output.get("type") == "web_search_call":
            return True

    return False
