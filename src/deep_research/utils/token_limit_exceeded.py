##########################
# Token Limit Exceeded Utils
##########################


from langchain_core.messages import AIMessage, MessageLikeRepresentation


def is_token_limit_exceeded(exception: Exception, model_name: str = None) -> bool:
    """判断某个异常是否表示令牌/上下文限制被超出。

    Args:
        exception: 要分析的异常
        model_name: 可选的模型名称，用于优化提供商的检测

    Returns:
        如果该异常表示超出令牌限制，则返回 True；否则返回 False
    """

    error_str = str(exception).lower()

    # Step 1: 如果可用，则根据模型名称确定提供商
    provider = None
    if model_name:
        model_str = str(model_name).lower()
        if model_str.startswith("openai:"):
            provider = "openai"
        elif model_str.startswith("anthropic:"):
            provider = "anthropic"
        elif model_str.startswith("gemini:") or model_str.startswith("google:"):
            provider = "gemini"

    # Step 2: 检查各提供商特定的令牌限制模式
    if provider == "openai":
        return _check_openai_token_limit(exception, error_str)
    elif provider == "anthropic":
        return _check_anthropic_token_limit(exception, error_str)
    elif provider == "gemini":
        return _check_gemini_token_limit(exception, error_str)

    # Step 3: 如果提供商未知，则检查所有提供商
    return (
        _check_openai_token_limit(exception, error_str)
        or _check_anthropic_token_limit(exception, error_str)
        or _check_gemini_token_limit(exception, error_str)
    )


def _check_openai_token_limit(exception: Exception, error_str: str) -> bool:
    """检查异常是否表示 OpenAI 的令牌限制被超出。"""

    # 分析异常元数据（metadata）
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, "__module__", "")

    # 检查这是否是 OpenAI 的异常
    is_openai_exception = (
        "openai" in exception_type.lower() or "openai" in module_name.lower()
    )

    # 检查典型的 OpenAI 令牌限制错误类型
    is_request_error = class_name in ["BadRequestError", "InvalidRequestError"]

    if is_openai_exception and is_request_error:
        # 在错误消息中查找与令牌（token）相关的关键词
        token_keywords = ["token", "context", "length", "maximum context", "reduce"]
        if any(keyword in error_str for keyword in token_keywords):
            return True

    # 检查特定的 OpenAI 错误代码
    if hasattr(exception, "code") and hasattr(exception, "type"):
        error_code = getattr(exception, "code", "")
        error_type = getattr(exception, "type", "")

        if (
            error_code == "context_length_exceeded"
            or error_type == "invalid_request_error"
        ):
            return True

    return False


def _check_anthropic_token_limit(exception: Exception, error_str: str) -> bool:
    """检查异常是否表示 Anthropic 的令牌限制被超出。"""

    # 分析异常元数据（metadata）
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, "__module__", "")

    # 检查这是否是 Anthropic 的异常
    is_anthropic_exception = (
        "anthropic" in exception_type.lower() or "anthropic" in module_name.lower()
    )

    # 检查 Anthropic 特有的错误模式
    is_bad_request = class_name == "BadRequestError"

    if is_anthropic_exception and is_bad_request:
        # Anthropic 使用特定的错误消息来表示令牌限制
        if "prompt is too long" in error_str:
            return True

    return False


def _check_gemini_token_limit(exception: Exception, error_str: str) -> bool:
    """检查异常是否表示 Google/Gemini 的令牌限制被超出。"""

    # 分析异常元数据（metadata）
    exception_type = str(type(exception))
    class_name = exception.__class__.__name__
    module_name = getattr(exception.__class__, "__module__", "")

    # 检查这是否是 Google/Gemini 的异常
    is_google_exception = (
        "google" in exception_type.lower() or "google" in module_name.lower()
    )

    # 检查 Google 特有的资源耗尽错误
    is_resource_exhausted = class_name in [
        "ResourceExhausted",
        "GoogleGenerativeAIFetchError",
    ]

    if is_google_exception and is_resource_exhausted:
        return True

    # 检查特定的 Google API 资源耗尽模式
    if "google.api_core.exceptions.resourceexhausted" in exception_type.lower():
        return True

    return False


# NOTE: 此内容可能已过时，或不适用于你的模型。请根据需要更新此内容。
MODEL_TOKEN_LIMITS = {
    "openai:gpt-4.1-mini": 1047576,
    "openai:gpt-4.1-nano": 1047576,
    "openai:gpt-4.1": 1047576,
    "openai:gpt-4o-mini": 128000,
    "openai:gpt-4o": 128000,
    "openai:o4-mini": 200000,
    "openai:o3-mini": 200000,
    "openai:o3": 200000,
    "openai:o3-pro": 200000,
    "openai:o1": 200000,
    "openai:o1-pro": 200000,
    "anthropic:claude-opus-4": 200000,
    "anthropic:claude-sonnet-4": 200000,
    "anthropic:claude-3-7-sonnet": 200000,
    "anthropic:claude-3-5-sonnet": 200000,
    "anthropic:claude-3-5-haiku": 200000,
    "google:gemini-1.5-pro": 2097152,
    "google:gemini-1.5-flash": 1048576,
    "google:gemini-pro": 32768,
    "cohere:command-r-plus": 128000,
    "cohere:command-r": 128000,
    "cohere:command-light": 4096,
    "cohere:command": 4096,
    "mistral:mistral-large": 32768,
    "mistral:mistral-medium": 32768,
    "mistral:mistral-small": 32768,
    "mistral:mistral-7b-instruct": 32768,
    "ollama:codellama": 16384,
    "ollama:llama2:70b": 4096,
    "ollama:llama2:13b": 4096,
    "ollama:llama2": 4096,
    "ollama:mistral": 32768,
    "bedrock:us.amazon.nova-premier-v1:0": 1000000,
    "bedrock:us.amazon.nova-pro-v1:0": 300000,
    "bedrock:us.amazon.nova-lite-v1:0": 300000,
    "bedrock:us.amazon.nova-micro-v1:0": 128000,
    "bedrock:us.anthropic.claude-3-7-sonnet-20250219-v1:0": 200000,
    "bedrock:us.anthropic.claude-sonnet-4-20250514-v1:0": 200000,
    "bedrock:us.anthropic.claude-opus-4-20250514-v1:0": 200000,
    "anthropic.claude-opus-4-1-20250805-v1:0": 200000,
}


def get_model_token_limit(model_string):
    """查找特定模型的令牌上限。

    Args:
        model_string: 要查找的模型标识符字符串

    Returns:
        如果找到，则返回整数形式的令牌上限；如果模型不在查找表中，则返回 None
    """

    # 搜索已知模型的令牌上限
    for model_key, token_limit in MODEL_TOKEN_LIMITS.items():
        if model_key in model_string:
            return token_limit

    # 在查找表中未找到该模型
    return None


def remove_up_to_last_ai_message(
    messages: list[MessageLikeRepresentation],
) -> list[MessageLikeRepresentation]:
    """截断消息历史，删除到最近一条 AI 消息为止（不含该消息）。

    这有助于通过移除最近的上下文来处理超出令牌限制的错误。

    Args:
        messages: 要截断的消息对象列表

    Returns:
        截断后的消息列表，截断到最近一条 AI 消息之前（不含该 AI 消息）
    """

    # 从后向前搜索消息，以找到最近一条 AI 消息
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], AIMessage):
            # 返回最近一条 AI 消息之前（不含该消息）的所有内容
            return messages[:i]

    # 未找到任何 AI 消息，返回原始列表
    return messages
