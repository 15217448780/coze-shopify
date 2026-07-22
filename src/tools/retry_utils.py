"""通用重试工具：为外部接口调用提供失败重试能力"""
import time
import logging
from typing import Callable, Optional, TypeVar, Tuple, Type

logger = logging.getLogger(__name__)

T = TypeVar("T")


def call_with_retry(
    func: Callable[[], T],
    retries: int = 2,
    delay: float = 1.0,
    backoff: float = 2.0,
    retry_exceptions: Tuple[Type[BaseException], ...] = (Exception,),
) -> T:
    """
    带指数退避的重试封装。

    :param func: 无参可调用对象（通常用 lambda 包装外部调用）
    :param retries: 最大重试次数（不含首次调用）
    :param delay: 首次重试前等待秒数
    :param backoff: 退避倍数
    :param retry_exceptions: 触发重试的异常类型
    :return: func 的返回值
    :raises: 所有重试均失败时抛出最后一次异常
    """
    last_exc: Optional[BaseException] = None
    for attempt in range(retries + 1):
        try:
            return func()
        except retry_exceptions as exc:
            last_exc = exc
            if attempt < retries:
                wait = delay * (backoff ** attempt)
                logger.warning(f"[call_with_retry] 第 {attempt + 1} 次调用失败: {exc}，{wait:.1f}s 后重试")
                time.sleep(wait)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("call_with_retry: 未知错误")
