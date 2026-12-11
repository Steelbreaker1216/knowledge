"""评测中台（Langfuse）接入层。

设计原则
--------
1. **可选**：没配 ``LANGFUSE_PUBLIC_KEY`` / ``LANGFUSE_SECRET_KEY`` 时，整个模块
   退化为空操作，业务代码照常运行，不建立任何连接、不产生任何网络请求。
2. **不抛异常**：埋点自身的任何失败（建 span、打标签、结束 span、flush）都只记
   debug 日志并吞掉，绝不影响一次真实的查询/导入请求，也不会掩盖业务异常。
3. **不改业务语义**：本模块只做"旁路记录"，不参与任何判断分支，不修改 state。
4. **密钥只走环境变量**：与 ``DASHSCOPE_API_KEY`` 保持同一约定，不写进 ``.env``。

需要设置的环境变量::

    LANGFUSE_PUBLIC_KEY   pk-lf-...
    LANGFUSE_SECRET_KEY   sk-lf-...
    LANGFUSE_HOST         评测中台地址（按实际部署填写，如 http://127.0.0.1:3000）
    LANGFUSE_TRACING_ENABLED   可选，设为 false 可临时关闭埋点
"""

from __future__ import annotations

import hashlib
import logging
import os
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

_PUBLIC_KEY_ENV = "LANGFUSE_PUBLIC_KEY"
_SECRET_KEY_ENV = "LANGFUSE_SECRET_KEY"
_HOST_ENV = "LANGFUSE_HOST"
_ENABLED_ENV = "LANGFUSE_TRACING_ENABLED"

DEFAULT_HOST = "http://127.0.0.1:3000"

# 默认标签，便于在平台里按项目过滤
DEFAULT_TAGS: List[str] = ["shopkeeper-brain"]

_client: Any = None
_handler: Any = None
_initialized = False


# --------------------------------------------------------------------------
# 空实现：未启用埋点时用它占位，调用方不需要写 if
# --------------------------------------------------------------------------
class _NullSpan:
    """不做任何事情的 span，接口与 Langfuse 的 span 对齐。"""

    trace_id: Optional[str] = None
    id: Optional[str] = None

    def update(self, **_: Any) -> "_NullSpan":
        return self

    def end(self, **_: Any) -> "_NullSpan":
        return self


_NULL_SPAN = _NullSpan()


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _enabled_by_env() -> bool:
    """是否具备启用条件：显式关闭优先，其次要求两个密钥都在。"""
    if _env(_ENABLED_ENV).lower() in {"0", "false", "no", "off"}:
        return False
    return bool(_env(_PUBLIC_KEY_ENV)) and bool(_env(_SECRET_KEY_ENV))


def _build_client() -> Any:
    """按需构造 Langfuse 客户端；失败返回 None（埋点降级为空操作）。"""
    global _client, _initialized
    if _initialized:
        return _client
    _initialized = True

    if not _enabled_by_env():
        logger.info(
            "评测中台埋点未启用（缺少 %s / %s），查询与导入链路不受影响。",
            _PUBLIC_KEY_ENV,
            _SECRET_KEY_ENV,
        )
        return None

    try:
        from langfuse import Langfuse

        _client = Langfuse(
            public_key=_env(_PUBLIC_KEY_ENV),
            secret_key=_env(_SECRET_KEY_ENV),
            host=_env(_HOST_ENV) or DEFAULT_HOST,
        )
        logger.info("评测中台埋点已启用，目标：%s", _env(_HOST_ENV) or DEFAULT_HOST)
    except Exception:  # pragma: no cover - 环境问题不应拖垮服务
        logger.debug("初始化评测中台客户端失败，埋点已降级为空操作。", exc_info=True)
        _client = None
    return _client


def reset() -> None:
    """清空缓存的客户端与处理器（仅供测试/切换密钥时使用）。"""
    global _client, _handler, _initialized
    _client = None
    _handler = None
    _initialized = False


def is_enabled() -> bool:
    return _build_client() is not None


def init() -> bool:
    """启动时预热客户端（幂等）。返回是否启用埋点。"""
    enabled = is_enabled()
    if enabled:
        get_handler()
    return enabled


def get_handler() -> Any:
    """全局复用的 LangChain 回调处理器；未启用时返回 None。"""
    global _handler
    if not is_enabled():
        return None
    if _handler is None:
        try:
            from langfuse.langchain import CallbackHandler

            _handler = CallbackHandler()
            logger.info("LangChain 回调处理器创建成功，LLM 调用将自动上报。")
        except Exception:  # pragma: no cover
            logger.debug("创建 LangChain 回调处理器失败，LLM 调用将不上报。", exc_info=True)
            _handler = None
    return _handler


def get_callbacks() -> List[Any]:
    """给 LLM 调用用的 callbacks 列表；未启用时返回空列表（与改造前完全一致）。"""
    handler = get_handler()
    return [handler] if handler is not None else []


# --------------------------------------------------------------------------
# 标识符清洗：Langfuse 要求 user/session id 为 <=200 字符的 US-ASCII
# --------------------------------------------------------------------------
def _safe_id(value: Any, prefix: str) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        text.encode("ascii")
    except UnicodeEncodeError:
        return f"{prefix}-{hashlib.sha1(text.encode('utf-8')).hexdigest()[:16]}"
    return text[:200]


# --------------------------------------------------------------------------
# 数据序列化
# --------------------------------------------------------------------------
def to_jsonable(value: Any) -> Any:
    """把项目里的 dataclass / Enum / 复杂对象转成可上报的普通结构。"""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(asdict(value))
    enum_value = getattr(value, "value", None)  # Enum
    if enum_value is not None and isinstance(enum_value, (str, int)):
        return enum_value
    return str(value)


def _serialize_kwargs(**kwargs: Any) -> Dict[str, Any]:
    return {k: to_jsonable(v) for k, v in kwargs.items() if v is not None}


# --------------------------------------------------------------------------
# 安全进入 / 退出：所有埋点操作都包一层，异常只记日志
# --------------------------------------------------------------------------
def _safe_enter(cm: Any) -> Any:
    try:
        return cm.__enter__()
    except Exception:  # pragma: no cover
        logger.debug("埋点进入失败", exc_info=True)
        return _NULL_SPAN


def _safe_exit(cm: Any, exc: Optional[BaseException]) -> None:
    try:
        if exc is None:
            cm.__exit__(None, None, None)
        else:
            cm.__exit__(type(exc), exc, exc.__traceback__)
    except Exception:  # pragma: no cover
        logger.debug("埋点退出失败", exc_info=True)


class _SafeObservation:
    """对 Langfuse span 的包装：业务代码可以直接调 ``.update()``，
    即使上报失败也不会抛异常打断主流程。"""

    __slots__ = ("_inner", "trace_id", "id")

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        try:
            self.trace_id = getattr(inner, "trace_id", None)
            self.id = getattr(inner, "id", None)
        except Exception:  # pragma: no cover
            self.trace_id = None
            self.id = None

    def update(self, **kwargs: Any) -> "_SafeObservation":
        try:
            self._inner.update(**_serialize_kwargs(**kwargs))
        except Exception:  # pragma: no cover
            logger.debug("更新 span 失败", exc_info=True)
        return self

    def end(self, **kwargs: Any) -> "_SafeObservation":
        try:
            self._inner.end(**_serialize_kwargs(**kwargs))
        except Exception:  # pragma: no cover
            logger.debug("结束 span 失败", exc_info=True)
        return self

    @property
    def raw(self) -> Any:
        """需要底层对象时用（例如评分、自定义属性）。"""
        return self._inner


def _wrap(observation: Any) -> Any:
    if isinstance(observation, _NullSpan):
        return observation
    return _SafeObservation(observation)


def _mark(observation: Any, exc: BaseException) -> None:
    """把业务异常标记到当前 span 上（不吞掉异常本身）。"""
    try:
        observation.update(level="ERROR", status_message=f"{type(exc).__name__}: {exc}")
    except Exception:  # pragma: no cover
        pass


# --------------------------------------------------------------------------
# span 操作
# --------------------------------------------------------------------------
@contextmanager
def span(
        name: str,
        *,
        as_type: str = "span",
        input: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
) -> Iterator[Any]:
    """创建一个子 span；内部抛异常时标记 ERROR 后继续向上抛。"""
    client = _build_client()
    if client is None:
        yield _NULL_SPAN
        return

    try:
        created = client.start_as_current_observation(
            name=name,
            as_type=as_type,
            input=to_jsonable(input),
            metadata=to_jsonable(metadata) if metadata else None,
        )
    except Exception:  # pragma: no cover
        logger.debug("创建 span 失败：%s", name, exc_info=True)
        yield _NULL_SPAN
        return

    observation = _wrap(_safe_enter(created))
    exc_to_raise: Optional[BaseException] = None
    try:
        yield observation
    except BaseException as exc:  # 业务异常：标记后原样上抛
        exc_to_raise = exc
        _mark(observation, exc)
        raise
    finally:
        # 关键：无论成功/失败，退出阶段的埋点异常绝不能掩盖业务异常
        _safe_exit(created, exc_to_raise)


# --------------------------------------------------------------------------
# 一次用户请求 = 一条 trace
# --------------------------------------------------------------------------
@contextmanager
def request_trace(
        name: str,
        *,
        session_id: Any = None,
        user_id: Any = None,
        input: Any = None,
        metadata: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
) -> Iterator[Any]:
    """把一次完整请求（一次问答 / 一次文档导入）包成一条 trace，
    并打上 session_id / user_id / tags，便于在平台侧按维度筛选。"""
    client = _build_client()
    if client is None:
        yield _NULL_SPAN
        return

    try:
        created = client.start_as_current_observation(
            name=name,
            as_type="chain",
            input=to_jsonable(input),
            metadata=_serialize_kwargs(
                session_id=session_id,
                user_id=user_id,
                **(metadata or {}),
            ),
        )
    except Exception:  # pragma: no cover
        logger.debug("创建 trace 失败：%s", name, exc_info=True)
        yield _NULL_SPAN
        return

    observation = _wrap(_safe_enter(created))
    attribute_cm = None
    try:
        from langfuse import propagate_attributes

        candidate = propagate_attributes(
            user_id=_safe_id(user_id, "user"),
            session_id=_safe_id(session_id, "session"),
            tags=tags or DEFAULT_TAGS,
        )
        candidate.__enter__()
        attribute_cm = candidate
    except Exception:  # pragma: no cover
        # 半途失败就不要再去 exit，避免把上下文搞乱
        attribute_cm = None
        logger.debug("注入 session/user 标签失败", exc_info=True)

    exc_to_raise: Optional[BaseException] = None
    try:
        yield observation
    except BaseException as exc:
        exc_to_raise = exc
        _mark(observation, exc)
        raise
    finally:
        if attribute_cm is not None:
            _safe_exit(attribute_cm, exc_to_raise)
        _safe_exit(created, exc_to_raise)


# --------------------------------------------------------------------------
# 辅助函数（全部失败静默）
# --------------------------------------------------------------------------
def update_current(**kwargs: Any) -> None:
    """更新当前 span 的 output / metadata。"""
    client = _build_client()
    if client is None:
        return
    try:
        client.update_current_span(**_serialize_kwargs(**kwargs))
    except Exception:  # pragma: no cover
        logger.debug("更新当前 span 失败", exc_info=True)


def record_score(
        name: str,
        value: Any,
        *,
        trace_id: Optional[str] = None,
        comment: Optional[str] = None,
        data_type: Optional[str] = None,
        session_id: Optional[str] = None,
) -> None:
    """往 trace 上打一个评分（供规则或 LLM 评委使用）。"""
    client = _build_client()
    if client is None:
        return
    try:
        client.create_score(
            name=name,
            value=value,
            trace_id=trace_id or client.get_current_trace_id(),
            comment=comment,
            data_type=data_type,
            session_id=session_id,
        )
    except Exception:  # pragma: no cover
        logger.debug("上报评分失败", exc_info=True)


def current_trace_id() -> Optional[str]:
    client = _build_client()
    if client is None:
        return None
    try:
        return client.get_current_trace_id()
    except Exception:  # pragma: no cover
        return None


def trace_url(trace_id: Optional[str] = None) -> Optional[str]:
    client = _build_client()
    if client is None:
        return None
    try:
        return client.get_trace_url(trace_id=trace_id)
    except Exception:  # pragma: no cover
        return None


def flush() -> None:
    """把缓冲区里的 trace 立刻上报（短生命周期脚本要显式调用）。"""
    client = _build_client()
    if client is None:
        return
    try:
        client.flush()
    except Exception:  # pragma: no cover
        logger.debug("flush 失败", exc_info=True)


def shutdown() -> None:
    """进程退出前调用，确保缓冲区里的 trace 不丢。"""
    client = _build_client()
    if client is None:
        return
    try:
        client.shutdown()
    except Exception:  # pragma: no cover
        logger.debug("shutdown 失败", exc_info=True)


def auth_check() -> Optional[bool]:
    """校验密钥是否可用；未启用时返回 None。"""
    client = _build_client()
    if client is None:
        return None
    try:
        return bool(client.auth_check())
    except Exception:
        logger.debug("评测中台鉴权失败", exc_info=True)
        return False
