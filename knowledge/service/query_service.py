"""查询业务服务"""

import atexit
import uuid
import logging
from typing import List, Dict, Any

from knowledge.processor.query_process.main_graph import query_app
from knowledge.utils.observability import tracing
from knowledge.utils.task_util import update_task_status, get_task_result, \
    TASK_STATUS_PROCESSING, TASK_STATUS_COMPLETED, TASK_STATUS_FAILED

logger = logging.getLogger(__name__)

# 评测中台：进程退出前把缓冲区里的 trace 全部上报，避免丢数据。
# 未启用埋点时 tracing.shutdown() 是空操作，不会产生任何影响。
atexit.register(tracing.shutdown)


class QueryService:

    def generate_session_id(self) -> str:
        return str(uuid.uuid4())

    def generate_task_id(self) -> str:
        return str(uuid.uuid4())

    def run_query_graph(self, task_id: str, session_id: str, user_query: str, is_stream: bool):
        """执行 LangGraph 查询流程。
        注意：流式模式的 SSE 队列由路由层在调用前创建。
        """

        # 1. 更新任务状态
        update_task_status(task_id, TASK_STATUS_PROCESSING)

        try:
            # 2. 构建初始状态
            default_state = {
                "original_query": user_query,
                "session_id": session_id,
                "task_id": task_id,
                "is_stream": is_stream,
            }
            # 3. 执行查询图谱
            #    评测中台：一次问答 = 一条 trace；各节点内部再各自挂子 span。
            #    未配置 LANGFUSE_* 时 request_trace 为空操作，行为与改造前一致。
            with tracing.request_trace(
                    name="kb-query",
                    session_id=session_id,
                    user_id=session_id,
                    input={"query": user_query, "is_stream": is_stream},
                    metadata={"task_id": task_id},
            ):
                query_app.invoke(default_state)

            # 4. 成功 → 标记完成
            update_task_status(task_id, TASK_STATUS_COMPLETED)

        except Exception as e:
            logger.error(f"查询流程执行失败: {e}", exc_info=True)
            # 5. 失败 → 标记失败
            update_task_status(task_id, TASK_STATUS_FAILED)

    def get_answer(self, task_id: str) -> str:
        return get_task_result(task_id, "answer", "")

    def get_image_urls(self, task_id: str) -> list:
        import json
        raw = get_task_result(task_id, "image_urls", "")
        if raw:
            try:
                return json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return []
        return []

    def get_history(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        from knowledge.utils.mongo_history_util import get_recent_messages
        records = get_recent_messages(session_id, limit=limit)
        return [
            {
                "_id": str(r.get("_id", "")),
                "session_id": r.get("session_id", ""),
                "role": r.get("role", ""),
                "text": r.get("text", ""),
                "rewritten_query": r.get("rewritten_query", ""),
                "item_names": r.get("item_names", []),
                "image_urls": r.get("image_urls", []),
                "ts": r.get("ts"),
            }
            for r in records
        ]

    def clear_history(self, session_id: str) -> int:
        from knowledge.utils.mongo_history_util import clear_history
        return clear_history(session_id)