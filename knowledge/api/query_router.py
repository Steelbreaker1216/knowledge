"""查询路由"""

import os
import asyncio
import uvicorn
from fastapi import FastAPI, BackgroundTasks, HTTPException, Request, Depends
from fastapi.responses import FileResponse, StreamingResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from knowledge.core.deps import get_query_service
from knowledge.core.paths import get_front_page_dir, get_local_base_dir
from knowledge.processor.query_process.base import setup_logging
from knowledge.schema.query_schema import QueryRequest, QueryResponse, StreamSubmitResponse
from knowledge.service.query_service import QueryService
from knowledge.utils.media_util import MEDIA_URL_PREFIX
from knowledge.utils.observability import tracing
from knowledge.utils.sse_util import sse_generator, create_sse_queue


def create_app() -> FastAPI:
    app = FastAPI(title="Query Service", description="知识库查询服务")

    # 评测中台：启动时预热客户端（未配置 LANGFUSE_* 时静默跳过）
    tracing.init()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    # http://localhost:8001/front/chat.html
    front_page_dir = get_front_page_dir()
    if front_page_dir and os.path.exists(front_page_dir):
        app.mount("/front", StaticFiles(directory=front_page_dir))

    # 知识库图片静态目录：把 temp_data 下的图片通过 /media/... 暴露给浏览器。
    # 导入时若 MinIO 不可用，切片里会保留本地绝对路径，靠这个挂载点兜底。
    local_base_dir = get_local_base_dir()
    if local_base_dir and os.path.exists(local_base_dir):
        app.mount(MEDIA_URL_PREFIX, StaticFiles(directory=local_base_dir), name="media")

    register_routes(app)
    return app


def register_routes(app: FastAPI):
    @app.get("/health", include_in_schema=False)
    async def health():
        """健康检查：前端据此判断后端是否已启动（支持 file:// 双击打开的场景）"""
        return {"status": "ok", "service": "query"}

    @app.get("/", include_in_schema=False)
    async def index():
        """根路径重定向到问答页面，避免直接访问域名时看到 404"""
        return RedirectResponse(url="/chat.html", status_code=307)

    @app.get("/chat.html")
    async def chat_page():
        path = os.path.join(get_front_page_dir(), "chat.html")
        if not os.path.exists(path):
            raise HTTPException(status_code=404, detail="chat.html not found")
        return FileResponse(path)

    @app.post("/query", response_model=QueryResponse | StreamSubmitResponse)
    async def query(
            request: QueryRequest,
            background_tasks: BackgroundTasks,
            service: QueryService = Depends(get_query_service),
    ):

        # 1. 获取session_id
        session_id = request.session_id or service.generate_session_id()

        # 2. 获取任务_id
        task_id = service.generate_task_id()

        # 3. 开启流式
        if request.is_stream:
            # 3.1 必须在返回响应前创建队列，否则前端请求 /stream 时队列不存在
            create_sse_queue(task_id)

            # 3.2 后台运行graph
            background_tasks.add_task(
                service.run_query_graph, task_id, session_id, request.query, True
            )

            # 3.3 返回响应
            return StreamSubmitResponse(
                message="Query submitted", session_id=session_id, task_id=task_id
            )

        # 4. 非流式：丢到线程池[默认]避免阻塞事件循环
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None, service.run_query_graph, task_id, session_id, request.query, False
        )

        # 5. 获取答案和图片URL
        answer = service.get_answer(task_id)
        image_urls = service.get_image_urls(task_id)

        # 6. 返回答案
        return QueryResponse(
            message="处理完成", session_id=session_id,
            answer=answer, task_id=task_id,
            image_urls=image_urls,
        )

    @app.get("/stream/{task_id}")
    async def stream(task_id: str, request: Request) -> StreamingResponse:
        return StreamingResponse(
            sse_generator(task_id, request), media_type="text/event-stream",
        )

    @app.get("/history/{session_id}")
    async def get_history(
            session_id: str, limit: int = 50,
            service: QueryService = Depends(get_query_service),
    ):
        try:
            items = service.get_history(session_id, limit)
            return {"session_id": session_id, "items": items}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"history error: {e}")

    @app.delete("/history/{session_id}")
    async def clear_chat_history(
            session_id: str,
            service: QueryService = Depends(get_query_service),
    ):
        count = service.clear_history(session_id)
        return {"message": "History cleared", "deleted_count": count}


if __name__ == "__main__":
    setup_logging()
    uvicorn.run(app=create_app(), host="0.0.0.0", port=8001)