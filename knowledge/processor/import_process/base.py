"""
导入流程节点基类

定义统一的节点接口规范，提供通用功能
"""
import time
from abc import ABC, abstractmethod
from typing import TypeVar, Optional
import logging

from knowledge.processor.import_process.config import ImportConfig, get_config
from knowledge.processor.import_process.exceptions import ImportProcessError
from knowledge.utils.observability import tracing
from knowledge.utils.task_util import add_running_task, add_done_task, add_node_duration

T = TypeVar("T")  # 泛型状态类型


# ABC 抽象基类
class BaseNode(ABC):
    """
    导入流程节点基类

    所有节点类都应继承此基类，实现 process 方法。
    基类提供统一的日志、任务追踪和错误处理。

    使用示例:
        class MyNode(BaseNode):
            name = "my_node"

            def process(self, state):
                # 实现具体逻辑
                return state

        # 作为 LangGraph 节点使用
        node = MyNode()
        workflow.add_node("my_node", node)
    """

    name: str = "base_node"  # 节点名称，子类应覆盖

    def __init__(self, config: Optional[ImportConfig] = None):
        """
        初始化节点,为每一个子节点配置属性

        Args:
            config: 配置对象，默认使用全局配置
        """
        self.config = config or get_config()
        self.logger = logging.getLogger(f"import.{self.name}")

    def __call__(self, state: T) -> T:
        """
        节点执行入口

        LangGraph 调用节点时会调用此方法。
        提供统一的日志输出、任务追踪和异常处理。

        Args:
            state: 图状态字典

        Returns:
            更新后的状态字典

        Raises:
            ImportProcessError: 节点执行失败时抛出
        """
        task_id = state.get("task_id", "")
        try:
            # 1. 开始准备执行节点
            self.logger.info(f"--- {self.name} 开始 ---")
            if task_id:
                add_running_task(task_id, self.name)

            start_time = time.time()

            # 2. 执行节点
            result = self._traced_process(state)

            duration = time.time() - start_time

            # 3. 执行节点成功
            self.logger.info(f"--- {self.name} 完成 , 耗时 {duration:.2f}s ---")

            if task_id:
                add_done_task(task_id, self.name)
                add_node_duration(task_id, self.name, duration)

            return result
        except Exception as e:
            self.logger.error(f"{self.name} 执行失败: {e}")
            raise ImportProcessError(
                message=str(e),
                node_name=self.name,
                cause=e
            )

    @abstractmethod
    def process(self, state: T) -> T:
        """
        节点核心处理逻辑

        子类必须实现此方法。

        Args:
            state: 图状态字典

        Returns:
            更新后的状态字典
        """
        pass

    def _traced_process(self, state: T) -> T:
        """在埋点 span 内执行节点逻辑。

        埋点未启用时 tracing.span 是空操作，等价于直接调用 self.process(state)。
        埋点自身失败绝不影响节点逻辑与异常传播。
        """
        with tracing.span(
                name=self.name,
                as_type="span",
                input={"task_id": state.get("task_id", "")},
                metadata={"task_id": state.get("task_id", "")},
        ):
            return self.process(state)

    def log_step(self, step_name: str, message: str = ""):
        """
        记录步骤日志

        Args:
            step_name: 步骤名称
            message: 附加信息
        """
        log_msg = f"[{step_name}]"
        if message:
            log_msg += f" {message}"
        self.logger.info(log_msg)


# 配置日志格式
def setup_logging(level: int = logging.INFO):
    """
    配置导入流程日志（同时加载 .env 环境变量）

    Args:
        level: 日志级别
    """
    # 确保 .env 被加载（显式指定路径，避免 find_dotenv 找不到）
    import os as _os
    from dotenv import load_dotenv as _load_dotenv
    _env_path = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", ".env")
    _load_dotenv(_env_path)

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
