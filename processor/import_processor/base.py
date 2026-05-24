import colorlog

from processor.import_processor.import_config import ImportConfig, get_config

from abc import ABC, abstractmethod
from typing import TypeVar, Optional
import logging

from processor.import_processor.exceptions import ImportProcessError
from utils.task_utils import add_done_task, add_running_task

T = TypeVar("T")  # 泛型状态类型


class BaseNode(ABC):
    name: str = "base_node"  # 节点名称，子类应覆盖

    def __init__(self, config: Optional[ImportConfig] = None):

        self.config = config or get_config()
        self.logger = logging.getLogger(f"import节点来源.{self.name}")

    def __call__(self, state: T) -> T:

        try:
            self.logger.warning(f"--- {self.name} 开始啦 ---")
            # 开始：记录节点运行状态
            add_running_task(state["task_id"], self.name)

            result = self.process(state)

             # 结束：记录节点完成状态
            add_done_task(state["task_id"], self.name)
            self.logger.warning(f"--- {self.name} 完成啦 ---")
            
            return result

        except Exception as e:
            self.logger.error(f"{self.name} 执行失败: {e}")
            raise ImportProcessError(
                message="节点失败",
                node_name=self.name,
                cause=e
            )

    @abstractmethod
    def process(self, state: T) -> T:
        pass

    def log_step(self, step_name: str, message: str = ""):
        log_msg = f"[{step_name}]"
        if message:
            log_msg += f" {message}"
        self.logger.info(log_msg)
