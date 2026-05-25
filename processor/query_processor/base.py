from abc import abstractmethod, ABC
import logging
from typing import Optional, TypeVar
import logger

from processor.import_processor.import_config import ImportConfig, get_config
from utils.task_utils import add_done_task, add_running_task


T = TypeVar("T")


class NodeBase(ABC):
    name: str = "base_node"

    def __init__(self, config: Optional[ImportConfig] = None):

        self.config = config or get_config()
        self.logger = logging.getLogger(f"query节点来源.{self.name}")

    def __call__(self, state: T) -> T:

        try:
            self.logger.info(f"--- {self.name} 开始啦 ---")
            # 开始：记录节点运行状态
            add_running_task(state['session_id'], self.name, state.get("is_stream"))

            result = self.process(state)

            self.logger.info(f"--- {self.name} 完成啦 ---")
            # 此处加任务追踪，多路搜索节点无法获取session_id，因此需要在process内部处理
            # add_done_task(state.get("session_id"), self.name, state.get("is_stream"))

            return result

        except Exception as e:
            self.logger.error(f"{self.name} 执行失败: {e}")
            raise

    @abstractmethod
    def process(self, state: T) -> T:
        pass
