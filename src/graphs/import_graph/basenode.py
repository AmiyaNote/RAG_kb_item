from src.graphs.import_graph.import_config import ImportConfig, get_config

from abc import ABC, abstractmethod
from typing import TypeVar, Optional
import logging

from src.observation.exceptions import ProcessError
from src.observation.task_tracker import (
    TASK_STATUS_FAILED,
    add_running_task,
    remove_running_task,
    update_task_status,
    add_done_task,
)

T = TypeVar("T")


class BaseNode(ABC):
    name: str = "base_node"

    def __init__(self, config: Optional[ImportConfig] = None):
        self.config = config or get_config()
        self.logger = logging.getLogger(f"[import].{self.name}")

    def _log(self, event: str, task_id: str, **fields) -> None:
        extras = " ".join([f"{k}={v}" for k, v in fields.items() if v is not None])
        if extras:
            self.logger.info(f"node={self.name} event={event} task_id={task_id} {extras}")
        else:
            self.logger.info(f"node={self.name} event={event} task_id={task_id}")

    def __call__(self, state: T) -> T:
        task_id = state["task_id"]
        try:
            self._log("start", task_id)
            add_running_task(task_id, self.name)
            self._current_task_id = task_id  # type: ignore[attr-defined]

            result = self.process(state)

            add_done_task(task_id, self.name)
            # self._log("done", task_id)

            return result

        except Exception as e:
            self.logger.error(
                f"node={self.name} event=fail task_id={task_id} err={repr(e)}",
                exc_info=True,
            )
            remove_running_task(task_id, self.name)
            update_task_status(task_id, TASK_STATUS_FAILED, push_queue=False)
            raise ProcessError(
                message="节点失败",
                node_name=self.name,
                cause=e,
            )
        finally:
            if hasattr(self, "_current_task_id"):
                try:
                    delattr(self, "_current_task_id")
                except Exception:
                    pass

    @abstractmethod
    def process(self, state: T) -> T:
        pass

    def log_step(self, step_name: str, message: str = ""):
        msg = message or ""
        task_id = ""
        try:
            # best-effort: state may not be available here
            task_id = getattr(self, "_current_task_id", "")  # type: ignore[attr-defined]
        except Exception:
            task_id = ""
        if task_id:
            self._log("step", task_id, step=step_name, msg=msg)
        else:
            self.logger.info(f"node={self.name} event=step step={step_name} msg={msg}")

