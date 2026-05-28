from abc import ABC, abstractmethod
import logging
from typing import Any, Callable, Optional, TypeVar

from src.graphs.import_graph.import_config import ImportConfig, get_config
from src.observation.exceptions import ProcessError
from src.observation.task_tracker import (
    TASK_STATUS_FAILED,
    add_done_task,
    add_running_task,
    remove_running_task,
    update_task_status,
)

T = TypeVar("T")


class NodeBase(ABC):
    name: str = "base_node"
    degrade_on_error: bool = False
    default_patch: Optional[dict[str, Any] | Callable[[T], dict[str, Any]]] = None

    def __init__(self, config: Optional[ImportConfig] = None):
        self.config = config or get_config()
        self.logger = logging.getLogger(f"[query].{self.name}")

    def _log(self, event: str, session_id: str, **fields) -> None:
        extras = " ".join([f"{k}={v}" for k, v in fields.items() if v is not None])
        if extras:
            self.logger.info(f"node={self.name} event={event} session_id={session_id} {extras}")
        else:
            self.logger.info(f"node={self.name} event={event} session_id={session_id}")

    def __call__(self, state: T) -> T:
        session_id = state["session_id"]
        is_stream = bool(state.get("is_stream", False))
        try:
            self._log("start", session_id, is_stream=int(is_stream))
            add_running_task(session_id, self.name, is_stream)
            self._current_session_id = session_id  # type: ignore[attr-defined]

            result = self.process(state)

            add_done_task(session_id, self.name, is_stream)
            # self._log("done", session_id, is_stream=int(is_stream))
            return result
        except Exception as e:
            self.logger.error(
                f"node={self.name} event=fail session_id={session_id} err={repr(e)}",
                exc_info=True,
            )

            if self.degrade_on_error:
                patch: dict[str, Any] = {}
                if callable(self.default_patch):
                    patch = self.default_patch(state)
                elif isinstance(self.default_patch, dict):
                    patch = self.default_patch

                add_done_task(session_id, self.name, is_stream)
                self._log("done", session_id, degraded=1, is_stream=int(is_stream))
                return {**state, **patch}

            remove_running_task(session_id, self.name, is_stream)
            update_task_status(session_id, TASK_STATUS_FAILED, push_queue=is_stream)
            raise ProcessError(message="节点失败", node_name=self.name, cause=e)
        finally:
            if hasattr(self, "_current_session_id"):
                try:
                    delattr(self, "_current_session_id")
                except Exception:
                    pass

    @abstractmethod
    def process(self, state: T) -> T:
        pass

