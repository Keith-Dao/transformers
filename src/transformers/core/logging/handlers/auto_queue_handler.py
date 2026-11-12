"""This module contains the automatic queue handler.

This queue handler differs from logging.handlers.QueueHandler by automatically starting the listener and registering the
listener to stop at exit.
"""

import atexit
import logging.handlers
import queue as queue_
from typing import Any, override


def _resolve_handler(handler_name: logging.Handler | str) -> logging.Handler:
    if isinstance(handler_name, logging.Handler):
        return handler_name

    handler = logging.getHandlerByName(handler_name)
    if not handler:
        error_message = f"Handler '{handler_name}' not configured yet."
        raise ValueError(error_message) from ValueError(error_message)

    return handler


class AutoQueueHandler(logging.handlers.QueueHandler):
    """A queue handler that automatically handles the queue listener."""

    def __init__(
        self,
        handlers: list[logging.Handler | str],
        queue: queue_.Queue | None = None,
        *,
        respect_handler_level: bool = True,
    ) -> None:
        """Initialise the automatic queue handler.

        Args:
            handlers:
                The handlers that will make use of the queue entries.
            queue:
                The queue to emit logs to listening handlers on. If not provided, a queue with no limit will be created.
            respect_handler_level:
                If True, the handler's level is respected, else all handlers will receive all messages. Defaults to
                True, which is the opposite of logging.handlers.QueueListner.
        """
        if queue is None:
            queue = queue_.Queue()
        super().__init__(queue)

        self.handlers = handlers
        self.respect_handler_level = respect_handler_level
        self._listener_inited = False

    def _init_listener(self) -> None:
        """Initialise listener if it has not already.

        This function is idempotent.
        """
        if self._listener_inited:
            return

        self._listener_inited = True
        self.listener = logging.handlers.QueueListener(
            self.queue,
            *(_resolve_handler(handler) for handler in self.handlers),
            respect_handler_level=self.respect_handler_level,
        )
        self.listener.start()
        atexit.register(self.close)

    @override
    def emit(self, *args: Any, **kwargs: Any) -> None:
        self._init_listener()
        super().emit(*args, **kwargs)

    @override
    def close(self) -> None:
        if self.listener is not None:
            atexit.unregister(self.close)
            self.listener.stop()
            self.listener = None

        super().close()
