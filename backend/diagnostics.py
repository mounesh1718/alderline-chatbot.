"""Privacy-conscious terminal diagnostics for chatbot requests."""

import logging
from contextvars import ContextVar

request_id = ContextVar("alderline_request_id", default="-")
logger = logging.getLogger("alderline")
logger.setLevel(logging.INFO)
logger.propagate = False
if not any(getattr(handler, "_alderline_handler", False) for handler in logger.handlers):
    handler = logging.StreamHandler()
    handler._alderline_handler = True
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(handler)


def event(message, *args, level=logging.INFO):
    logger.log(level, "[request %s] " + message, request_id.get(), *args)


def error_info(error):
    """Do not log exception text, which can include request data or credentials."""
    code = getattr(error, "code", None)
    return f"{type(error).__name__} (HTTP {code})" if type(code) is int else type(error).__name__
