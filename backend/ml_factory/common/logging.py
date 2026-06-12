from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key.startswith("mlf_"):
                payload[key.removeprefix("mlf_")] = value
        return json.dumps(payload, default=str)


def configure_logging(service_name: str) -> logging.Logger:
    logger = logging.getLogger()
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logging.getLogger(service_name)


def log_transition(logger: logging.Logger, run_id: str, node: str, status: str, **extra: Any) -> None:
    logger.info(
        "pipeline_transition",
        extra={
            "mlf_run_id": run_id,
            "mlf_node": node,
            "mlf_status": status,
            **{f"mlf_{key}": value for key, value in extra.items()},
        },
    )

