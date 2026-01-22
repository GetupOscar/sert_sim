"""Logging utilities."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


def setup_logger(log_file: str | Path, level: int = logging.INFO) -> logging.Logger:
    """Create a logger that logs to file and stdout."""
    logger = logging.getLogger("sert")
    logger.setLevel(level)
    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_file)
    fh.setLevel(level)
    fh.setFormatter(formatter)

    sh = logging.StreamHandler()
    sh.setLevel(level)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger

