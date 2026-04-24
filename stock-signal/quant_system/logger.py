"""logger.py — Centralized logging setup for SIGMA."""

import logging
import os
import yaml
from logging.handlers import RotatingFileHandler


def setup_logger(name: str, config_path: str = "config.yaml") -> logging.Logger:
    try:
        if not os.path.isabs(config_path):
            config_path = os.path.join(os.path.dirname(__file__), config_path)
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        log_level_str = cfg.get("system", {}).get("log_level", "INFO")
        log_file = cfg.get("system", {}).get("log_file", "logs/quant.log")
    except FileNotFoundError:
        log_level_str = "INFO"
        log_file = "logs/quant.log"

    log_level = getattr(logging, log_level_str.upper(), logging.INFO)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    ch.setLevel(log_level)

    fh = RotatingFileHandler(log_file, maxBytes=10 * 1024 * 1024, backupCount=5)
    fh.setFormatter(formatter)
    fh.setLevel(log_level)

    logger.addHandler(ch)
    logger.addHandler(fh)
    return logger
