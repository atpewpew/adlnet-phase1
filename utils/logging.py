"""
Logging utilities with colored output and file logging.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import coloredlogs


def setup_logger(
    name: str,
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
    color: bool = True
) -> logging.Logger:
    """
    Setup a logger with colored console output and optional file logging.
    
    Args:
        name: Logger name
        log_file: Optional path to log file
        level: Logging level
        color: Whether to use colored output
        
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # Don't propagate to root logger
    
    # Remove existing handlers
    logger.handlers = []
    
    # Console handler with colors
    if color:
        coloredlogs.install(
            level=level,
            logger=logger,
            fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            level_styles={
                'debug': {'color': 'cyan'},
                'info': {'color': 'green'},
                'warning': {'color': 'yellow'},
                'error': {'color': 'red'},
                'critical': {'color': 'red', 'bold': True},
            }
        )
    else:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger