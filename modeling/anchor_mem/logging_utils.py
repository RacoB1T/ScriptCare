import logging
from logging import FileHandler
from typing import Optional


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def setup_logger(log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger('clinical_memory')

    if logger.hasHandlers():
        if log_file:
            if not any(isinstance(h, FileHandler) and h.baseFilename == log_file
                       for h in logger.handlers):
                try:
                    file_handler = logging.FileHandler(log_file)
                    formatter = logging.Formatter(
                        '%(asctime)s - %(levelname)s - %(message)s')
                    file_handler.setFormatter(formatter)
                    logger.addHandler(file_handler)
                except Exception as e:
                    print(f"Error setting up file handler for {log_file}: {e}")
        return logger

    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s')

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file:
        try:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception as e:
            print(f"Error setting up file handler for {log_file}: {e}")

    logger.propagate = False
    return logger
