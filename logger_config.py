import logging
import warnings
import sys
from pathlib import Path

# 1. Suppress noisy third-party warnings (especially casting/NaN warnings in xarray and numpy)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="xarray.core.duck_array_ops")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="rioxarray")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="numpy")
warnings.filterwarnings("ignore", message="invalid value encountered in cast")

def setup_logging(log_file=None):
    """
    Sets up standard Python logging configuration.
    Redirects logs to both console and optionally a log file with beautiful formatting.
    """
    log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    
    # Clear existing handlers to avoid duplicates
    if root_logger.handlers:
        root_logger.handlers.clear()
        
    # Console Handler (writes to stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(logging.Formatter(log_format, date_format))
    root_logger.addHandler(console_handler)
    
    # Optional File Handler
    if log_file:
        log_file_path = Path(log_file)
        log_file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file_path, mode="a", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(log_format, date_format))
        root_logger.addHandler(file_handler)
        
    # Lower log verbosity of noisy third-party libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("pystac_client").setLevel(logging.WARNING)
    logging.getLogger("planetary_computer").setLevel(logging.WARNING)
    logging.getLogger("earthaccess").setLevel(logging.WARNING)
    logging.getLogger("rasterio").setLevel(logging.WARNING)
    logging.getLogger("h5py").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    
    return root_logger

def get_logger(name):
    """
    Returns a configured logger for a specific module.
    """
    return logging.getLogger(name)
