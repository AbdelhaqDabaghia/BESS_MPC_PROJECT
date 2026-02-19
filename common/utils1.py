#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# FICHIER: common/utils.py
# DESCRIPTION: Utilitaires généraux (logging, etc.)
# ═══════════════════════════════════════════════════════════════════════════════
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import sys
from datetime import datetime

# ─────────────────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────────────────

def setup_logging(name: str, level=logging.INFO) -> logging.Logger:
    """
    Setup logger with consistent formatting
    
    Args:
        name: Logger name (usually __name__)
        level: Logging level (default: INFO)
    
    Returns:
        Configured logger instance
    """
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # Console handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    
    # Format
    formatter = logging.Formatter(
        fmt='[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)
    
    logger.addHandler(handler)
    
    return logger

# ─────────────────────────────────────────────────────────────
# OTHER UTILITIES
# ─────────────────────────────────────────────────────────────

def get_timestamp():
    """Get current timestamp as string"""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def print_section(title: str, width: int = 80):
    """Print a formatted section header"""
    separator = "=" * width
    print(f"\n{separator}")
    print(f" {title}")
    print(f"{separator}\n")

# Example usage (if run directly)
if __name__ == "__main__":
    logger = setup_logging(__name__)
    logger.info("Utils module loaded")
    print_section("Test Section")
    print(get_timestamp())