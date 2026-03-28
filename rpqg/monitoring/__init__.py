"""
Monitoring and progress tracking module for rpqg.

This module provides tools for:
- Progress tracking with optional tqdm integration
- Console output utilities for cross-platform compatibility
- Resource monitoring (optional)
- Logging utilities

Key Design Principles:
- Monitoring is completely optional and doesn't affect computation
- Zero overhead when disabled
- Clean separation between computation and monitoring
"""

from .console import (
    SYMBOLS,
    configure_windows_console,
    format_progress_message,
    get_symbol,
    safe_print,
    unicode_safe_output,
)
from .progress import (
    ProgressConfig,
    ProgressTracker,
    create_progress_tracker,
    get_default_config,
    no_progress,
    progress_bar,
    set_default_progress,
)

__all__ = [
    # Progress tracking
    "ProgressConfig",
    "ProgressTracker",
    "create_progress_tracker",
    "get_default_config",
    "set_default_progress",
    "no_progress",
    "progress_bar",
    # Console utilities
    "configure_windows_console",
    "safe_print",
    "unicode_safe_output",
    "get_symbol",
    "format_progress_message",
    "SYMBOLS",
]
