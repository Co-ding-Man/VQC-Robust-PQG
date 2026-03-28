"""
Console utilities for cross-platform compatibility.

This module provides utilities for handling console output, particularly
addressing Unicode encoding issues on Windows.
"""

import io
import sys
from contextlib import contextmanager
from typing import Optional, TextIO


def configure_windows_console() -> bool:
    """
    Configure Windows console for Unicode support.

    This function attempts to set up the Windows console to properly
    handle Unicode characters. It should be called at the start of
    any script that may output Unicode characters.

    Returns
    -------
    bool
        True if configuration was successful or not needed, False otherwise.

    Notes
    -----
    On Windows, this:
    1. Enables VT100 escape codes for ANSI color support
    2. Sets console code page to UTF-8 (65001)
    3. Reconfigures stdout/stderr with utf-8 encoding

    On other platforms, this function does nothing and returns True.
    """
    if sys.platform != "win32":
        return True

    success = True

    # Try to enable VT100 escape codes for ANSI color support
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        # Enable ENABLE_VIRTUAL_TERMINAL_PROCESSING
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        pass  # Not critical if this fails

    # Try to set console code page to UTF-8
    try:
        import ctypes

        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    except Exception:
        success = False

    # Reconfigure stdout and stderr with utf-8 encoding and error handling
    try:
        # Use 'replace' error handling to avoid crashes on unencodable chars
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        # Fallback: wrap stdout/stderr
        try:
            sys.stdout = io.TextIOWrapper(
                sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
            )
            sys.stderr = io.TextIOWrapper(
                sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True
            )
        except Exception:
            success = False

    return success


def safe_print(*args, file: Optional[TextIO] = None, **kwargs) -> None:
    """
    Print with Unicode error handling for Windows compatibility.

    This function wraps the built-in print() to handle Unicode encoding
    errors gracefully on Windows consoles.

    Parameters
    ----------
    *args
        Positional arguments to print.
    file : TextIO, optional
        File to print to. Defaults to sys.stdout.
    **kwargs
        Additional keyword arguments passed to print().
    """
    if file is None:
        file = sys.stdout

    try:
        print(*args, file=file, **kwargs)
    except UnicodeEncodeError:
        # Fallback: encode with 'replace' error handling
        text = " ".join(str(arg) for arg in args)
        safe_text = text.encode(file.encoding or "utf-8", errors="replace").decode(
            file.encoding or "utf-8", errors="replace"
        )
        print(safe_text, file=file, **kwargs)


@contextmanager
def unicode_safe_output():
    """
    Context manager for safe Unicode output.

    Within this context, stdout and stderr are configured to handle
    Unicode errors gracefully using the 'replace' error handler.

    Yields
    ------
    None

    Examples
    --------
    >>> with unicode_safe_output():
    ...     print("Unicode: α β γ δ ε")
    """
    old_stdout = sys.stdout
    old_stderr = sys.stderr

    try:
        if hasattr(sys.stdout, "buffer"):
            sys.stdout = io.TextIOWrapper(
                sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
            )
        if hasattr(sys.stderr, "buffer"):
            sys.stderr = io.TextIOWrapper(
                sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True
            )
        yield
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr


# ASCII-safe versions of common symbols for Windows console fallback
SYMBOLS = {
    # Progress indicators
    "check": "✓" if sys.platform != "win32" else "[OK]",
    "cross": "✗" if sys.platform != "win32" else "[X]",
    "arrow": "→" if sys.platform != "win32" else "->",
    "bullet": "•" if sys.platform != "win32" else "*",
    # Greek letters (common in physics/math)
    "alpha": "α" if sys.platform != "win32" else "alpha",
    "beta": "β" if sys.platform != "win32" else "beta",
    "gamma": "γ" if sys.platform != "win32" else "gamma",
    "delta": "δ" if sys.platform != "win32" else "delta",
    "theta": "θ" if sys.platform != "win32" else "theta",
    "omega": "ω" if sys.platform != "win32" else "omega",
    "pi": "π" if sys.platform != "win32" else "pi",
    "sigma": "σ" if sys.platform != "win32" else "sigma",
    # Mathematical symbols
    "approx": "≈" if sys.platform != "win32" else "~=",
    "leq": "≤" if sys.platform != "win32" else "<=",
    "geq": "≥" if sys.platform != "win32" else ">=",
    "neq": "≠" if sys.platform != "win32" else "!=",
    "pm": "±" if sys.platform != "win32" else "+/-",
    "inf": "∞" if sys.platform != "win32" else "inf",
    "deg": "°" if sys.platform != "win32" else "deg",
    # Box drawing (for tables)
    "hline": "─" if sys.platform != "win32" else "-",
    "vline": "│" if sys.platform != "win32" else "|",
    "corner_tl": "┌" if sys.platform != "win32" else "+",
    "corner_tr": "┐" if sys.platform != "win32" else "+",
    "corner_bl": "└" if sys.platform != "win32" else "+",
    "corner_br": "┘" if sys.platform != "win32" else "+",
}


def get_symbol(name: str, fallback: Optional[str] = None) -> str:
    """
    Get a symbol with automatic fallback for Windows.

    Parameters
    ----------
    name : str
        Symbol name (see SYMBOLS dict for available names).
    fallback : str, optional
        Custom fallback if symbol not found.

    Returns
    -------
    str
        The symbol or its ASCII fallback.
    """
    return SYMBOLS.get(name, fallback or name)


def format_progress_message(
    current: int,
    total: int,
    desc: str = "",
    suffix: str = "",
) -> str:
    """
    Format a progress message with cross-platform symbols.

    Parameters
    ----------
    current : int
        Current iteration.
    total : int
        Total iterations.
    desc : str
        Description prefix.
    suffix : str
        Suffix text (e.g., "completed").

    Returns
    -------
    str
        Formatted progress message.
    """
    pct = 100.0 * current / total if total > 0 else 0.0
    arrow = get_symbol("arrow")
    if desc:
        return f"{desc} {arrow} {current}/{total} ({pct:.1f}%) {suffix}".strip()
    return f"{current}/{total} ({pct:.1f}%) {suffix}".strip()


# Auto-configure Windows console on import
if sys.platform == "win32":
    configure_windows_console()
