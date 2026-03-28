"""
Progress tracking with optional tqdm support.

This module provides a thin abstraction layer over tqdm that:
- Works without tqdm installed (graceful degradation)
- Has zero overhead when disabled
- Supports context manager protocol
- Is compatible with both iterator and manual update patterns

Examples
--------
Basic usage with iterator:

>>> from rpqg.monitoring import create_progress_tracker
>>> tracker = create_progress_tracker(enabled=True, total=100, desc="Processing")
>>> for item in tracker.iterate(items):
...     process(item)

Manual update usage:

>>> with create_progress_tracker(enabled=True, total=100) as tracker:
...     for i in range(100):
...         result = compute_something(i)
...         tracker.update(1)

Disabled tracking (zero overhead):

>>> tracker = create_progress_tracker(enabled=False, total=100)
>>> for item in tracker.iterate(items):  # Direct iteration, no overhead
...     process(item)
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Optional, TypeVar

# Check if tqdm is available
try:
    from tqdm import tqdm
    from tqdm.auto import tqdm as tqdm_auto

    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    tqdm = None
    tqdm_auto = None

T = TypeVar("T")

# Global default configuration
_DEFAULT_ENABLED = False


@dataclass
class ProgressConfig:
    """
    Configuration for progress tracking.

    Attributes
    ----------
    enabled : bool
        Whether progress tracking is enabled. Default False for
        maximum computation efficiency.
    use_tqdm : bool
        Whether to use tqdm when available. If False, uses simple
        print-based progress.
    tqdm_kwargs : dict
        Additional keyword arguments to pass to tqdm.
    print_interval : int
        For non-tqdm mode, print every N iterations.
    verbose_level : int
        0: silent, 1: minimal, 2: detailed
    """

    enabled: bool = False
    use_tqdm: bool = True
    tqdm_kwargs: dict = field(default_factory=dict)
    print_interval: int = 100
    verbose_level: int = 1

    def __post_init__(self):
        # Ensure tqdm_kwargs is a dict
        if self.tqdm_kwargs is None:
            self.tqdm_kwargs = {}


def get_default_config() -> ProgressConfig:
    """Get the default progress configuration."""
    return ProgressConfig(enabled=_DEFAULT_ENABLED)


def set_default_progress(enabled: bool) -> None:
    """
    Set the global default for progress tracking.

    Parameters
    ----------
    enabled : bool
        Whether progress tracking should be enabled by default.
    """
    global _DEFAULT_ENABLED
    _DEFAULT_ENABLED = enabled


class ProgressTracker:
    """
    A unified progress tracker supporting both tqdm and fallback modes.

    This class provides a consistent interface for progress tracking
    regardless of whether tqdm is available or enabled.

    Parameters
    ----------
    total : int, optional
        Total number of iterations.
    desc : str, optional
        Description to display.
    config : ProgressConfig, optional
        Configuration object. If None, uses defaults.
    enabled : bool, optional
        Override to enable/disable. If None, uses config.
    **kwargs
        Additional keyword arguments passed to tqdm (if used).
    """

    def __init__(
        self,
        total: Optional[int] = None,
        desc: Optional[str] = None,
        config: Optional[ProgressConfig] = None,
        enabled: Optional[bool] = None,
        **kwargs,
    ):
        self.config = config or get_default_config()
        self._enabled = enabled if enabled is not None else self.config.enabled
        self.total = total
        self.desc = desc
        self.extra_kwargs = kwargs
        self._pbar = None
        self._current = 0
        self._print_count = 0

    @property
    def enabled(self) -> bool:
        """Whether progress tracking is enabled."""
        return self._enabled

    def __enter__(self) -> "ProgressTracker":
        """Context manager entry."""
        if self._enabled:
            self._start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self._close()
        return False

    def _start(self) -> None:
        """Initialize the progress bar."""
        if not self._enabled:
            return

        if self.config.use_tqdm and TQDM_AVAILABLE:
            tqdm_kwargs = {
                "total": self.total,
                "desc": self.desc,
                **self.config.tqdm_kwargs,
                **self.extra_kwargs,
            }
            self._pbar = tqdm_auto(**tqdm_kwargs)
        else:
            # Simple print-based tracking
            if self.config.verbose_level > 0 and self.desc:
                print(f"Starting: {self.desc}")
            self._current = 0
            self._print_count = 0

    def _close(self) -> None:
        """Close the progress bar."""
        if self._pbar is not None:
            self._pbar.close()
            self._pbar = None

    def update(self, n: int = 1) -> None:
        """
        Update the progress by n steps.

        Parameters
        ----------
        n : int
            Number of steps to advance.
        """
        if not self._enabled:
            return

        if self._pbar is not None:
            self._pbar.update(n)
        else:
            self._current += n
            self._print_count += n
            if self.config.verbose_level > 0 and self._print_count >= self.config.print_interval:
                if self.total:
                    pct = 100.0 * self._current / self.total
                    desc = f"{self.desc}: " if self.desc else ""
                    print(f"{desc}{self._current}/{self.total} ({pct:.1f}%)")
                else:
                    desc = f"{self.desc}: " if self.desc else ""
                    print(f"{desc}{self._current} iterations")
                self._print_count = 0

    def set_postfix(self, **kwargs) -> None:
        """
        Set postfix values (tqdm only).

        Parameters
        ----------
        **kwargs
            Key-value pairs to display as postfix.
        """
        if self._pbar is not None:
            self._pbar.set_postfix(**kwargs)

    def set_description(self, desc: str) -> None:
        """
        Set the description.

        Parameters
        ----------
        desc : str
            New description.
        """
        self.desc = desc
        if self._pbar is not None:
            self._pbar.set_description(desc)

    def iterate(self, iterable: Iterable[T]) -> Iterator[T]:
        """
        Wrap an iterable with progress tracking.

        This method provides zero overhead when disabled - it returns
        the iterable directly without any wrapper.

        Parameters
        ----------
        iterable : Iterable[T]
            The iterable to wrap.

        Yields
        ------
        T
            Items from the iterable.
        """
        if not self._enabled:
            # Zero overhead: return iterator directly
            return iter(iterable)

        # Create a generator that tracks progress
        def _tracked_iter():
            self._start()
            try:
                for item in iterable:
                    yield item
                    self.update(1)
            finally:
                self._close()

        return _tracked_iter()

    def wrap(self, iterable: Iterable[T]) -> Iterable[T]:
        """
        Alias for iterate() for compatibility with tqdm.

        Parameters
        ----------
        iterable : Iterable[T]
            The iterable to wrap.

        Returns
        -------
        Iterable[T]
            Wrapped iterable with progress tracking.
        """
        return self.iterate(iterable)


def create_progress_tracker(
    total: Optional[int] = None,
    desc: Optional[str] = None,
    enabled: Optional[bool] = None,
    **kwargs,
) -> ProgressTracker:
    """
    Create a progress tracker with sensible defaults.

    This is the recommended way to create progress trackers in rpqg.
    When enabled=False (the default), the tracker has zero overhead.

    Parameters
    ----------
    total : int, optional
        Total number of iterations.
    desc : str, optional
        Description to display.
    enabled : bool, optional
        Whether to enable tracking. If None, uses global default (False).
    **kwargs
        Additional arguments passed to ProgressTracker.

    Returns
    -------
    ProgressTracker
        A configured progress tracker.

    Examples
    --------
    >>> tracker = create_progress_tracker(total=100, desc="Computing", enabled=True)
    >>> for item in tracker.iterate(range(100)):
    ...     compute(item)
    """
    return ProgressTracker(total=total, desc=desc, enabled=enabled, **kwargs)


def no_progress() -> ProgressTracker:
    """
    Create a disabled progress tracker (zero overhead).

    Returns
    -------
    ProgressTracker
        A progress tracker that does nothing.
    """
    return ProgressTracker(enabled=False)


# Convenience function for quick tqdm wrapping
def progress_bar(
    iterable: Iterable[T],
    *,
    total: Optional[int] = None,
    desc: Optional[str] = None,
    enabled: bool = True,
    **kwargs,
) -> Iterator[T]:
    """
    Convenience function to wrap an iterable with optional progress.

    This function provides a simple way to add progress tracking to
    any loop. When enabled=False, returns the iterable directly with
    zero overhead.

    Parameters
    ----------
    iterable : Iterable[T]
        The iterable to track.
    total : int, optional
        Total number of items (auto-detected for sequences).
    desc : str, optional
        Description to display.
    enabled : bool
        Whether to enable progress tracking. Default True.
    **kwargs
        Additional arguments for tqdm.

    Returns
    -------
    Iterator[T]
        The iterable, optionally wrapped with progress tracking.

    Examples
    --------
    >>> for item in progress_bar(items, desc="Processing"):
    ...     process(item)
    """
    if not enabled:
        return iter(iterable)

    # Try to determine total automatically
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            pass

    tracker = create_progress_tracker(total=total, desc=desc, enabled=enabled, **kwargs)
    return tracker.iterate(iterable)
