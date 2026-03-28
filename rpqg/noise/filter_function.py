"""Backward-compatible wrapper for filter-function computations.

New development should use the unified implementation in :mod:`rpqg.filter_function`.

This module exists only to preserve historical imports like::

    from rpqg.noise.filter_function import calcu_psd_Vns

The public functions keep the original tuple-returning behavior.
"""

from __future__ import annotations

from rpqg.filter_function import (
    calcu_psd_Hc as _calcu_psd_Hc,
)
from rpqg.filter_function import (
    calcu_psd_Vns as _calcu_psd_Vns,
)
from rpqg.filter_function import (
    calcu_psd_Vns_Hc as _calcu_psd_Vns_Hc,
)
from rpqg.filter_function import (
    calcu_robust_infide_Hc as _calcu_robust_infide_Hc,
)
from rpqg.filter_function import (
    calcu_robust_infide_Vns as _calcu_robust_infide_Vns,
)
from rpqg.filter_function import (
    calcu_robust_infide_Vns_Hc as _calcu_robust_infide_Vns_Hc,
)

__all__ = [
    "calcu_psd_Hc",
    "calcu_psd_Vns",
    "calcu_psd_Vns_Hc",
    "calcu_robust_infide_Hc",
    "calcu_robust_infide_Vns",
    "calcu_robust_infide_Vns_Hc",
]


def calcu_psd_Hc(*args, **kwargs):
    result = _calcu_psd_Hc(*args, **kwargs)
    return result.unitary, result.filter_functions


def calcu_psd_Vns(*args, **kwargs):
    result = _calcu_psd_Vns(*args, **kwargs)
    return result.unitary, result.filter_functions


def calcu_robust_infide_Hc(*args, **kwargs):
    # Keep legacy tuple return by default.
    kwargs.setdefault("return_structured", False)
    return _calcu_robust_infide_Hc(*args, **kwargs)


def calcu_robust_infide_Vns(*args, **kwargs):
    # Keep legacy tuple return by default.
    kwargs.setdefault("return_structured", False)
    return _calcu_robust_infide_Vns(*args, **kwargs)


def calcu_psd_Vns_Hc(*args, **kwargs):
    return _calcu_psd_Vns_Hc(*args, **kwargs)


def calcu_robust_infide_Vns_Hc(*args, **kwargs):
    return _calcu_robust_infide_Vns_Hc(*args, **kwargs)
