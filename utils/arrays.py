"""Reusable numpy-array field type for pydantic v2 substates.

`NDArrayF` validates list / np.ndarray input -> float np.ndarray (so nodes get
real numpy), and serializes -> nested list on model_dump()/JSON (so the state
checkpoints and reconstructs cleanly; plan Section III).

Any model declaring an NDArrayF field must set
`model_config = ConfigDict(arbitrary_types_allowed=True, ...)`.
"""
from __future__ import annotations

from typing import Annotated, Any

import numpy as np
from pydantic import BeforeValidator, PlainSerializer


def _to_float_array(v: Any) -> Any:
    """Coerce input to a float ndarray; pass None through (for Optional fields)."""
    if v is None:
        return None
    return np.asarray(v, dtype=float)


def _serialize_array(v: Any) -> Any:
    """Serialize an ndarray to nested lists (JSON / H5 friendly)."""
    if v is None:
        return None
    return np.asarray(v).tolist()


# Float ndarray field type, reused across every array-bearing substate.
NDArrayF = Annotated[
    np.ndarray,
    BeforeValidator(_to_float_array),
    PlainSerializer(_serialize_array, return_type=list, when_used="always"),
]
