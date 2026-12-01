"""Process environment for numerical workers (never used for model calls)."""
from __future__ import annotations

import os
from collections.abc import Mapping


def numerical_environment(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Copy runtime settings, excluding model/provider and obvious secret variables.

    This is a defense-in-depth filter, not a sandbox or a guarantee that an
    arbitrary environment contains no secrets. Never mutate the parent environment.
    """
    source = os.environ if source is None else source
    result = {}
    for key, value in source.items():
        name = key.upper()
        if name.startswith(("AZURE_", "ANTHROPIC_", "OPENAI_", "FORMULATION_")):
            continue
        if any(part in name for part in ("API_KEY", "TOKEN", "SECRET", "PASSWORD")):
            continue
        result[key] = value
    result.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return result
