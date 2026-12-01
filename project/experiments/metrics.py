"""Shared numerical comparison functions; no execution or approval authority."""
import math


def same_config(a, b) -> bool:
    """Compare all saved solver settings, including defaults."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(
            same_config(a[k], b[k]) for k in a
        )
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(
            same_config(x, y) for x, y in zip(a, b)
        )
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(
            a, b, rel_tol=1e-10, abs_tol=1e-12
        )
    return a == b


def configuration_differences(actual: dict, reference: dict) -> dict:
    """Report differing top-level fields using the existing full-config tolerance."""
    return {
        key: {"actual": actual.get(key), "reference": reference.get(key)}
        for key in sorted(actual.keys() | reference.keys())
        if key not in actual or key not in reference
        or not same_config(actual[key], reference[key])
    }


def relative_difference(reference, actual):
    """Absolute relative difference, with the historical denominator floor."""
    return abs(actual - reference) / max(abs(reference), 1e-30)


def density_errors(reference, actual):
    """Elementwise errors on matching arrays (not a mesh-alignment check)."""
    import numpy as np

    if reference.shape != actual.shape:
        raise ValueError("density array shape differs")
    delta = np.abs(reference - actual)
    return float(np.mean(delta)), float(np.max(delta))
