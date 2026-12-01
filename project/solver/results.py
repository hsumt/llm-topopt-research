"""Read the four-column convergence history written by the structural solver."""
from pathlib import Path
import math

HEADER = "Iteration - Volume - Cs - Sp"


def read_history(path: Path, *, strict: bool = False) -> list[tuple[int, float, float, float]]:
    """Read raw logged values, not full-precision summary or feasibility evidence.

    Live displays may encounter an incomplete file and skip malformed lines.
    Completed-run comparisons must request strict validation and verify row count.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        if strict:
            raise
        return []
    if strict and (not lines or lines[0].strip() != HEADER):
        raise ValueError("Invalid convergence history header")
    rows = []
    for line in lines:
        if not line.strip() or line.strip() == HEADER:
            continue
        try:
            parts = line.split()
            if len(parts) != 4:
                raise ValueError("Expected four convergence columns")
            row = (int(parts[0]), *(float(x) for x in parts[1:]))
            if strict and (row[0] != len(rows) or not all(math.isfinite(x) for x in row)):
                raise ValueError("Nonfinite or nonconsecutive convergence row")
        except ValueError:
            if strict:
                raise
            continue
        rows.append(row)
    if strict and not rows:
        raise ValueError("No convergence rows")
    return rows
