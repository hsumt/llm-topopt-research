"""
Sometimes the LLM describes the correct engineering intent using a representation that does not match the solver-facing convention. 
Normalization attempts to reconcile certain known differences without changing the intended problem.

This applies a limited collection of deterministic corrections to expressions from Pydantic formulation/models.py ProblemSpecs.

The model sometimes returns an interval for ``load_patch``, whose schema instead
requires a scalar HEIGHT. Convert the interval only if it describes the supported
upper-tip patch exactly. Recognized redundant assumptions are removed only after
independent numerical checks against typed fields; everything else stays and is
rejected by the existing assumption gate. This module never invokes an LLM.
"""

from __future__ import annotations

import math
import re

from project.formulation.models import Issue, ProblemSpec, Value

_LENGTHS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254, "inch": 0.0254,
            "inches": 0.0254}
_NUMBER = r"(-?(?:\d+(?:\.\d*)?|\.\d+))"
_PNORM = re.compile(r"(?:the\s+)?p[- ]norm\s+stress\s+aggregation\s+uses\s+exponent\s+p\s*=\s*(\d+)\.?", re.I)
_STRESS_BASIS = re.compile(
    rf"(?:the\s+)?{_NUMBER}\s*(MPa|kPa|Pa|GPa)\s+p[- ]norm\s+limit\s+is\s+a\s+calibrated\s+"
    r"constraint\s+value,?\s+not\s+a\s+material\s+yield\s+limit\s+or\s+peak\s+stress\s+bound\.?", re.I)
_STRESS_SCALES = {"pa": 1.0, "kpa": 1000.0, "mpa": 1000000.0, "gpa": 1000000000.0}
_BAND = re.compile(
    rf"(?:the\s+)?{_NUMBER}\s*mm\s+load\s+band\s+occupies\s+y\s*=\s*{_NUMBER}\s*mm\s+to\s+y\s*=\s*{_NUMBER}\s*mm\s+"
    rf"on\s+the\s+right-hand\s+vertical\s+tip\s+edge\s+at\s+x\s*=\s*{_NUMBER}\s*mm,?\s+"
    rf"through\s+the\s+full\s+{_NUMBER}\s*mm\s+plate\s+thickness\.?", re.I)



# A deliberately narrow source-fidelity rule for the supported L-bracket top edge.
# The original engineer brief is evidence; model-authored region descriptions and
# assumptions are NOT sufficient to silently change numerical BCs.
_COORD = r"(-?(?:\d+(?:\.\d*)?|\.\d+))"
_PARTIAL_TOP_CLAMP = re.compile(
    rf"\b(?:clamp|fix|constrain)\b[^.!?]{{0,240}}?\btop\s+edge\b"
    rf"[^.!?]{{0,240}}?\b(?:vertical\s+arm|top\s+arm)\b"
    rf"[^.!?]{{0,240}}?\bfrom\s*x\s*=\s*{_COORD}\s*(mm|cm|m)?\s*"
    rf"to\s*x\s*=\s*{_COORD}\s*(mm|cm|m)?(?=\W|$)",
    re.I,
)
# Accept "... top edge ... vertical arm ... from ..." AND "... top edge
# ... from ...". This deliberately does not interpret vague 'leftmost' wording
# without explicit numerical endpoints.
_TOP_EDGE_SPAN = re.compile(
    rf"\b(?:clamp|fix|constrain)\b[^.!?]{{0,240}}?\btop\s+edge\b"
    rf"[^.!?]{{0,240}}?\bfrom\s*x\s*=\s*{_COORD}\s*(mm|cm|m)?\s*"
    rf"to\s*x\s*=\s*{_COORD}\s*(mm|cm|m)?(?=\W|$)",
    re.I,
)
_REMAINDER_FREE = re.compile(
    rf"the\s+remainder\s+of\s+the\s+top\s+edge\s+beyond\s+x\s*=\s*{_COORD}\s*"
    rf"to\s+x\s*=\s*{_COORD}\s*(?:mm)?\s+is\s+left\s+free\s*"
    rf"\(no\s+restraint\s+applied\)\.?", re.I,
)
_CLAMP_ONLY = re.compile(
    rf"the\s+clamp\s+applies\s+only\s+to\s+x\s*=\s*{_COORD}\s*"
    rf"to\s+x\s*=\s*{_COORD}\s*mm\s+on\s+the\s+top\s+edge\s+of\s+the\s+vertical\s+arm\s*;\s*"
    rf"the\s+portion\s+from\s+x\s*=\s*{_COORD}\s*to\s+x\s*=\s*{_COORD}\s*mm\s+is\s+free\.?", re.I,
)
_STRESS_BASIS_BENCHMARK = re.compile(
    rf"(?:the\s+)?{_NUMBER}\s*(MPa|kPa|Pa|GPa)\s+p[- ]norm\s+limit\s+is\s+a\s+calibrated\s+"
    r"benchmark\s+value,?\s+not\s+a\s+material\s+yield\s+or\s+peak\s+stress\s+bound\.?", re.I,
)
_STRESS_P_FIRST = re.compile(
    r"(?:the\s+)?stress\s+p[- ]norm\s+aggregation\s+uses\s+exponent\s+p\s*=\s*(\d+)\.?", re.I,
)


def _requested_top_interval(brief: str | None) -> tuple[float, float] | None:
    """Return SI bounds only for one unambiguous explicit positive top clamp.

    Multiple conflicting mentions are not normalized; this function never treats
    free/unclamped or load intervals as new supports.
    """
    if not brief:
        return None
    spans: set[tuple[float, float]] = set()
    for pattern in (_PARTIAL_TOP_CLAMP, _TOP_EDGE_SPAN):
        for match in pattern.finditer(brief):
            lo, lo_unit, hi, hi_unit = match.groups()
            # Explicit units on either endpoint govern both. When neither has
            # units, accept millimetres only if the brief explicitly uses mm
            # dimensions and no competing length unit. Otherwise fail closed.
            if lo_unit and hi_unit and lo_unit.lower() != hi_unit.lower():
                return None
            unit = lo_unit or hi_unit
            if unit is None:
                mentions_mm = bool(re.search(r"\bmm\b", brief, re.I))
                mentions_other = bool(re.search(r"\b(?:cm|inches|inch|meters|metres)\b", brief, re.I))
                if not mentions_mm or mentions_other:
                    return None
                unit = 'mm'
            low = float(lo) * _LENGTHS[unit.lower()]
            high = float(hi) * _LENGTHS[unit.lower()]
            if not all(math.isfinite(v) for v in (low, high)) or not 0 <= low < high:
                return None
            spans.add((low, high))
    return next(iter(spans)) if len(spans) == 1 else None


def _top_support_interval(spec: ProblemSpec) -> tuple[float, float] | None:
    if len(spec.boundary_conditions) != 1:
        return None
    bc = spec.boundary_conditions[0]
    if bc.location != 'top_arm' or (bc.kind or '').lower() not in ('clamped', 'fixed', 'zero_displacement'):
        return None
    if set(bc.components) != {'x', 'y'} or len(bc.components) != 2 or bc.interval is None:
        return None
    interval = bc.interval
    if not isinstance(interval.value, (list, tuple)) or len(interval.value) != 2:
        return None
    scale = _LENGTHS.get((interval.unit or '').strip().lower())
    if scale is None or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in interval.value):
        return None
    values = tuple(v * scale for v in interval.value)
    return values if all(math.isfinite(v) for v in values) else None


def source_alignment_issues(spec: ProblemSpec, original_request: str | None) -> list[Issue]:
    """Block a silent full-edge/mismatched clamp when brief explicitly limits it."""
    requested = _requested_top_interval(original_request)
    dimensions = _geometry_dimensions(spec)
    if requested is None or dimensions is None:
        return []
    _, _, cut, _ = dimensions
    arm = dimensions[0] - cut
    if not (0 <= requested[0] < requested[1] <= arm):
        return [Issue(key='solver_source_clamp_range', field='boundary_conditions.0.interval',
                      description='The clamp interval explicitly requested in the original brief lies outside the supported top arm.',
                      kind='unsupported')]
    typed = _top_support_interval(spec)
    if typed is None or not all(_close(x, y) for x, y in zip(typed, requested)):
        return [Issue(key='solver_source_clamp_mismatch', field='boundary_conditions.0.interval',
                      description='The executable support interval does not match the explicitly requested partial clamp in the original engineer brief. Do not run or assume a full-edge clamp.',
                      kind='data')]
    return []


def _region_agrees_with_support(spec: ProblemSpec, requested: tuple[float,float]) -> bool:
    """Reject normalization if typed support-region prose contradicts the source."""
    if spec.geometry is None:
        return False
    for region in spec.geometry.regions:
        if region.name != 'top_arm':
            continue
        text = region.description
        # Only consider an explicit x-range. Other descriptions do not authorize an edit.
        match = re.search(rf"\bfrom\s+x\s*=\s*{_COORD}\s*(?:mm)?\s+to\s+x\s*=\s*{_COORD}\s*(mm|cm|m)?", text, re.I)
        if match:
            lo, hi, unit = match.groups()
            scale = _LENGTHS[(unit or 'mm').lower()]
            return all(_close(x, y) for x,y in zip((float(lo)*scale,float(hi)*scale),requested))
    return True


def _normalise_support_from_brief(spec: ProblemSpec, brief: str | None, edits: list[dict]) -> None:
    requested = _requested_top_interval(brief)
    dimensions = _geometry_dimensions(spec)
    if requested is None or dimensions is None or len(spec.boundary_conditions) != 1:
        return
    lx, _, cut, _ = dimensions
    if not 0 <= requested[0] < requested[1] <= lx - cut:
        return
    bc = spec.boundary_conditions[0]
    if bc.location != 'top_arm' or (bc.kind or '').lower() not in ('clamped','fixed','zero_displacement'):
        return
    if set(bc.components) != {'x','y'} or len(bc.components) != 2 or bc.interval is not None:
        return
    if not _region_agrees_with_support(spec, requested):
        return
    start, end = requested
    # Only write when all evidence is source-derived and the typed field is missing.
    bc.interval = Value(value=[start * 1000, end * 1000], unit='mm')
    edits.append({'path':'boundary_conditions.0.interval','before':None,
                  'after':{'value':[start * 1000,end * 1000],'unit':'mm'},
                  'rule':'explicit_top_clamp_source_interval'})


def _metres(value: Value) -> float | None:
    scale = _LENGTHS.get((value.unit or "").strip().lower())
    if scale is None or isinstance(value.value, bool) or not isinstance(value.value, (int, float)):
        return None
    result = value.value * scale
    return result if math.isfinite(result) else None


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10)


def _geometry_dimensions(spec: ProblemSpec) -> tuple[float, float, float, float] | None:
    geometry = spec.geometry
    if geometry is None or geometry.template != "lbracket2d_five_holes":
        return None
    values = []
    for field in ("lx", "ly", "cut_length", "thickness"):
        value = geometry.parameters.get(field)
        v = _metres(value) if value is not None else None
        if v is None or v <= 0:
            return None
        values.append(v)
    lx, ly, cut, thickness = values
    if cut >= min(lx, ly):
        return None
    return lx, ly, cut, thickness


def _upper_tip(spec: ProblemSpec) -> bool:
    return (len(spec.loads) == 1 and spec.loads[0].location == "tip_band"
            and (spec.loads[0].kind or "").strip().lower() == "total_force")


def normalize_spec(spec: ProblemSpec, *, original_request: str | None = None) -> tuple[ProblemSpec, list[dict]]:
    """Canonicalize only source-equivalent inputs; do not guess or repair intent.

    Return (spec, provenance entries). The output can be revalidated normally.
    """
    updated = spec.model_copy(deep=True)
    edits: list[dict] = []
    dimensions = _geometry_dimensions(updated)
    geometry = updated.geometry
    _normalise_support_from_brief(updated, original_request, edits)
    if dimensions is not None and _upper_tip(updated) and geometry is not None:
        load_patch = geometry.parameters.get("load_patch")
        if load_patch is not None and isinstance(load_patch.value, (tuple, list)) and len(load_patch.value) == 2:
            lo, hi = load_patch.value
            if (all(not isinstance(n, bool) and isinstance(n, (int, float)) and math.isfinite(n)
                    for n in (lo, hi))):
                unit = (load_patch.unit or "").strip().lower()
                scale = _LENGTHS.get(unit)
                lx, ly, cut, _ = dimensions
                if scale is not None:
                    start_m, end_m = lo * scale, hi * scale
                    height_m = end_m - start_m
                    # The only supported load lies at x=lx and ends at y=ly-cut.
                    # Other intervals MUST remain unsupported, not be relocated.
                    if (0 <= start_m < end_m and _close(end_m, ly - cut)
                            and height_m <= ly - cut and _close(lx, ly)):
                        geometry.parameters["load_patch"] = Value(value=hi - lo, unit=load_patch.unit)
                        edits.append({"path": "geometry.parameters.load_patch", "before": [lo, hi],
                                      "after": hi - lo, "rule": "upper_tip_interval_to_height"})

    if not updated.assumptions:
        return updated, edits

    kept = []
    for statement in updated.assumptions:
        text = statement.strip()
        norm_match = _PNORM.fullmatch(text) or _STRESS_P_FIRST.fullmatch(text)
        if norm_match is not None and updated.optimization is not None and updated.optimization.stress_requirement == "pnorm_limit":
            p = int(norm_match.group(1))
            existing = updated.optimization.p_norm_exponent
            if existing is None or existing == p:
                updated.optimization.p_norm_exponent = p
                edits.append({"path": "optimization.p_norm_exponent", "before": existing,
                              "after": p, "rule": "explicit_pnorm_assumption_to_field"})
                continue
        basis_match = _STRESS_BASIS.fullmatch(text) or _STRESS_BASIS_BENCHMARK.fullmatch(text)
        if basis_match is not None and updated.optimization is not None and updated.optimization.stress_requirement == "pnorm_limit":
            magnitude, unit = basis_match.groups()
            expected = float(magnitude) * _STRESS_SCALES[unit.lower()]
            matched = False
            for constraint in updated.optimization.constraints:
                if constraint.quantity != "stress_p_norm" or constraint.limit is None:
                    continue
                try:
                    actual = float(constraint.limit.value) * _STRESS_SCALES[constraint.limit.unit.lower()]
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
                if _close(actual, expected):
                    matched = True
                    break
            if matched:
                edits.append({"path": "assumptions", "before": statement, "after": None,
                              "rule": "redundant_calibrated_stress_limit"})
                continue
        band_match = _BAND.fullmatch(text)
        if band_match is not None and dimensions is not None and _upper_tip(updated) and geometry is not None:
            width, start, end, x, thickness = (float(item) * 0.001 for item in band_match.groups())
            lx, ly, cut, t = dimensions
            patch_value = geometry.parameters.get("load_patch")
            patch = _metres(patch_value) if patch_value is not None else None
            if (patch is not None and _close(patch, width) and _close(end - start, width)
                    and _close(end, ly - cut) and _close(x, lx) and _close(t, thickness)
                    and start >= 0):
                edits.append({"path": "assumptions", "before": statement, "after": None,
                              "rule": "redundant_explicit_upper_tip_location"})
                continue
        # These two phrases are redundant only if the source and typed clamp
        # agree exactly. Preserve all other free-text assumptions (fail closed).
        requested = _requested_top_interval(original_request)
        typed = _top_support_interval(updated)
        dimensions_now = _geometry_dimensions(updated)
        if (requested is not None and typed is not None and dimensions_now is not None
                and all(_close(a, b) for a, b in zip(requested, typed))):
            match = _REMAINDER_FREE.fullmatch(text)
            if match is not None:
                start, end = (float(v) * .001 for v in match.groups())
                if all(_close(a,b) for a,b in zip((start,end), typed)):
                    edits.append({'path':'assumptions','before':statement,'after':None,
                                  'rule':'redundant_free_remainder_bc'})
                    continue
            match = _CLAMP_ONLY.fullmatch(text)
            if match is not None:
                start, end, free_start, free_end = (float(v) * .001 for v in match.groups())
                full_arm = dimensions_now[0] - dimensions_now[2]
                if (all(_close(a,b) for a,b in zip((start,end),typed))
                        and _close(free_start,end) and _close(free_end,full_arm)):
                    edits.append({'path':'assumptions','before':statement,'after':None,
                                  'rule':'redundant_explicit_partial_clamp_bc'})
                    continue
        kept.append(statement)
    updated.assumptions = kept
    return updated, edits
