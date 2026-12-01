"""Readable summary of a problem specification, plus the value formatting other components share."""
import re

import streamlit as st

from project.services.formulations import UNPARSED_NAME

_MARKDOWN = re.compile(r"([\\`*_\[\]<>#$~|])")
_RELATIONS = {"<=": "≤", ">=": "≥", "=": "="}
_STRESS = {"volume_only": "volume constraint only", "pnorm_limit": "p-norm stress limit"}


def md(text) -> str:
    """Escape model-written text so st.markdown shows it literally."""
    return _MARKDOWN.sub(r"\\\1", str(text))


def words(text) -> str | None:
    """Plain words for an identifier; None when unset or unknown."""
    if text is None or str(text).strip() in ("", "unknown"):
        return None
    return str(text).replace("_", " ").strip()


def capital(text: str | None) -> str | None:
    return text[:1].upper() + text[1:] if text else text


def number(value) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(number(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {number(v)}" for k, v in value.items()) + "}"
    return str(value)


def _numbers(value) -> list[float] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return [abs(value)]
    if isinstance(value, (list, tuple)):
        found: list[float] = []
        for item in value:
            inner = _numbers(item)
            if inner is None:
                return None
            found += inner
        return found
    return None


def _scale(value, factor: float):
    return [_scale(v, factor) for v in value] if isinstance(value, (list, tuple)) else value * factor


def readable(value, unit: str | None) -> tuple[str, str]:
    """(value, unit) as display text: metres as mm, pascals as MPa or GPa."""
    numbers = _numbers(value)
    if numbers and unit == "m":
        value, unit = _scale(value, 1e3), "mm"
    elif numbers and unit == "Pa":
        biggest = max(numbers)
        if biggest >= 1e9:
            value, unit = _scale(value, 1e-9), "GPa"
        elif biggest >= 1e6:
            value, unit = _scale(value, 1e-6), "MPa"
    return number(value), unit or ""


def quantity(item: dict | None) -> str | None:
    if not item or item.get("value") is None:
        return None
    return " ".join(part for part in readable(item["value"], item.get("unit")) if part)


def _dump(spec) -> dict:
    return spec.model_dump(mode="json") if hasattr(spec, "model_dump") else dict(spec or {})


def _heading(title: str) -> None:
    st.markdown(f"**{title}**")


def _not_stated() -> None:
    st.caption("Not stated")


def _fields(pairs: list[tuple[str, str | None]]) -> None:
    st.markdown("  \n".join(f"{name}: {md(value) if value else '*not stated*'}" for name, value in pairs))


def _bullets(lines: list[str]) -> None:
    st.markdown("\n".join(f"- {line}" for line in lines))


def _or(value, missing: str) -> str:
    return md(value) if value else f"*{missing}*"


def _problem(spec: dict) -> None:
    _heading("Problem")
    name = spec.get("name")
    _fields([("Name", None if name in (None, "", UNPARSED_NAME) else name),
             ("Type", capital(words(spec.get("problem_kind"))))])


def _physics(physics: dict | None) -> None:
    _heading("Physics")
    if not physics:
        return _not_stated()
    _fields([("Field", capital(words(physics.get("family")))), ("Regime", words(physics.get("regime"))),
             ("Representation", words(physics.get("representation")))])


def _geometry(geometry: dict | None) -> None:
    _heading("Geometry")
    if not geometry:
        return _not_stated()
    if geometry.get("description"):
        st.markdown(md(geometry["description"]))
    else:
        st.caption("Description not stated")
    dimension = geometry.get("physical_dimension")
    extra = [("Dimension", f"{dimension}D" if dimension else None)]
    extra += [(name, value) for name, value in (("Template", geometry.get("template")),
                                                ("Hole role", words(geometry.get("hole_role"))),
                                                ("Source", geometry.get("authoritative_source"))) if value]
    _fields(extra)
    parameters = geometry.get("parameters") or {}
    if parameters:
        rows = []
        for name, item in parameters.items():
            value, unit = readable((item or {}).get("value"), (item or {}).get("unit"))
            rows.append({"Parameter": capital(words(name)) or name, "Value": value, "Unit": unit})
        st.table(rows, hide_index=True)
    else:
        st.caption("No dimensions stated")
    regions = geometry.get("regions") or []
    if regions:
        _bullets([f"Region {md(r['name'])}: {md(r.get('description') or 'no description')}"
                  + (f" ({md(r['role'])})" if r.get("role") else "") for r in regions])


def _materials(materials: list[dict]) -> None:
    _heading("Materials")
    if not materials:
        return _not_stated()
    lines = []
    for index, material in enumerate(materials, 1):
        properties = ", ".join(f"{md(name)} = {_or(quantity(item), 'not stated')}"
                               for name, item in (material.get("properties") or {}).items())
        name = material.get("name") or f"Material {index}"
        line = (f"{md(name)} in {_or(material.get('region'), 'region not stated')}: "
                f"{properties or '*properties not stated*'}")
        if material.get("data_source"):
            line += f" (source: {md(material['data_source'])})"
        lines.append(line)
    _bullets(lines)


def _supports(conditions: list[dict]) -> None:
    _heading("Supports")
    if not conditions:
        return _not_stated()
    lines = []
    for condition in conditions:
        line = (f"{md(condition['name'])}: {_or(words(condition.get('kind')), 'type not stated')} at "
                f"{_or(condition.get('location'), 'location not stated')}")
        if condition.get("components"):
            line += f", components {md(', '.join(map(str, condition['components'])))}"
        if quantity(condition.get("value")):
            line += f", value {md(quantity(condition['value']))}"
        if quantity(condition.get("interval")):
            line += f", edge interval {md(quantity(condition['interval']))}"
        if quantity(condition.get("point")):
            line += f", point {md(quantity(condition['point']))}"
        lines.append(line)
    _bullets(lines)


def _loads(loads: list[dict]) -> None:
    _heading("Loads")
    if not loads:
        return _not_stated()
    lines = []
    for load in loads:
        line = (f"{md(load['name'])}: {_or(words(load.get('kind')), 'type not stated')} of "
                f"{_or(quantity(load.get('magnitude')), 'magnitude not stated')} at "
                f"{_or(load.get('location'), 'location not stated')}")
        if load.get("direction"):
            line += f", direction {md(load['direction'])}"
        if load.get("load_case"):
            line += f", load case {md(load['load_case'])}"
        if quantity(load.get("interval")):
            line += f", edge interval {md(quantity(load['interval']))}"
        lines.append(line)
    _bullets(lines)


def _objective(optimization: dict | None) -> None:
    _heading("Objective")
    objectives = (optimization or {}).get("objectives") or []
    if not objectives:
        _not_stated()
    else:
        _bullets([f"{_or(capital(words(o.get('sense'))), 'sense not stated')} "
                  f"{_or(words(o.get('quantity')), 'quantity not stated')}"
                  + (f" ({md(words(o['aggregation']))})" if words(o.get("aggregation")) else "")
                  for o in objectives])
    if optimization and words(optimization.get("design_variable")):
        st.caption(f"Design variable: {md(words(optimization['design_variable']))}")


def _constraints(optimization: dict | None) -> None:
    _heading("Constraints")
    constraints = (optimization or {}).get("constraints") or []
    if not constraints:
        _not_stated()
    else:
        _bullets([f"{_or(capital(words(c.get('quantity'))), 'quantity not stated')} "
                  f"{_RELATIONS.get(c.get('relation'), '*relation not stated*')} "
                  f"{_or(quantity(c.get('limit')), 'limit not stated')}"
                  + (f" in {md(c['region'])}" if c.get("region") else "")
                  for c in constraints])
    requirement = (optimization or {}).get("stress_requirement")
    if words(requirement):
        st.caption(f"Stress requirement: {md(_STRESS.get(requirement, words(requirement)))}")


def _manufacturing(manufacturing: dict | None) -> None:
    if not manufacturing or not (manufacturing.get("process") or manufacturing.get("requirements")):
        return
    _heading("Manufacturing")
    if manufacturing.get("process"):
        st.markdown(f"Process: {md(manufacturing['process'])}")
    if manufacturing.get("requirements"):
        _bullets([md(r) for r in manufacturing["requirements"]])


def _assumptions(assumptions: list[str]) -> None:
    if assumptions:
        _heading("Assumptions")
        _bullets([md(a) for a in assumptions])


def render(spec) -> None:
    """Compact summary of a ProblemSpec (model or dict); missing core parts read "not stated"."""
    data = _dump(spec)
    _problem(data)
    _physics(data.get("physics"))
    _geometry(data.get("geometry"))
    _materials(data.get("materials") or [])
    _supports(data.get("boundary_conditions") or [])
    _loads(data.get("loads") or [])
    _objective(data.get("optimization"))
    _constraints(data.get("optimization"))
    _manufacturing(data.get("manufacturing"))
    _assumptions(data.get("assumptions") or [])


def summary_data(spec) -> dict[str, list[str]]:
    """Stable, display-only summary. No inference or solver defaults are inserted."""
    data = _dump(spec)
    geometry = data.get("geometry") or {}
    params = geometry.get("parameters") or {}
    physics = data.get("physics") or {}
    optimization = data.get("optimization") or {}
    dimensions = [f"{name.upper()}: {quantity(params.get(name))}" for name in ("lx", "ly", "thickness")
                  if quantity(params.get(name))]
    shape = geometry.get("description") or geometry.get("template") or "Geometry not specified"
    supports = []
    for bc in data.get("boundary_conditions") or []:
        position = bc.get("location") or "location not specified"
        extent = quantity(bc.get("interval")) or quantity(bc.get("point"))
        details = ", ".join(bc.get("components") or [])
        supports.append(f"{bc.get('kind') or 'Support'} · {position}" +
                        (f" [{extent}]" if extent else "") + (f" · {details}" if details else ""))
    loads = []
    for load in data.get("loads") or []:
        extent = quantity(load.get("interval"))
        loads.append(f"{quantity(load.get('magnitude')) or 'Magnitude missing'} · "
                     f"{load.get('location') or 'location missing'}" + (f" [{extent}]" if extent else ""))
    materials = []
    for material in data.get("materials") or []:
        properties = ", ".join(f"{name}={quantity(value) or 'not stated'}"
                               for name, value in (material.get("properties") or {}).items())
        materials.append(f"{material.get('name') or 'Material'}: {properties or 'properties not stated'}")
    constraints = [f"{words(item.get('quantity')) or 'Constraint'} "
                   f"{_RELATIONS.get(item.get('relation'), '?')} {quantity(item.get('limit')) or '?'}"
                   for item in optimization.get("constraints") or []]
    return {
        "geometry": [shape, *dimensions],
        "materials": materials or ["Not stated"],
        "physics": [" · ".join(filter(None, (words(physics.get("family")), words(physics.get("regime")),
                                                 words(physics.get("representation"))))) or "Not stated"],
        "supports": supports or ["Not stated"],
        "loads": loads or ["Not stated"],
        "optimization": [f"{words(optimization.get('design_variable')) or 'Unspecified design variable'}; "
                         f"{'; '.join(constraints) if constraints else 'no constraints stated'}"],
    }


def render_summary(spec) -> None:
    """Compact overview with complete typed BC/load information (never prose guesses)."""
    summary = summary_data(spec)
    with st.container(border=True):
        st.markdown(f"**{md(summary['geometry'][0])}**")
        st.caption(" · ".join(md(part) for part in summary['geometry'][1:]) or "Dimensions not stated")
        st.caption(md(summary["physics"][0]))
        st.caption(" · ".join(md(material) for material in summary["materials"]))
        left, right = st.columns(2, gap="medium")
        for column, key, title in ((left, "supports", "Supports"), (right, "loads", "Loads")):
            with column:
                st.markdown(f"**{title}**")
                for line in summary[key]:
                    st.markdown(md(line))
        st.markdown("**Optimization**")
        st.caption(md(summary["optimization"][0]))


# Approval preview (shares the exact formatting of the specification view).
"""The exact plan an approval records: solver blocks, inputs, budget and hash."""





_SUFFIXES = (("_m", "m"), ("_pa", "Pa"), ("_n", "N"))


def _parameter(name: str, value) -> str:
    for suffix, unit in _SUFFIXES:
        if name.endswith(suffix):
            text, shown = readable(value, unit)
            return f"{name[:-len(suffix)]} = {text} {shown}"
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        return f"{name} = {', '.join(value)}"
    return f"{name} = {number(value)}"


def block_table(block_config: list[dict]) -> None:
    """The solver blocks; interim: mapped from the 2D L-bracket solver inputs (api._block_config)."""
    st.table([{"Kind": capital(words(block.get("kind"))) or "",
               "Block": block.get("name", ""),
               "Parameters": "; ".join(_parameter(k, v) for k, v in (block.get("params") or {}).items())}
              for block in block_config], hide_index=True)
    st.caption("Blocks are derived from the approved numerical configuration, not generated by the AI.")


def budget_text(budget: dict) -> str:
    iterations, ranks = budget.get("max_iterations"), budget.get("mpi_ranks")
    return (f"at most {iterations} optimization iteration{'s' if iterations != 1 else ''} "
            f"on {ranks} MPI process{'es' if ranks != 1 else ''}")


def render_plan(entry) -> None:
    st.markdown("**Solver blocks**")
    block_table(entry.block_config)
    st.markdown(f"**Budget:** {budget_text(entry.budget)}")
    with st.expander("Exact solver inputs"):
        st.json(entry.solver_inputs, expanded=True)
    with st.expander("Specification"):
        render(entry.spec)
    st.caption(f"Plan hash (SHA-256): `{entry.plan_hash}`")
