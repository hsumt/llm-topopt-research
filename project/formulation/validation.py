"""Deterministic contract between the engineering specification and the 2D plane-stress solver.

The template is intentionally narrow. An unrepresented requirement blocks a run;
neither a quiet critic nor an inferred benchmark default grants solver readiness.
"""

from dataclasses import dataclass, field, fields
import math
import sys

from project.evidence import trace
from project.formulation.models import CODE_KEY_PREFIX, Issue, ProblemSpec, Question, Review, Value
from project.solver.structural2d.config import Structural2DConfig, reference_config


TEMPLATE = "lbracket2d_five_holes"
GEOMETRY_ORDER = ("lx", "ly", "thickness", "cut_length", "load_patch", "hole_radius", "hole_centers")
GEOMETRY_FIELDS = set(GEOMETRY_ORDER)
HOLES = 5
MAX_QUESTIONS = 4   # questions shown per round; code-check questions come first
# The names assess_spec accepts; prompts.py tells the model these exact names. The few
# aliases the check also accepts are written where it tests them.
HOLE_ROLE = "initial_void"
FAMILY, REGIME, REPRESENTATION = "solid_mechanics", "linear_static", "2d_plane_stress"
DOMAIN = "domain"   # the whole design domain, which the one material fills
SUPPORT_REGION, SUPPORT_KIND, SUPPORT_COMPONENTS = "top_arm", "clamped", ("x", "y")
LOAD_REGION, LOAD_KIND = "tip_band", "total_force"
FORCE_DIRECTIONS = {"+x": (1, 0), "x": (1, 0), "-x": (-1, 0), "+y": (0, 1), "y": (0, 1), "-y": (0, -1)}
OBJECTIVE, DESIGN_VARIABLE = "compliance", "material_distribution"
VOLUME_QUANTITY, STRESS_QUANTITY, REFERENCE_REGION = "volume_fraction", "stress_p_norm", "l_domain"
VOLUME_ONLY, PNORM_LIMIT = "volume_only", "pnorm_limit"   # optimization.stress_requirement
# Named regions and the role each must carry.
REGIONS = {SUPPORT_REGION: "support", LOAD_REGION: "load", "initial_holes": "initial_void",
           "corner_cut": "passive_void", DOMAIN: "design"}
# The stress norm's exponent. The spec carries no p, so the solver's default applies.
P_NORM = next(f.default for f in fields(Structural2DConfig) if f.name == "p_norm")
# Factors to SI for the units the check accepts (keys lower-case); drawing.py converts with them too.
LENGTH_TO_M = {"m": 1., "mm": .001, "cm": .01, "in": .0254, "inch": .0254, "inches": .0254}
STRESS_TO_PA = {"pa": 1., "kpa": 1e3, "mpa": 1e6, "gpa": 1e9, "psi": 6894.757293168}
FORCE_TO_N = {"n": 1., "kn": 1e3, "lbf": 4.4482216152605}
LENGTH_UNITS, STRESS_UNITS, FORCE_UNITS = (("m", "mm", "cm", "in"), ("Pa", "kPa", "MPa", "GPa", "psi"),
                                         ("N", "kN", "lbf"))

# These illustrate an answer's wording; they never enter config_values or the
# specification. The interface displays them separately from the answer input.
_SUPPORT_EXAMPLE = (
    "The entire top edge of the vertical arm is bonded to a rigid frame. "
    "Set displacement to zero in x and y over that whole edge."
)
_GEOMETRY_EXAMPLES = {
    "lx": "outer x length = <length> mm",
    "ly": "outer y length = <length> mm",
    "thickness": "thickness = <thickness> mm",
    "cut_length": "upper-right square cut = <size> by <size> mm, through thickness",
    "load_patch": "tip band = <height> mm high at the upper end of the horizontal-arm tip edge, through the full thickness",
    "hole_radius": "initial through-hole radius = <radius> mm",
    "hole_centers": "five initial hole centers = (<x1>,<y1>), …, (<x5>,<y5>) mm in the x-y plane, measured from the lower-left corner",
}


def _tip_patch_example(spec: ProblemSpec) -> str:
    """Use the stated thickness and band height when available; otherwise placeholders."""
    thickness = "full thickness"
    height = "<height> mm"
    if spec.geometry and "thickness" in spec.geometry.parameters:
        value = spec.geometry.parameters["thickness"]
        try:
            thickness = f"full {_scalar(value, LENGTH_TO_M) * 1000:g} mm thickness"
        except ValueError:
            pass
    if spec.geometry and "load_patch" in spec.geometry.parameters:
        try:
            height = f"{_scalar(spec.geometry.parameters['load_patch'], LENGTH_TO_M) * 1000:g} mm"
        except ValueError:
            pass
    return (
        f"Distribute the stated total force uniformly over a {height} high band at the "
        f"upper end of the horizontal-arm tip edge, through the {thickness}."
    )


def _volume_example(limit: Value | None) -> str:
    percentage = "<fraction>%"
    if limit is not None:
        try:
            percentage = f"{100 * _fraction(limit):g}%"
        except ValueError:
            pass
    return (
        f"The material limit is {percentage} of the full L-shaped domain, excluding "
        "the permanent square cut but before subtracting the five initial holes."
    )


@dataclass
class SpecAssessment:
    config: Structural2DConfig | None
    issues: list[Issue]
    questions: list[Question]
    # For the trace only: what each rule created and what became of it. Never read by checks.
    trace_items: list[dict] = field(default_factory=list, compare=False, repr=False)
    trace_index: dict[int, int] = field(default_factory=dict, compare=False, repr=False)

    @property
    def ready(self) -> bool:
        return self.config is not None and not any(i.blocking for i in self.issues)


def _token(value: str | None) -> str:
    return (value or "").strip().lower().replace("-", "_").replace(" ", "_")


def _number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("must be a finite number")
    return float(value)


def _factor(value: Value, factors: dict[str, float]) -> float:
    unit = (value.unit or "").strip().lower()
    if unit not in factors:
        raise ValueError("requires explicit supported units: " + ", ".join(factors))
    return factors[unit]


def _scalar(value: Value, factors: dict[str, float]) -> float:
    return _number(value.value) * _factor(value, factors)


def _fraction(value: Value) -> float:
    unit = (value.unit or "").strip().lower()
    if unit not in {"", "1", "dimensionless", "%", "percent"}:
        raise ValueError("requires a dimensionless fraction or percent")
    return _number(value.value) / (100 if unit in {"%", "percent"} else 1)


def assess_spec(spec: ProblemSpec) -> SpecAssessment:
    """Return a config only if every required decision is represented and valid."""
    if spec.geometry is not None and spec.geometry.template == RECT_TEMPLATE:
        return assess_rectangle(spec)
    issues: list[Issue] = []
    questions: list[Question] = []
    config_values: dict = {}
    events: list[dict] = []      # trace record of each add(); see SpecAssessment.trace_items
    index: dict[int, int] = {}

    def add(key, field, description, *, kind="decision", question=None, example=None):
        rule = f"assess.{key}@formulation/validation.py:{sys._getframe(1).f_lineno}"
        key = CODE_KEY_PREFIX + key
        issues.append(Issue(key=key, field=field, description=description, kind=kind))
        index[id(issues[-1])] = len(events)
        events.append(trace.item("issue", issues[-1], origin="code", fate="created", rule=rule))
        if question:
            questions.append(Question(key=key, issue_keys=[key], prompt=question,
                                      why=description, example_answer=example))
            index[id(questions[-1])] = len(events)
            events.append(trace.item("question", questions[-1], origin="code", fate="created", rule=rule))

    if spec.problem_kind != "optimization":
        add("problem", "problem_kind", "This solver performs topology optimization only.",
            kind="decision" if spec.problem_kind == "unknown" else "unsupported",
            question="What should be optimized, and what should the objective and constraints be?" if spec.problem_kind == "unknown" else None,
            example="Minimize compliance, with material volume limited to <fraction>% of the full L-shaped domain excluding the corner cut. State any additional stress requirement separately.")

    geometry = spec.geometry
    if geometry is None or geometry.template is None:
        add("template", "geometry.template", "The bracket shape and the role of its holes need clarification.",
            question="Does the bracket have equal arms, an upper-right square cut through its thickness, and five initial through-holes? Are those holes free to change during optimization or must any be preserved?",
            example="Use an equal-arm L with an upper-right square cut and five through-holes. The holes are optimization seeds and may move, merge or close.")
    elif geometry.template != TEMPLATE:
        add("template", "geometry.template", "The connected solver supports an equal-arm L with an upper-right square cut and five initial through-holes. The requested shape needs a different geometry implementation.", kind="unsupported")
    if geometry is not None:
        if geometry.physical_dimension is None:
            add("dimension", "geometry.physical_dimension", "The physical geometry dimension is missing.",
                question="Is this a flat plate of uniform thickness, analysed in plane stress?")
        elif geometry.physical_dimension != 2:
            add("dimension", "geometry.physical_dimension", "This backend represents a 2D plane-stress plate.", kind="unsupported")
        if geometry.hole_role is None:
            add("hole_role", "geometry.hole_role", "Initial holes and preserved mounting holes are different requirements.",
                question="May the five initial holes move, merge, or close during optimization, or must they remain as mounting holes?" if geometry.template is not None else None)
        elif geometry.hole_role != HOLE_ROLE:
            add("hole_role", "geometry.hole_role", "This backend supports movable initial holes; preserved holes require a different geometry implementation.", kind="unsupported")
        extras = set(geometry.parameters) - GEOMETRY_FIELDS
        if extras:
            add("geometry_extra", "geometry.parameters", "Unrepresented geometry parameters: " + ", ".join(sorted(extras)), kind="unsupported")
        if any(REGIONS.get(r.name) != r.role for r in geometry.regions):
            add("regions", "geometry.regions", "Additional protected, mounting, or other geometry regions are not represented by this template.", kind="unsupported")
        missing = sorted(GEOMETRY_FIELDS - geometry.parameters.keys())
        if missing:
            labels = {"lx": "outer x length", "ly": "outer y length", "thickness": "thickness",
                      "cut_length": "square cut size", "load_patch": "tip load-band height",
                      "hole_radius": "initial hole radius", "hole_centers": "five initial hole x/y centers"}
            missing_text = ", ".join(labels[name] for name in missing)
            source_note = (" The governing source is identified; CAD/drawing import is not implemented. Supply extracted, validated dimensional data from that source." if geometry.authoritative_source else "")
            dimensions_question = "What are the governing " + missing_text + ", with units? If a drawing governs them, identify that data source."
            if missing == ["load_patch"]:
                dimensions_question = "What area receives the tip force? Specify the loaded edge, the band's height with units, and whether it spans the full thickness."
            add("dimensions", "geometry.parameters", "Missing physical geometry inputs: " + missing_text + "." + source_note,
                kind="data" if geometry.authoritative_source else "decision",
                question=None if geometry.authoritative_source else dimensions_question,
                example=_tip_patch_example(spec) if missing == ["load_patch"] else "; ".join(_GEOMETRY_EXAMPLES[name] for name in missing) + ".")
        for name in GEOMETRY_FIELDS & geometry.parameters.keys():
            value = geometry.parameters[name]
            try:
                if name == "hole_centers":
                    factor = _factor(value, LENGTH_TO_M)
                    if not isinstance(value.value, (list, tuple)) or len(value.value) != HOLES:
                        raise ValueError("requires five x/y coordinate pairs")
                    centers = []
                    for center in value.value:
                        if not isinstance(center, (list, tuple)) or len(center) != 2:
                            raise ValueError("requires five x/y coordinate pairs")
                        centers.append(tuple(_number(v) * factor for v in center))
                    config_values["hole_centers_m"] = tuple(centers)
                else:
                    config_values[name + "_m"] = _scalar(value, LENGTH_TO_M)
            except ValueError as error:
                add("geometry_" + name, "geometry.parameters." + name, name + " " + str(error), kind="data")

    physics = spec.physics
    if physics is None or physics.family == "unknown":
        add("physics", "physics", "The governing physics and loading regime are unresolved.",
            question="Is the intended analysis static small-strain linear elasticity, or do inertia, large deformation, or other physics matter?")
    elif physics.family != FAMILY:
        add("physics", "physics.family", "Only solid mechanics is implemented.", kind="unsupported")
    if physics is not None:
        if physics.regime is None:
            add("regime", "physics.regime", "A static linear-elastic regime has not been established.",
                question="Can the loading be treated as static and the material response as small-strain linear elasticity?")
        elif _token(physics.regime) not in {REGIME, "static_linear_elasticity", "static_linear_elastic"}:
            add("regime", "physics.regime", "Only static small-strain linear elasticity is implemented.", kind="unsupported")
        # Plane stress is assumed unless the engineer requests another representation.
        if physics.representation is not None and _token(physics.representation) not in {REPRESENTATION, "plane_stress", "two_dimensional_plane_stress"}:
            add("representation", "physics.representation", "The requested analysis representation is not supported by the 2D plane-stress solver.", kind="unsupported")

    if not spec.materials:
        add("material", "materials", "The material has not been identified.",
            question="Which material grade and authoritative material data should govern the bracket?")
    elif len(spec.materials) != 1:
        add("materials", "materials", "Exactly one uniform isotropic material is supported.", kind="unsupported")
    else:
        material = spec.materials[0]
        if not material.name and not material.properties:
            add("material", "materials.0.name", "The material identity and its governing data source are unresolved.",
                question="Which material grade and authoritative material data should govern the bracket?")
        if material.region not in {None, DOMAIN, "entire_domain"}:
            add("material_region", "materials.0.region", "A material assigned to a subregion is not supported.", kind="unsupported")
        aliases = {"E": "E", "youngs_modulus": "E", "nu": "nu", "poisson_ratio": "nu"}
        properties = {}
        for key, val in material.properties.items():
            canonical = aliases.get(key)
            if canonical is None or canonical in properties:
                add("material_properties", "materials.0.properties", "Unknown or duplicate material property: " + key, kind="unsupported")
            else:
                properties[canonical] = val
        for name, target in (("E", "youngs_modulus_pa"), ("nu", "poisson_ratio")):
            if name not in properties:
                add("material_" + name, "materials.0.properties." + name,
                    "Authoritative material data required: " + ("Young's modulus with units." if name == "E" else "Poisson's ratio."), kind="data")
            else:
                try:
                    config_values[target] = _scalar(properties[name], STRESS_TO_PA) if name == "E" else _fraction(properties[name])
                except ValueError as error:
                    add("material_" + name, "materials.0.properties." + name, name + " " + str(error), kind="data")

    if not spec.boundary_conditions:
        add("support", "boundary_conditions", "The mounting behavior has not been specified.",
            question="How does the top of the vertical arm attach to the frame? Identify the restrained area and which translations it prevents (x and/or y); describe any motion it permits.",
            example=_SUPPORT_EXAMPLE)
    else:
        support_segments = []
        all_supported = True
        arm_length = config_values.get("lx_m", 0.0) - config_values.get("cut_length_m", 0.0)
        for i, bc in enumerate(spec.boundary_conditions):
            field = f"boundary_conditions.{i}"
            if not bc.kind or not bc.location or not bc.components:
                all_supported = False
                add(f"support_{i}", field, "The support location or restrained translations are missing.",
                    question="Specify the support's edge, its restrained x/y translations, and its actual extent.",
                    example=_SUPPORT_EXAMPLE)
                continue
            if (bc.location != SUPPORT_REGION or _token(bc.kind) not in {SUPPORT_KIND, "fixed", "zero_displacement"}
                    or not set(bc.components).issubset(set(SUPPORT_COMPONENTS))
                    or len(set(bc.components)) != len(bc.components)):
                all_supported = False
                add(f"support_{i}", field,
                    "Only zero-displacement restraints in x and/or y on the top arm are supported; other edges, prescribed displacements, springs and contact remain unsupported.",
                    kind="unsupported")
                continue
            if bc.value is not None:
                try:
                    if _scalar(bc.value, LENGTH_TO_M) != 0:
                        raise ValueError("nonzero displacement")
                except ValueError:
                    all_supported = False
                    add(f"support_value_{i}", field + ".value", "Only zero prescribed displacement with length units is supported.", kind="unsupported")
                    continue
            if bc.interval is None:
                if len(spec.boundary_conditions) > 1:
                    all_supported = False
                    add(f"support_extent_{i}", field + ".interval",
                        "Each of multiple support regions needs its own explicit [x_start, x_end] interval with units.", kind="data")
                    continue
                if arm_length <= 0:
                    # Other geometry issues already block configuration creation.
                    continue
                start, end = 0.0, arm_length
            else:
                try:
                    endpoints = bc.interval.value
                    if not isinstance(endpoints, (list, tuple)) or len(endpoints) != 2:
                        raise ValueError("must be a two-element [x_start, x_end] array")
                    scale = _factor(bc.interval, LENGTH_TO_M)
                    start, end = (_number(value) * scale for value in endpoints)
                except (ValueError, TypeError) as error:
                    all_supported = False
                    add(f"support_extent_{i}", field + ".interval", "Support interval " + str(error), kind="data")
                    continue
            support_segments.append((start, end, tuple(bc.components)))
        if all_supported and support_segments:
            # Preserve exact historical config semantics for the old full clamp.
            if not (len(support_segments) == 1 and
                    support_segments[0][:2] == (0.0, arm_length) and
                    set(support_segments[0][2]) == set(SUPPORT_COMPONENTS)):
                config_values["support_segments_m"] = tuple(support_segments)

    if not spec.loads:
        add("load", "loads", "The load is missing.",
            question="What total force (magnitude and direction or x/y components, with units) acts on the horizontal-arm tip band?",
            example="The total force is [<Fx>, <Fy>] N in the stated x/y coordinates.")
    elif len(spec.loads) != 1:
        add("loads", "loads", "This backend supports exactly one load vector and one load case; multiple loads cannot be silently combined.", kind="unsupported")
    else:
        load = spec.loads[0]
        if load.location is None or load.kind is None:
            add("load_model", "loads", "The force distribution and location are unresolved.",
                question="Where and how is the stated force transferred to the bracket? Specify the loaded edge and whether the total force is uniformly distributed over it.",
                example=_tip_patch_example(spec))
        elif load.location != LOAD_REGION or _token(load.kind) != LOAD_KIND:
            add("load_model", "loads", "The connected solver supports a total force distributed uniformly over a band at the upper end of the horizontal-arm tip edge, through the full thickness. The requested load type or location needs a different implementation.", kind="unsupported")
        if load.magnitude is None:
            add("force", "loads.0.magnitude", "The applied force has no magnitude.",
                question="Provide the total force and its x/y direction with units.",
                example="The total force is [<Fx>, <Fy>] N in the stated x/y coordinates.")
        else:
            try:
                factor = _factor(load.magnitude, FORCE_TO_N)
                raw = load.magnitude.value
                if isinstance(raw, (list, tuple)):
                    if len(raw) != 2 or load.direction not in {None, "vector"}:
                        raise ValueError("requires two in-plane components and no conflicting direction")
                    force = tuple(_number(v) * factor for v in raw)
                else:
                    magnitude = _number(raw) * factor
                    direction = FORCE_DIRECTIONS.get(load.direction)
                    if direction is None:
                        raise ValueError("requires an explicit coordinate direction or force vector")
                    if magnitude <= 0:
                        raise ValueError("scalar force magnitude must be positive; use direction for sign")
                    force = tuple(magnitude * v for v in direction)
                config_values["force_n"] = force
            except ValueError as error:
                add("force", "loads.0", "Force " + str(error),
                    question="Provide the applied force as [Fx, Fy] and its force units.",
                    example="The total force is [<Fx>, <Fy>] N in the stated x/y coordinates.")

    # Patch extent and force distribution are one physical decision. A concise
    # answer should resolve both without asking for the same interface twice.
    if geometry and not geometry.authoritative_source and GEOMETRY_FIELDS - geometry.parameters.keys() == {"load_patch"}:
        patch_question = next((q for q in questions if q.key == CODE_KEY_PREFIX + "dimensions"), None)
        model_question = next((q for q in questions if q.key == CODE_KEY_PREFIX + "load_model"), None)
        if patch_question and model_question:
            patch_question.issue_keys.extend(model_question.issue_keys)
            patch_question.prompt = "Where and how is the tip force transferred? Specify the loaded edge, the band's height with units, whether it spans the full thickness, and whether the stated total force is uniformly distributed."
            patch_question.why = "The load's area and distribution are unresolved; both affect the local stress field."
            questions.remove(model_question)
            events[index[id(model_question)]].update(fate="merged", fate_rule="assess.merge_patch_load",
                                                    detail={"into": patch_question.key})
            events[index[id(patch_question)]]["detail"] = {"absorbed": model_question.key,
                                                          "rewritten_by": "assess.merge_patch_load"}

    optimization = spec.optimization
    if optimization is not None and optimization.p_norm_exponent is not None:
        if optimization.stress_requirement != PNORM_LIMIT or optimization.p_norm_exponent != int(P_NORM):
            add("p_norm_exponent", "optimization.p_norm_exponent",
                f"This backend implements only the calibrated p={P_NORM:g} stress norm; the explicitly requested exponent differs or no p-norm constraint was selected.",
                kind="unsupported")
    if optimization is None:
        add("optimization", "optimization", "Objective and constraints are missing.",
            question="Should compliance be minimized with what volume fraction of the L domain, and is a stress constraint required?")
    else:
        if optimization.design_variable not in {None, DESIGN_VARIABLE, "level_set"}:
            add("design_variable", "optimization.design_variable", "Only material distribution with a level-set boundary is supported.", kind="unsupported")
        objectives = optimization.objectives
        if not objectives:
            add("objective", "optimization.objectives", "The optimization objective is missing.", question="Is minimum compliance the design objective?")
        elif len(objectives) == 1 and (objectives[0].sense is None or objectives[0].quantity is None):
            add("objective", "optimization.objectives", "The objective quantity or optimization sense is unresolved.", question="What quantity should be minimized or maximized?")
        elif len(objectives) != 1 or objectives[0].sense != "minimize" or _token(objectives[0].quantity) != OBJECTIVE or objectives[0].aggregation not in {None, "single_load_case"}:
            add("objective", "optimization.objectives", "Only minimum compliance for one load case is supported.", kind="unsupported")
        volume_seen = stress_seen = False
        for constraint in optimization.constraints:
            quantity = _token(constraint.quantity)
            if quantity == VOLUME_QUANTITY and not volume_seen:
                volume_seen = True
                if constraint.region != REFERENCE_REGION:
                    add("volume_reference", "optimization.constraints", "The volume fraction must refer explicitly to the L domain, excluding the permanent cut.",
                        kind="decision" if constraint.region is None else "unsupported",
                        question="What volume does the stated material percentage refer to: the full L-shaped domain excluding the corner cut, the initial perforated shape, or another reference?" if constraint.region is None else None,
                        example=_volume_example(constraint.limit))
                if constraint.relation != "<=":
                    add("volume_relation", "optimization.constraints", "Only an upper bound on volume fraction is supported.", kind="unsupported")
                if constraint.limit is None:
                    add("volume_limit", "optimization.constraints", "The material fraction is missing.", question="What maximum fraction of the full L domain may contain material?",
                        example="At most <fraction>% of the full L-shaped domain may contain material.")
                else:
                    try:
                        config_values["volume_fraction"] = _fraction(constraint.limit)
                    except ValueError as error:
                        add("volume_limit", "optimization.constraints", "Volume fraction " + str(error), kind="data")
            elif quantity == STRESS_QUANTITY and not stress_seen:
                stress_seen = True
                if constraint.region != REFERENCE_REGION or constraint.relation != "<=":
                    add("stress_contract", "optimization.constraints", f"Only the volume-averaged p={P_NORM:g} stress norm over the L domain with an upper bound is supported.", kind="unsupported")
                if constraint.limit is None:
                    add("stress_data", "optimization.constraints", "A calibrated stress p-norm limit with units is required; a material yield value is not interchangeable.", kind="data")
                else:
                    try:
                        config_values["stress_limit_pa"] = _scalar(constraint.limit, STRESS_TO_PA)
                    except ValueError as error:
                        add("stress_data", "optimization.constraints", "Stress p-norm limit " + str(error), kind="data")
            else:
                add("constraint", "optimization.constraints", "Unsupported or duplicate constraint: " + str(constraint.quantity) + ". Peak/yield stress, displacement, buckling and manufacturing limits are not implemented.", kind="unsupported")
        if not volume_seen:
            add("volume", "optimization.constraints", "A volume fraction upper bound and its reference domain are required.",
                question="What maximum material fraction is permitted, and is it measured relative to the full L domain excluding the square cut?",
                example="Retain at most <fraction>% of the full L-shaped domain, excluding the permanent square cut but before subtracting the five initial holes.")
        if optimization.stress_requirement is None:
            add("stress_choice", "optimization.stress_requirement", "The engineer has not specified whether the problem is volume-only or includes a calibrated stress p-norm constraint.",
                question=f"Is this minimum compliance with only a volume limit, or do you also require a stress constraint? State any physical stress requirement as intended; this solver currently supports only a calibrated p={P_NORM:g} norm, not a peak/yield bound.")
        elif optimization.stress_requirement == VOLUME_ONLY:
            if stress_seen:
                add("stress_conflict", "optimization", f"The {VOLUME_ONLY} choice conflicts with an explicit stress constraint.", kind="unsupported")
            else:
                config_values["stress_limit_pa"] = None
        elif not stress_seen:
            add("stress_missing", "optimization.constraints", f"The selected p-norm constraint needs a calibrated {STRESS_QUANTITY} upper bound with units.", kind="data")

    if spec.manufacturing is not None and (spec.manufacturing.process or spec.manufacturing.requirements):
        add("manufacturing", "manufacturing", "Manufacturing requirements are not enforced by this backend; they cannot be dropped from a requested solve.", kind="unsupported")
    if spec.assumptions:
        add("assumptions", "assumptions", "Additional assumptions must be expressed in the supported physics, geometry, material, load or constraint fields before this backend can enforce them.", kind="unsupported")
    config = None
    if not issues:
        try:
            config = Structural2DConfig.from_dict(config_values)
        except (TypeError, ValueError) as error:
            add("config", "geometry", "Solver configuration is invalid: " + str(error), kind="data")
    for question in questions[MAX_QUESTIONS:]:
        events[index[id(question)]].update(fate="capped", fate_rule="assess.cap_questions_4")
    return SpecAssessment(config=config, issues=issues, questions=questions[:MAX_QUESTIONS], trace_items=events, trace_index=index)


def combine_review(spec: ProblemSpec, review: Review, *, interim: bool = False) -> Review:
    """Deterministic issues survive any LLM verdict; questions remain bounded.

    interim marks the code-only merge made before the critic answers; it affects the trace only.
    """
    assessment = assess_spec(spec)
    fates: dict[tuple[str, int], tuple[str, str | None]] = {}   # trace only
    model_issues = []
    known_material = len(spec.materials) == 1 and bool(spec.materials[0].name)
    for n, issue in enumerate(review.issues):
        if issue.key.startswith(CODE_KEY_PREFIX):
            fates["issue", n] = ("dropped", "merge.drop_solver_prefix")
            continue
        text = " ".join((issue.key, issue.field or "", issue.description)).lower()
        # A model may disregard the prompt and ask for a guessed modulus. Keep
        # this as missing source data even when the model labels it a decision.
        if known_material and (".properties" in text or "young's modulus" in text or "youngs_modulus" in text or "poisson" in text):
            issue = issue.model_copy(update={"kind": "data"})
            fates["issue", n] = ("relabeled", "merge.relabel_material_data")
        else:
            fates["issue", n] = ("kept", None)
        model_issues.append(issue)
    issues = assessment.issues + model_issues
    questions = list(assessment.questions)
    decision_keys = {i.key for i in issues if i.blocking and i.kind == "decision"}
    seen = {q.key for q in questions}
    for n, question in enumerate(review.questions):
        if len(questions) >= MAX_QUESTIONS:
            fates["question", n] = ("capped", "merge.cap_4")
        elif question.key in seen:
            fates["question", n] = ("dropped", "merge.dedupe_question_key")
        elif not set(question.issue_keys) & decision_keys:
            fates["question", n] = ("dropped", "merge.q_requires_decision_link")
        else:
            questions.append(question)
            seen.add(question.key)
            fates["question", n] = ("kept", None)
    result = Review(issues=issues, questions=questions)
    trace.merged(assessment, review, result, fates, interim=interim)
    return result


def reference_spec() -> ProblemSpec:
    """Explicit benchmark selection; never merged into an incomplete user spec."""
    c = reference_config()
    parameters = {name: {"value": getattr(c, name + "_m"), "unit": "m"}
                  for name in GEOMETRY_ORDER if name != "hole_centers"}
    parameters["hole_centers"] = {"value": c.hole_centers_m, "unit": "m"}
    return ProblemSpec.model_validate({
        "name": "2D L-bracket with five initial holes", "problem_kind": "optimization",
        "geometry": {"template": TEMPLATE, "physical_dimension": 2, "hole_role": HOLE_ROLE,
                     "description": "Equal-arm L with an upper-right square cut and five movable initial through-holes.",
                     "parameters": parameters},
        "physics": {"family": FAMILY, "representation": REPRESENTATION, "regime": REGIME},
        "materials": [{"name": "Reference titanium model", "region": DOMAIN, "data_source": "Explicit simplified_2D_holes benchmark constants (mfrto)",
                       "properties": {"E": {"value": c.youngs_modulus_pa, "unit": "Pa"},
                                      "nu": {"value": c.poisson_ratio}}}],
        "boundary_conditions": [{"name": "Top clamp", "location": SUPPORT_REGION, "kind": SUPPORT_KIND, "components": list(SUPPORT_COMPONENTS)}],
        "loads": [{"name": "Tip-band force", "location": LOAD_REGION, "kind": LOAD_KIND,
                   "magnitude": {"value": c.force_n, "unit": "N"}, "load_case": "reference"}],
        "optimization": {"design_variable": DESIGN_VARIABLE, "stress_requirement": PNORM_LIMIT,
                         "objectives": [{"sense": "minimize", "quantity": OBJECTIVE}],
                         "constraints": [{"quantity": VOLUME_QUANTITY, "relation": "<=", "region": REFERENCE_REGION, "limit": {"value": c.volume_fraction}},
                                         {"quantity": STRESS_QUANTITY, "relation": "<=", "region": REFERENCE_REGION, "limit": {"value": c.stress_limit_pa, "unit": "Pa"}}]},
    })

# Rectangle formulation translation. The existing L-bracket contract is preserved;
# this additional template uses the *same* finite-element and level-set solver.
RECT_TEMPLATE = "rectangle2d_levelset"


def _is_zero_displacement(value: Value | None, components: list[str]) -> bool:
    """Accept scalar zero or a component-aligned zero vector, with length units.

    Do not accept mixed/nonzero displacement, unsupported units, or malformed vectors.
    """
    if value is None:
        return True  # `clamped` means homogeneous Dirichlet conditions.
    scale = _factor(value, LENGTH_TO_M)
    raw = value.value
    if isinstance(raw, (tuple, list)):
        return len(raw) == len(components) and all(
            _number(item) * scale == 0.0 for item in raw
        )
    return _number(raw) * scale == 0.0


def assess_rectangle(spec: ProblemSpec) -> SpecAssessment:
    from project.solver.structural2d.config import Structural2DConfig
    issues: list[Issue] = []
    questions: list[Question] = []
    cfg = {"domain_kind": "rectangle", "cut_length_m": 0.0, "nelx": 60}

    def reject(field, why, kind="unsupported", question=None):
        key = CODE_KEY_PREFIX + "rectangle_" + field.replace(".", "_")
        issues.append(Issue(key=key, field=field, description=why, kind=kind))
        if question is not None:
            questions.append(Question(
                key=key + "_question", issue_keys=[key], prompt=question,
                why=why, answer_type="text",
            ))

    if spec.problem_kind != "optimization": reject("problem_kind", "Only optimization is supported")
    g = spec.geometry
    if g is None or g.template != RECT_TEMPLATE or g.physical_dimension != 2:
        reject("geometry.template", "Expected a 2D rectangular design-domain template")
        return SpecAssessment(config=None,issues=issues,questions=[])
    if g.hole_role != HOLE_ROLE:
        reject("geometry.hole_role", "Only evolving initial holes are supported")
    # The AI must preserve explicitly specified mesh counts. The existing
    # ParaLeSTO backend requires a uniform square Cartesian grid.
    if g.mesh_shape is not None:
        nx, ny = g.mesh_shape
        if nx < 6 or ny < 1:
            reject("geometry.mesh_shape", "Explicit mesh counts must be positive and nx >= 6", "data")
        elif "lx" in g.parameters and "ly" in g.parameters:
            try:
                lx = _scalar(g.parameters["lx"], LENGTH_TO_M)
                ly = _scalar(g.parameters["ly"], LENGTH_TO_M)
                if lx <= 0 or ly <= 0 or not math.isclose(lx / nx, ly / ny, rel_tol=1e-9):
                    reject("geometry.mesh_shape", "Requested mesh is incompatible with the backend's square elements", "unsupported")
                else:
                    cfg["nelx"] = nx
            except ValueError:
                pass  # Geometry-specific issue is reported by the existing checks.
    valid_fields={"lx", "ly", "thickness", "hole_radius", "hole_centers"}
    if set(g.parameters) - valid_fields or any(r.role not in {"design","initial_void","load","support"} for r in g.regions):
        reject("geometry", "An additional geometric or protected region is not implemented")
    for name,target in (("lx","lx_m"),("ly","ly_m"),("thickness","thickness_m"),("hole_radius","hole_radius_m")):
        if name not in g.parameters:
            reject("geometry.parameters."+name,"Required geometric size is missing", "data")
        else:
            try: cfg[target]=_scalar(g.parameters[name],LENGTH_TO_M)
            except ValueError: reject("geometry.parameters."+name,"Invalid geometry value or length unit", "data")
    try:
        v=g.parameters["hole_centers"]
        scale=_factor(v,LENGTH_TO_M)
        cfg["hole_centers_m"]=tuple(tuple(_number(x)*scale for x in pair) for pair in v.value)
    except (KeyError,TypeError,ValueError):
        reject("geometry.parameters.hole_centers","Initial hole centers must be coordinate pairs with length units", "data")
    ph=spec.physics
    if ph is None or ph.family!=FAMILY or _token(ph.regime)!=REGIME or _token(ph.representation) not in {"",REPRESENTATION,"plane_stress"}:
        reject("physics","The rectangular backend supports static small-strain plane-stress linear elasticity only")
    if len(spec.materials)!=1:
        reject("materials","Exactly one uniform isotropic material is required")
    else:
        mat=spec.materials[0]
        if mat.region not in {None,"domain"} or set(mat.properties)-{"E","nu"}:
            reject("materials","Only E and nu of one uniform material are supported")
        for key,dest in (("E","youngs_modulus_pa"),("nu","poisson_ratio")):
            try:
                cfg[dest]=(_scalar(mat.properties[key],STRESS_TO_PA) if key=="E" else _fraction(mat.properties[key]))
            except (KeyError,ValueError): reject("materials."+key,"Required material property is missing/invalid","data")
    edges=[];points=[]
    if not spec.boundary_conditions:
        reject("boundary_conditions","At least one support is required","data")
    for i,bc in enumerate(spec.boundary_conditions):
        field=f"boundary_conditions.{i}"
        if _token(bc.kind) not in {"clamped","fixed","zero_displacement"} or not bc.components or not set(bc.components)<={"x","y"}:
            reject(field,"Only zero prescribed x/y translations are implemented")
            continue
        if bc.value is not None:
            try:
                if not _is_zero_displacement(bc.value, bc.components):
                    raise ValueError("nonzero or malformed displacement")
            except (TypeError, ValueError):
                reject(field+".value","Only zero-displacement restraints are implemented")
                continue
        if bc.point is not None and bc.interval is None:
            try:
                fact=_factor(bc.point,LENGTH_TO_M)
                x,y=bc.point.value
                points.append((_number(x)*fact,_number(y)*fact,tuple(bc.components)))
            except (TypeError,ValueError): reject(field+".point","Point support requires a coordinate pair and length unit","data")
        elif bc.location in {"left","right","top","bottom"} and bc.interval is not None and bc.point is None:
            try:
                fact=_factor(bc.interval,LENGTH_TO_M)
                a,b=bc.interval.value
                edges.append((bc.location,_number(a)*fact,_number(b)*fact,tuple(bc.components)))
            except (TypeError,ValueError): reject(field+".interval","Edge support requires [start,end] and length unit","data")
        else:
            reject(field,"Supports require an edge with explicit interval or a point coordinate", "data")
    cfg["edge_supports_m"]=tuple(edges)
    cfg["point_supports_m"]=tuple(points) if points else None
    # The LLM supplies typed intent; deterministic Python translates it.
    # Separate load cases and ambiguous load combinations are NOT silently merged.
    if not spec.loads:
        reject("loads", "At least one applied load is required", "data")
    elif len(spec.loads) > 8:
        reject("loads", "Composer supports at most eight traction patches")
    else:
        multiple = len(spec.loads) > 1
        if multiple and any(_token(load.load_case) != "simultaneous" for load in spec.loads):
            reject(
                "loads.load_case",
                "Multiple loads are not identified as one explicitly simultaneous load case; "
                "they cannot be combined by assumption.",
                "decision",
                question=("Do all these loads act simultaneously in one load case, or do "
                          "they represent separate loading scenarios? The present solver "
                          "can optimize only one simultaneous load case."),
            )

        patches = []
        for i, load in enumerate(spec.loads):
            field = f"loads.{i}"
            if load.kind != LOAD_KIND or load.location not in {"left", "right", "top", "bottom"}:
                reject(field, "Only a uniformly distributed total force on an exterior edge is supported")
                continue
            try:
                factor = _factor(load.interval, LENGTH_TO_M)
                a, b = load.interval.value
                a, b = _number(a) * factor, _number(b) * factor
                if not 0 <= a < b:
                    raise ValueError("interval must increase")
            except (TypeError, ValueError, AttributeError):
                reject(field + ".interval", "Each load requires an explicit increasing [start,end] length interval", "data")
                continue
            try:
                factor = _factor(load.magnitude, FORCE_TO_N)
                raw = load.magnitude.value
                if isinstance(raw, (tuple, list)) and len(raw) == 2:
                    force = tuple(_number(x) * factor for x in raw)
                    if load.direction:
                        direction = FORCE_DIRECTIONS[(load.direction or "").strip().lower()]
                        # A direction and a vector must express the same in-plane force.
                        cross = force[0] * direction[1] - force[1] * direction[0]
                        along = force[0] * direction[0] + force[1] * direction[1]
                        if not math.isclose(cross, 0.0, rel_tol=1e-10, abs_tol=1e-8) or along <= 0:
                            raise ValueError("force vector and stated direction disagree")
                else:
                    direction = FORCE_DIRECTIONS[(load.direction or "").strip().lower()]
                    scalar = _number(raw) * factor
                    if scalar <= 0:
                        raise ValueError("scalar force magnitude must be positive")
                    force = tuple(scalar * component for component in direction)
                if force == (0, 0):
                    raise ValueError("zero load")
            except (TypeError, ValueError, KeyError, AttributeError):
                reject(field + ".magnitude", "Each load needs a nonzero in-plane force vector, or a positive magnitude with supported direction and explicit force units", "data")
                continue
            patches.append((load.location, a, b, force))

        # Fail closed on partial compilation. Never drop an invalid load.
        if len(patches) == len(spec.loads):
            first = patches[0]
            cfg["traction_edge"] = first[0]
            cfg["traction_interval_m"] = (first[1], first[2])
            cfg["load_patch_m"] = round(first[2] - first[1], 12)
            cfg["force_n"] = tuple(sum(p[3][j] for p in patches) for j in (0, 1))
            if multiple:
                # This field is assembled exclusively by verified Python/UFL.
                cfg["traction_patches_m"] = tuple(patches)
    opt=spec.optimization
    if opt is None:
        reject("optimization","Objective and constraints are required","data")
    else:
        if opt.design_variable not in {DESIGN_VARIABLE,"level_set"}:
            reject("optimization.design_variable","Only evolving material/level-set design is implemented")
        if (len(opt.objectives) != 1 or opt.objectives[0].sense != "minimize"
                or opt.objectives[0].quantity != OBJECTIVE
                or opt.objectives[0].aggregation not in (None, "")):
            reject("optimization.objectives", "Only one simultaneous load case with a single compliance objective and no cross-case aggregation is implemented")
        if opt.p_norm_exponent is not None and opt.p_norm_exponent!=int(P_NORM):
            reject("optimization.p_norm_exponent","Only p=6 is implemented")
        vol=[c for c in opt.constraints if c.quantity==VOLUME_QUANTITY]
        stress=[c for c in opt.constraints if c.quantity==STRESS_QUANTITY]
        if len(vol)!=1 or vol[0].relation!="<=" or vol[0].region!="domain":
            actual = [(c.relation, c.region) for c in vol]
            reject("optimization.constraints", "One volume-fraction upper bound must explicitly reference region 'domain'; "
                   f"saved (relation, region) values: {actual!r}. Never infer the reference domain.")
        else:
            try: cfg["volume_fraction"]=_fraction(vol[0].limit)
            except (TypeError,ValueError): reject("optimization.constraints","Missing/invalid volume fraction","data")
        if opt.stress_requirement==VOLUME_ONLY and not stress:
            cfg["stress_limit_pa"]=None
        elif opt.stress_requirement==PNORM_LIMIT and len(stress)==1 and stress[0].region=="domain" and stress[0].relation=="<=":
            try: cfg["stress_limit_pa"]=_scalar(stress[0].limit,STRESS_TO_PA)
            except (TypeError,ValueError): reject("optimization.constraints","Missing/invalid calibrated p-norm upper bound","data")
        else:
            reject("optimization.stress_requirement","Only volume-only or calibrated p=6 stress p-norm constraints are implemented")
        if len(opt.constraints)!=len(vol)+len(stress):
            reject("optimization.constraints","An additional unsupported optimization constraint was requested")
    if spec.assumptions or (spec.manufacturing and (spec.manufacturing.process or spec.manufacturing.requirements)):
        reject("assumptions","Unmapped assumptions/manufacturing requirements cannot be enforced")
    if issues:
        return SpecAssessment(config=None, issues=issues, questions=questions[:MAX_QUESTIONS])
    try:
        return SpecAssessment(config=Structural2DConfig.from_dict(cfg), issues=[], questions=[])
    except (ValueError, TypeError) as e:
        reject("config", "Solver configuration rejected: " + str(e), "data")
        return SpecAssessment(config=None, issues=issues, questions=questions[:MAX_QUESTIONS])
