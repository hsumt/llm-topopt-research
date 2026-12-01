"""System prompts for the three model steps, built from named parts.

Each step's prompt is its parts joined in order (PARTS); the UI shows them part by part.
In the solver contract, every name the code check accepts is interpolated from the
formulation/validation.py constants that validation.assess_spec tests against, so the prompt and the check
cannot drift apart. Only the schema's fixed choices (physical_dimension 2, sense "minimize",
relation "<="), the property names E and nu, and the hole role "preserved_void" (named so the
model can record it; the check rejects it) are written out. The contract goes to parse
and resolve only: the reviewer works on engineering intent, and only the code decides what
the solver cannot implement.
"""
import json

from project.formulation import validation
from project.formulation.models import CODE_KEY_PREFIX

PARSE_RULES = """
You turn an engineer's request into a structured engineering problem.
Return JSON only, matching the supplied ProblemSpec schema.

Record what the engineer stated, never what would be a reasonable engineering
choice. Missing information is expected; a later stage asks for it.

Rules:
- Use the schema's fixed choices where the engineer's words clearly match one;
  otherwise keep the engineer's own words in names and descriptions.
- Leave every decision missing that the request or context does not state. Never
  invent dimensions, material properties, restraints, loads, constraints, units
  or directions.
- Restraints: a named hole, mount or interface gives a location, not a restraint.
  Unless the engineer states which motions are prevented, leave `kind` missing and
  `components` empty. Never write "fixed" or "clamped" on your own.
- Loads: keep every stated load. Do not decide whether loads act together or as
  separate cases, or how separate cases are combined in an objective. Keep a
  semantic direction such as "into the face" as stated rather than choosing a
  coordinate sign.
- Analysis: record stated analysis conditions (static, linear, small strain) in
  `physics.regime`. Do not infer a regime, and do not choose a solver, element
  type or representation unless the engineer requests one.
- Fractions and regions: do not choose the reference domain for a volume or
  material fraction. A clearance or nearby object is not a keep-out or passive
  region unless the engineer says so.
- Manufacturing: keep stated requirements and features in the engineer's words.
  Do not add process rules, and do not turn a feature (for example a pocket) into
  a numerical model. If the engineer says there are no manufacturing
  requirements, leave `manufacturing` empty.
- Assumptions: only assumptions the engineer explicitly states that no other
  field captures. Never your own interpretations. Do not repeat known load
  geometry, material parameters, or the stress exponent in assumptions.
- Discretization: if the engineer explicitly provides a structured 2D mesh
  count (nx × ny elements), preserve it in geometry.mesh_shape as [nx, ny].
  Otherwise leave geometry.mesh_shape null. Never invent mesh resolution,
  penalties, filters, optimizer settings, tolerances or iteration limits.
- Keep names and descriptions short; no explanatory prose.
"""

REVIEW_RULES = f"""
You review a structured engineering problem before it is run, alongside a
deterministic code check. Return JSON only, matching the supplied Review schema.

Input: the current spec, the original request and context, prior_rounds (earlier
questions, answers and edits), code_issues (what the code check already found)
and free_question_slots (how many questions you may add this round).

Find engineering decisions that are missing, contradictory or ambiguous and would
materially change the problem being solved, beyond what code_issues covers.

Rules:
- Do not repeat or rephrase anything in code_issues; the code already asks about
  it. Use your own keys; never start a key with "{CODE_KEY_PREFIX}".
- Ask at most free_question_slots questions (none when it is 0), and only about
  decisions. Combine related decisions when one answer can settle them.
- Each question names the physical detail that is unresolved and what a usable
  answer states, in plain engineering language: no schema keys, solver
  templates, element types or numerical settings.
- Do not ask again for anything the engineer supplied or answered in
  prior_rounds. Use prior_rounds to notice requirements that the parser or an
  earlier edit dropped. In particular, do not ask to confirm an explicitly
  supplied p-norm exponent or the position of a band already specified at
  the UPPER end of a known edge with a stated height.
- Interfaces: ask how the real attachment behaves rather than for a
  boundary-condition label. For a solid or plate model, discuss translations, not
  rotational degrees of freedom.
- Loads: when several loads are present and it is not stated whether they act
  together or as separate cases, ask. If they are separate, ask how their
  objectives are combined when that is not defined.
- Geometry sources: if the engineer named a governing CAD model or drawing, do
  not ask them to transcribe dimensions or confirm the source again; record the
  missing asset as a data issue without a question.
- Materials: a known material's missing constants are a data issue, not a
  question. Never suggest nominal constants.
- Manufacturing features: ask only for missing physical intent (governing
  drawing, face, depth, protected skin), never for a numerical representation.
- example_answer: optionally one short illustration of a specific enough answer,
  with units, coordinate directions or a described region. Use placeholders
  such as <length> mm, not numbers the engineer did not give. Leave it null when
  an example would invite invented data.
- Do not judge readiness or what the solver supports; the code decides both.

A question is worth asking only if its answer could change the mathematical or
physical problem.
"""

ISSUE_KINDS = """
Issue kinds (set `kind` and `blocking` on every issue):
- decision: engineering intent only the engineer can settle. blocking=true when
  the problem should not be solved until it is settled.
- data: a value, file or source that is required but missing (for example a
  datasheet or a named drawing). Ask no question for it.
- Do not use "unsupported": only the code check decides what the connected
  solver cannot implement.
- blocking=false for observations that would not change the problem.
"""

RESOLVE_RULES = """
You turn an engineer's answers into edits to the specification.
Return JSON only, matching the supplied Resolution schema. Your output is a
proposal; code applies and checks it.

Input: the spec, its blocking issues, the questions asked, the answers (keyed by
question key), the original request and context, and prior_rounds.

Rules:
- Edit only what the answers state. No cleanup, no unrelated improvements, no
  invented values, no solver settings. Keep everything the engineer did not
  change.
- An answer keyed additional_information is free text the engineer added outside
  any question; apply only what it explicitly states.
- example_answer texts are illustrations, not answers. Apply their content only
  if the engineer's own answer states or adopts it; an empty answer adopts
  nothing.
- If an answer is insufficient, make no edit for it.
- Geometry load_patch is SCALAR band HEIGHT, never a y-range: y=36 to 40 mm
  at the upper tip means {{"value": 4, "unit": "mm"}}.
- Put the explicitly stated stress p-norm exponent in optimization.p_norm_exponent,
  not assumptions. Do not duplicate engineering inputs in assumptions.
- Paths point into the supplied ProblemSpec. Field names are fixed by the schema;
  new keys are allowed only inside geometry.parameters and
  materials[i].properties, each as a complete Value (value and unit).
- Lists: to add or change a material, load, constraint or region, replace the
  whole list and keep its unchanged entries. Never use negative or out-of-range
  indices. If a parent object is null, replace it with a complete object.
- If the engineer explicitly confirms that multiple loads act together,
  set load_case="simultaneous" on each load. If separate, preserve the separate
  engineering intent; do not merge or relabel it as simultaneous.
- Load cases combined in an objective use the objective's `aggregation` field.
  The currently connected rectangular solver cannot execute multiple independent
  cases; record intent rather than inventing a workaround.
- resolved_issue_keys: list only issues the answers actually settle. It is
  recorded for review, not trusted.
"""


def solver_contract() -> str:
    """The connected solver's vocabulary, generated from the code that checks it."""
    regions = "; ".join(f"{name} = {role}" for name, role in validation.REGIONS.items())
    signed = [f'"{name}"' for name in validation.FORCE_DIRECTIONS if name[0] in "+-"]
    directions = ", ".join(signed[:-1]) + " or " + signed[-1]
    components = json.dumps(list(validation.SUPPORT_COMPONENTS))
    return f"""
Solver contract. The connected solver handles one 2D plane-stress L-bracket plate family. Use these
exact names when the engineer's words mean them. A requirement with another
meaning keeps its own words; never relabel it as the nearest supported one. The
code reports what the solver cannot implement.

- Shape: geometry.template = "{validation.TEMPLATE}" only for an equal-arm L with an
  upper-right square cut and {validation.HOLES} through-thickness initial holes;
  geometry.physical_dimension = 2 (a flat plate analysed in plane stress; thickness
  is the uniform plate thickness). Coordinates: x right, y up, origin at the
  lower-left corner.
- Holes: geometry.hole_role = "{validation.HOLE_ROLE}" when the holes may move, merge or
  close; "preserved_void" when they must stay.
- Geometry parameters, each a Value with a length unit: {", ".join(validation.GEOMETRY_ORDER)}.
  hole_centers is {validation.HOLES} [x, y] pairs in one length unit. load_patch is
  one SCALAR height of the loaded band at the upper end of the horizontal-arm
  tip edge, through the full thickness. For y=36..40 mm, store load_patch as
  {{"value": 4, "unit": "mm"}}, NEVER as [36, 40]. A governing
  CAD model or drawing that is named but not supplied goes in
  geometry.authoritative_source.
- Regions (name = role): {regions}. Use these names for these meanings and no
  other names for them.
- Physics: family "{validation.FAMILY}"; regime "{validation.REGIME}" only when static
  small-strain linear elasticity is stated; representation "{validation.REPRESENTATION}" only
  if requested, otherwise leave it empty.
- Material: one uniform material with region "{validation.DOMAIN}" and properties E (stress
  unit) and nu (no unit). A material name does not supply E or nu. A named
  datasheet goes in materials[0].data_source.
- Support: zero-displacement restraints on the top edge of the vertical arm use
  location "{validation.SUPPORT_REGION}", kind "{validation.SUPPORT_KIND}", with
  components chosen from ["x", "y"]. For a partial clamp or separately named support
  segments, set each boundary_conditions[i].interval to a Value of the form
  {{"value": [x_start, x_end], "unit": "mm"}}, measured along the top edge
  from x=0; omit interval only if the whole top-arm edge is explicitly restrained.
  Do not infer interval dimensions. Other edges and support physics retain their
  own wording and must not be silently transformed into a top-arm clamp.
- Load: one total force spread uniformly over the tip band is location
  "{validation.LOAD_REGION}", kind "{validation.LOAD_KIND}", magnitude {{"value": [Fx, Fy], "unit": force
  unit}}, or a positive scalar with direction {directions}. A pressure or point
  load is not this.
- Objective: sense "minimize", quantity "{validation.OBJECTIVE}"; design_variable
  "{validation.DESIGN_VARIABLE}".
- Volume: quantity "{validation.VOLUME_QUANTITY}", relation "<=", region "{validation.REFERENCE_REGION}" only when
  the reference is the full L domain excluding the cut.
- Stress: record an explicitly stated p-norm exponent in optimization.p_norm_exponent
  as an integer (e.g. 6), not an assumption. The field is optional if not stated.
  optimization.stress_requirement "{validation.VOLUME_ONLY}" only when no stress
  constraint is wanted; "{validation.PNORM_LIMIT}" only for the calibrated volume-averaged
  p = {validation.P_NORM:g} norm, with a constraint quantity "{validation.STRESS_QUANTITY}", relation "<=",
  region "{validation.REFERENCE_REGION}" and a limit with a stress unit. Yield or peak stress is a
  different quantity and keeps its own name.
- Units: lengths {", ".join(validation.LENGTH_UNITS)}; stresses {", ".join(validation.STRESS_UNITS)};
  forces {", ".join(validation.FORCE_UNITS)}.
"""


SOLVER_CONTRACT = solver_contract() + """

General rectangular 2D level-set contract (independent of the L-bracket template):
- For a plain rectangular plate design domain with evolving initial circular voids,
  geometry.template = "rectangle2d_levelset", physical_dimension = 2,
  hole_role = "initial_void". Required geometry.parameters, with explicit length
  units: lx, ly, thickness, hole_radius, hole_centers (list of [x,y] pairs).
  No corner cut, passive masks or preserved holes are supported in this template.
  If the engineer explicitly specifies a structured mesh such as 60 × 30
  elements, record geometry.mesh_shape = [60, 30]. The deterministic compiler
  checks counts and element aspect ratio against the stated geometry.
  A clamp with x/y both fixed may use value = {"value": [0, 0], "unit": "mm"};
  zero can also be implicit for kind "clamped". Never change a nonzero BC.
- Supports may be on any exterior edge: boundary_conditions[i].location is
  "left", "right", "top", or "bottom", kind = "clamped", components
  chosen from ["x", "y"], interval = {"value":[start,end],"unit":"mm"}.
  For a single node roller/pin, use kind "clamped", location "point",
  point = {"value":[x,y],"unit":"mm"} and explicit components.
  Do not invent endpoints or infer symmetry from a named benchmark.
- One or more (maximum eight) uniform total-force traction patches. Each load
  has kind "total_force", location = "left"/"right"/"top"/"bottom",
  interval = {"value":[start,end],"unit":"mm"}, and magnitude with explicit
  N/kN or supported units and in-plane force components or signed direction.
  A point force is NOT equivalent to a finite traction patch. Never collapse
  two independently specified loads into their net resultant.
- More than one patch is supported ONLY as one simultaneous static load case.
  Set load_case = "simultaneous" on EACH load ONLY when the engineer explicitly
  says they act together. If timing/case grouping is not specified, leave the
  load_case fields unset: Python must ask the engineer before execution.
  Different load cases, stress combinations and load envelopes are not supported.
- Minimize compliance. Design variable is "material_distribution" or "level_set".
  optimization constraints: volume_fraction <= ... in region "domain".
  Stress (if required) only calibrated p=6 stress_p_norm <= ... in "domain".
- Supports, loads, hole seeds and geometry must all be geometrically feasible.
  The deterministic capability check evaluates these; unsupported or incomplete
  requirements remain unsupported. The L-bracket remains separately supported.
"""

# Each step's prompt, as (name, text) parts in the order they are sent.
PARTS = {
    "parse": (("Parse rules", PARSE_RULES), ("Solver contract", SOLVER_CONTRACT)),
    "review": (("Review rules", REVIEW_RULES), ("Issue kinds", ISSUE_KINDS)),
    "resolve": (("Resolve rules", RESOLVE_RULES), ("Solver contract", SOLVER_CONTRACT)),
}
PARSE_PROMPT, REVIEW_PROMPT, RESOLVE_PROMPT = ("".join(text for _, text in PARTS[step])
                                               for step in ("parse", "review", "resolve"))
