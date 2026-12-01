"""Defines the typed engineering specification and the records for review, clarification, revision and model usage.
 Pydantic validates structure, but a structurally valid specification is not necessarily physically valid or supported. This fact is determined later.
 ln. 4 - 113 -  Engineering Problem Representation
 ln. 114 - 185 - State of the Workflow
 - Session additionally preserves the original request, review, revisions, model usage and failure state.
 - ProblemSpec is the engineering problem
"""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from project.agents.errors import RequestState

class Model(BaseModel): # throws errors if extra comes in
    model_config = ConfigDict(extra="forbid")
class Value(Model): # any value with units (125 N for example)
    value: Any
    unit: str | None = None
class Region(Model): # regions of the model
    name: str
    description: str
    role: str | None = None
class Geometry(Model): 
    template: str | None = None
    hole_role: str | None = None
    authoritative_source: str | None = None
    physical_dimension: Literal[1, 2, 3] | None = None
    description: str | None = None
    parameters: dict[str,Value] = Field(default_factory=dict)
    # Optional explicit engineer-specified structured-mesh count [nx, ny].
    mesh_shape: tuple[StrictInt, StrictInt] | None = None
    regions: list[Region] = Field(default_factory=list)

class Material(Model):
    name: str | None = None
    region: str | None = None
    data_source: str | None = None
    properties: dict[str, Value] = Field(default_factory=dict)

class BoundaryCondition(Model):
    name: str
    location: str | None = None
    kind: str | None = None
    components: list[str] = Field(default_factory=list)
    value: Value | None = None
    # Optional [x_start, x_end] with explicit length units, measured from x=0
    # on the top edge of the L-bracket's vertical arm. Absence means whole edge.
    interval: Value | None = None
    # Mesh-aligned physical point for roller/pin displacement component.
    point: Value | None = None
class Load(Model):
    name: str
    location: str | None = None
    kind: str | None = None
    magnitude: Value | None = None
    direction: str | None = None
    load_case: str | None = None
    # Explicit edge coordinate interval; required for generalized rectangle loads.
    interval: Value | None = None
class Objective(Model):
    sense: Literal["minimize", "maximize"] | None = None
    quantity: str | None = None
    aggregation: str | None = None


class Constraint(Model):
    quantity: str | None = None
    relation: Literal["<=", ">=", "="] | None = None
    limit: Value | None = None
    region: str | None = None


class Optimization(Model):
    stress_requirement: Literal["volume_only", "pnorm_limit"] | None = None
    # Explicit engineer-specified exponent; the current backend implements p=6 only.
    p_norm_exponent: StrictInt | None = None
    design_variable: str | None = None
    objectives: list[Objective] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)


class Manufacturing(Model):
    process: str | None = None
    requirements: list[str] = Field(default_factory=list)

class Physics(Model):
    family: Literal[
        "solid_mechanics",
        "thermal",
        "fluid",
        "electromagnetics",
        "other",
        "unknown",
    ] = "unknown"

    representation: str | None = None
    regime: str | None = None
class ProblemSpec(Model):
    name: str
    problem_kind: Literal[
        "simulation",
        "optimization",
        "inverse_problem",
        "unknown",
    ] = "unknown"

    geometry: Geometry | None = None
    physics: Physics | None = None

    materials: list[Material] = Field(default_factory=list)
    boundary_conditions: list[BoundaryCondition] = Field(default_factory=list)
    loads: list[Load] = Field(default_factory=list)

    optimization: Optimization | None = None
    manufacturing: Manufacturing | None = None

    assumptions: list[str] = Field(default_factory=list)

# Keys of issues and questions raised by the code check (lbracket.assess_spec) start with this;
# the reviewer may not use it, so the prefix also tells the two origins apart.
CODE_KEY_PREFIX = "solver_"


class Issue(Model): # a spec problem found by the code check (lbracket.assess_spec) or the reviewer
    key: str
    field: str | None = None
    description: str
    blocking: bool = True
    kind: Literal["decision", "data", "unsupported"] = "decision"


class Question(Model): # clarifying question
    key: str
    issue_keys: list[str] = Field(default_factory=list)
    prompt: str
    why: str
    answer_type: Literal["text", "single_choice"] = "text"
    options: list[str] = Field(default_factory=list)
    example_answer: str | None = None


class Review(Model): #part of the reviews. Lists issues and questions
    issues: list[Issue] = Field(default_factory=list)
    questions: list[Question] = Field(default_factory=list)

class Update(Model): # updates the fields with answers
    path: list[StrictStr | StrictInt]
    value: Any


class Resolution(Model):
    updates: list[Update] = Field(default_factory=list)
    resolved_issue_keys: list[str] = Field(default_factory=list)


class Usage(Model): # one model call: step, model, token counts, and whether the reply came from the cache
    step: Literal["parse", "review", "resolve"]
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hit: bool = False


class Revision(Model): # what was asked -> what the human said -> how the AI interpreted that answer -> what changed in the spec
    questions: list[Question] = Field(default_factory=list)
    answers: dict[str, str] = Field(default_factory=dict)
    resolution: Resolution


class ModelFailure(Model):
    stage: Literal["parse", "review", "resolve"]
    code: str
    message: str
    next_step: str
    request_state: RequestState
    retryable: bool


class Session(Model): # original request + context + specification + review + revisions + AI usage + parse/failure state + answers kept for retry
    original_request: str
    context: str | None = None
    spec: ProblemSpec
    review: Review
    revisions: list[Revision] = Field(default_factory=list)
    usage: list[Usage] = Field(default_factory=list)
    parse_completed: bool = False
    failure: ModelFailure | None = None
    pending_answers: dict[str, str] = Field(default_factory=dict)
