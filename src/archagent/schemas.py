"""Canonical Pydantic data contracts & LangGraph state schema for ArchAgent."""

from __future__ import annotations

from typing import Literal, TypedDict

from pydantic import BaseModel, Field, field_validator

Direction = Literal["N", "S", "E", "W", "NE", "NW", "SE", "SW"]
FinishTier = Literal["basic", "standard", "luxury"]
SolverEngine = Literal["auto", "ortools", "spine_bsp"]
RoomType = Literal[
    "living",
    "dining",
    "kitchen",
    "bedroom",
    "master_bedroom",
    "toilet",
    "bathroom",
    "pooja",
    "courtyard",
    "utility",
    "pantry",
    "store",
    "parking",
    "foyer",
    "balcony",
    "corridor",
    "study",
    "staircase",
]
ZoneBand = Literal[
    "front_left",
    "front_center",
    "front_right",
    "mid_left",
    "mid_center",
    "mid_right",
    "back_left",
    "back_center",
    "back_right",
]
AdjacencyRelation = Literal["adjacent", "attached", "near", "separate"]
ConnectionType = Literal["main_entry", "door", "open_arch", "attached_door", "staircase"]
OpeningType = Literal["main_entry", "door", "open_arch"]
IssueSeverity = Literal["error", "warning", "info"]
RuleStatus = Literal["PASS", "FAIL", "ADVISORY", "UNVERIFIED", "HUMAN_REVIEW_REQUIRED"]
ProvenanceKind = Literal["official", "advisory", "indicative", "user_supplied", "engineering_assumption"]
TerminalStatus = Literal["PASSED", "FAILED", "INFEASIBLE", "UNVERIFIED"]
CostStatus = Literal["VERIFIED", "USER_SUPPLIED", "INSUFFICIENT_COST_DATA"]
SetbackSourceMode = Literal["user_supplied", "conceptual_default", "missing"]
RetrievalMode = Literal["vector", "keyword_fallback", "no_match", "error"]


class UIParameters(BaseModel):
    """Explicit sidebar inputs that take precedence over ambiguous LLM guesses."""

    plot_width_ft: float = Field(default=30.0, ge=15.0, le=120.0)
    plot_length_ft: float = Field(default=40.0, ge=20.0, le=150.0)
    facing: Direction = "N"
    floors: int = Field(default=1, ge=1, le=3, description="Number of floors (1 = single, 2 = duplex G+1, 3 = triplex G+2).")
    finish_tier: FinishTier = "standard"
    budget_inr: float | None = Field(default=None, ge=0.0)
    ceiling_height_ft: float = Field(default=10.0, ge=8.0, le=14.0)
    max_iterations: int = Field(default=4, ge=1, le=8)
    llm_model: str = "llama3.1:8b"
    strict_room_lock: bool = Field(
        default=True,
        description="Block optional rooms not explicitly requested in the prompt.",
    )
    cap_human_scale: bool = Field(
        default=True,
        description="Cap room sizes to realistic architectural proportions on large plots (remainder = Open Garden).",
    )
    layout_variant: int = Field(
        default=0,
        ge=0,
        le=3,
        description="Architectural topology variant (0..3) so different prompts/clicks produce distinct plans.",
    )
    solver_engine: SolverEngine = Field(
        default="auto",
        description="Layout packing engine: auto (OR-Tools CP-SAT with Spine-BSP fallback), ortools, or spine_bsp.",
    )
    user_setbacks: Setbacks | None = Field(
        default=None,
        description="Optional user-supplied plot setbacks (front/rear/left/right ft). Overrides conceptual defaults.",
    )
    use_conceptual_defaults: bool = Field(
        default=True,
        description="When user_setbacks is None, use conceptual tier assumptions (never statutory) if True.",
    )
    jurisdiction: str = Field(
        default="",
        description="Optional user-supplied location/jurisdiction label for RAG metadata filtering (not auto-detected).",
    )
    user_rate_low: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional user-supplied minimum turnkey cost rate (INR/sq.ft). Overrides local_rates.json as USER_SUPPLIED.",
    )
    user_rate_high: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional user-supplied maximum turnkey cost rate (INR/sq.ft). Overrides local_rates.json as USER_SUPPLIED.",
    )


class RoomSpec(BaseModel):
    """Structured architectural room requirement."""

    id: str
    name: str
    room_type: RoomType
    floor: int = Field(default=0, ge=0, description="0 = Ground floor (keeps duplex schema-compatible).")
    preferred_zone: ZoneBand = "mid_center"
    target_area_sqft: float = Field(default=120.0, gt=0.0)
    max_area_sqft: float | None = Field(default=None, gt=0.0)
    min_width_ft: float = Field(default=8.0, gt=0.0)
    priority: int = Field(default=2, ge=1, le=3, description="1 = essential, 2 = important, 3 = optional")
    is_attached_to: str | None = Field(
        default=None,
        description="Room ID that this toilet/bathroom/balcony should attach directly inside/beside.",
    )
    is_circulation: bool = Field(
        default=False,
        description="True for hallways/passages/lobbies separating rooms from circulation.",
    )
    is_requested: bool = Field(
        default=True,
        description="True if requested by the homeowner prompt or core NBHK baseline.",
    )


class AdjacencyRule(BaseModel):
    """Desired spatial relationship between two rooms."""

    room_a: str
    room_b: str
    relation: AdjacencyRelation = "adjacent"


ConstraintKind = Literal["hard", "soft"]
ConstraintCategory = Literal[
    "room_count",
    "exclusion",
    "area",
    "dimensions",
    "adjacency",
    "separation",
    "position",
    "attached",
    "total_area",
    "style",
    "daylight",
    "flow",
    "privacy",
    "vastu",
]


class ExtractedConstraint(BaseModel):
    """A single hard or soft spatial constraint extracted from the user prompt."""

    id: str
    kind: ConstraintKind
    category: ConstraintCategory
    target_rooms: list[str] = Field(default_factory=list)
    value: str = ""
    numeric_value: float | None = None
    source_phrase: str = ""
    satisfied: bool | None = None
    status_note: str = ""


class AreaRequirement(BaseModel):
    """Explicit room area or WxL dimension constraint from the user prompt."""

    room_type_or_id: str
    target_area_sqft: float | None = None
    width_ft: float | None = None
    length_ft: float | None = None


class ClarificationQuestion(BaseModel):
    """Quick inline clarifying question triggered on vague/under-specified prompts."""

    key: str
    question: str
    options: list[str] = Field(default_factory=list)
    default: str = ""


class SpatialIntent(BaseModel):
    """Structured Semantic Parsing result separating Hard Constraints vs. Soft Preferences."""

    style_tags: list[str] = Field(default_factory=list)
    daylight_level: Literal["normal", "high"] = "normal"
    flow_preference: Literal["balanced", "open", "private"] = "balanced"
    vastu_priority: bool = False
    total_built_up_target_sqft: float | None = None
    total_area_exceeds_buildable: bool = False
    max_legal_buildable_sqft: float | None = None
    area_conflict_message: str = ""
    area_overrides: list[AreaRequirement] = Field(default_factory=list)
    position_hints: dict[str, Literal["left", "right", "front", "back", "center"]] = Field(default_factory=dict)
    compass_hints: dict[str, str] = Field(default_factory=dict)
    custom_adjacencies: list[AdjacencyRule] = Field(default_factory=list)
    attached_overrides: dict[str, str] = Field(
        default_factory=dict,
        description="Maps toilet/bath room_type -> parent bedroom id/type (e.g. 'bedroom_2').",
    )
    hard_constraints: list[ExtractedConstraint] = Field(default_factory=list)
    soft_constraints: list[ExtractedConstraint] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_questions: list[ClarificationQuestion] = Field(default_factory=list)


class ConnectionEdge(BaseModel):
    """Explicit planned circulation edge before placing any walls or doors."""

    from_room: str
    to_room: str
    connection_type: ConnectionType = "door"


class ArchitecturalBrief(BaseModel):
    """Output of Agent 1 (Requirement Analyst)."""

    summary: str = Field(default="Single-floor residential layout")
    plot_width_ft: float = Field(gt=0.0)
    plot_length_ft: float = Field(gt=0.0)
    facing: Direction = "N"
    floors: int = Field(default=1, ge=1)
    finish_tier: FinishTier = "standard"
    budget_inr: float | None = None
    bedrooms_count: int = Field(default=2, ge=0, le=6)
    special_features: list[str] = Field(default_factory=list)
    strict_room_lock: bool = True
    explicit_room_list_mode: bool = False
    allow_hallway: bool = True
    allow_attached_bath: bool = True
    excluded_features: list[str] = Field(default_factory=list)
    layout_variant: int = 0
    intent: SpatialIntent | None = None
    rooms: list[RoomSpec] = Field(default_factory=list)
    adjacencies: list[AdjacencyRule] = Field(default_factory=list)
    connections: list[ConnectionEdge] = Field(default_factory=list)

    @field_validator("special_features")
    @classmethod
    def normalize_features(cls, value: list[str]) -> list[str]:
        return [item.strip().lower().replace(" ", "_") for item in value if item.strip()]


class Setbacks(BaseModel):
    """Mandatory plot setbacks in feet (front = road-facing edge)."""

    front_ft: float = Field(ge=0.0)
    rear_ft: float = Field(ge=0.0)
    left_ft: float = Field(ge=0.0)
    right_ft: float = Field(ge=0.0)


class BuildableBounds(BaseModel):
    """Exact buildable rectangle inside the plot after setback deductions."""

    x: float
    y: float
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)

    @property
    def area_sqft(self) -> float:
        return round(self.width * self.height, 2)


class CostBreakdown(BaseModel):
    """Deterministic INR construction estimate breakdown."""

    finish_tier: FinishTier
    built_up_area_sqft: float
    rate_low_inr_per_sqft: float = 0.0
    rate_high_inr_per_sqft: float = 0.0
    total_low_inr: float = 0.0
    total_high_inr: float = 0.0
    midpoint_inr: float = 0.0
    categories_inr: dict[str, float] = Field(default_factory=dict)
    within_budget: bool | None = None
    status: CostStatus = "INSUFFICIENT_COST_DATA"
    rate_low: float | None = None
    rate_high: float | None = None
    area_basis: str = "buildable_footprint_x_floors"
    source_label: str = ""
    scope_notes: str = ""


class RuleEvaluation(BaseModel):
    """Per-rule compliance or engineering evaluation bound to its evidence."""

    rule_id: str
    category: str
    description: str
    status: RuleStatus = "UNVERIFIED"
    provenance: ProvenanceKind = "engineering_assumption"
    measured_value: str | None = None
    required_value: str | None = None
    source_file: str = ""
    source_section: str = ""
    page_number: int | None = None
    evidence_excerpt: str = ""
    notes: str = ""


class SetbackEvaluation(BaseModel):
    """Transparent setback evaluation distinguishing user-supplied vs conceptual vs missing."""

    setbacks: Setbacks
    source_mode: SetbackSourceMode = "conceptual_default"
    provenance: ProvenanceKind = "engineering_assumption"
    status: RuleStatus = "UNVERIFIED"
    is_feasible: bool = True
    raw_buildable_width_ft: float = 0.0
    raw_buildable_height_ft: float = 0.0
    infeasible_reason: str = ""
    notes: str = ""


class AgentFallbackInfo(BaseModel):
    """Structured transparency record when an LLM agent falls back or runs degraded."""

    agent_name: str = ""
    model_attempted: str = ""
    available: bool = False
    structured_ok: bool = False
    fallback_reason: str = ""
    fallback_path: str = ""
    is_degraded: bool = False


class RetrievalDiagnostics(BaseModel):
    """Diagnostic metadata for one RAG retrieval query."""

    category: str
    query: str = ""
    mode: RetrievalMode = "no_match"
    hit_count: int = 0
    top_score: float | None = None
    error: str = ""
    notes: str = ""


class ComplianceCitation(BaseModel):
    """Local RAG source citation."""

    category: str
    source_file: str
    section: str = ""
    excerpt: str
    source_kind: str = "indicative"


class ComplianceReport(BaseModel):
    """Output of Agent 2 (Compliance & Cost Estimator)."""

    setbacks: Setbacks
    buildable: BuildableBounds | None = None
    plot_area_sqft: float
    buildable_area_sqft: float
    ground_coverage_pct: float
    estimated_far: float
    requested_program_area_sqft: float
    area_scale_factor: float = 1.0
    cost: CostBreakdown
    compliance_flags: list[str] = Field(default_factory=list)
    orientation_tips: list[str] = Field(default_factory=list)
    citations: list[ComplianceCitation] = Field(default_factory=list)
    zoning_template_name: str = ""
    zoning_template_excerpt: str = ""
    summary: str = ""
    rule_evaluations: list[RuleEvaluation] = Field(default_factory=list)
    setback_evaluation: SetbackEvaluation | None = None
    retrieval_diagnostics: list[RetrievalDiagnostics] = Field(default_factory=list)
    compliance_status: RuleStatus = "UNVERIFIED"


class RoomZoning(BaseModel):
    """LLM zoning assignment for a single room."""

    room_id: str
    zone: ZoneBand
    area_weight: float = Field(default=1.0, gt=0.1, le=5.0)
    attach_to: str | None = None
    rationale: str = ""


class ZoningPlan(BaseModel):
    """Output of Agent 3A (LLM Spatial Zoning + Circulation Graph)."""

    assignments: list[RoomZoning] = Field(min_length=1)
    connections: list[ConnectionEdge] = Field(default_factory=list)
    design_notes: str = ""


class PlacedRoom(BaseModel):
    """Exact room rectangle in plot-local feet (y=0 is front/road edge)."""

    id: str
    name: str
    room_type: RoomType
    floor: int = 0
    zone: ZoneBand = "mid_center"
    x: float
    y: float
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)
    is_attached_to: str | None = None
    is_auto_inserted: bool = False
    is_circulation: bool = False

    @property
    def area_sqft(self) -> float:
        return round(self.width * self.height, 2)

    @property
    def x2(self) -> float:
        return round(self.x + self.width, 4)

    @property
    def y2(self) -> float:
        return round(self.y + self.height, 4)

    @property
    def cx(self) -> float:
        return round(self.x + self.width / 2.0, 4)

    @property
    def cy(self) -> float:
        return round(self.y + self.height / 2.0, 4)


class WallSegment(BaseModel):
    """2D wall line segment extruded directly to 3D in Three.js."""

    id: str
    floor: int = 0
    x1: float
    y1: float
    x2: float
    y2: float
    thickness_ft: float
    is_exterior: bool = False


class DoorOpening(BaseModel):
    """Door or open-arch opening placed strictly along a valid wall segment."""

    id: str
    floor: int = 0
    room_a: str
    room_b: str | None = None  # None = main exterior entrance
    x: float
    y: float
    width_ft: float = 3.0
    orientation: Literal["horizontal", "vertical"] = "horizontal"
    is_main_entrance: bool = False
    opening_type: OpeningType = "door"
    swing_sign: int = 1


class WindowOpening(BaseModel):
    """Window opening placed on an exterior wall of a habitable/service room."""

    id: str
    floor: int = 0
    room_id: str
    x: float
    y: float
    width_ft: float = 4.0
    sill_height_ft: float = 3.0
    height_ft: float = 4.0
    orientation: Literal["horizontal", "vertical"] = "horizontal"


class FloorPlanLayout(BaseModel):
    """Single Source of Truth consumed by Critic, 2D SVG/PNG, and 3D Three.js."""

    plot_width_ft: float
    plot_length_ft: float
    facing: Direction
    floors: int = 1
    ceiling_height_ft: float = 10.0
    slab_thickness_ft: float = 0.5
    staircase_footprint: BuildableBounds | None = None
    setbacks: Setbacks
    buildable: BuildableBounds
    footprint: BuildableBounds | None = Field(
        default=None,
        description="Actual enclosed building envelope inside `buildable` (remainder = Open Garden/Lawn).",
    )
    solver_name: str = "staggered_spine_bsp"
    rooms: list[PlacedRoom] = Field(default_factory=list)
    walls: list[WallSegment] = Field(default_factory=list)
    doors: list[DoorOpening] = Field(default_factory=list)
    windows: list[WindowOpening] = Field(default_factory=list)
    connections: list[ConnectionEdge] = Field(default_factory=list)
    compass_north_angle_deg: float = Field(
        default=180.0,
        description="Clockwise rotation of the North arrow on the sheet (road is always at bottom y=0).",
    )
    notes: list[str] = Field(default_factory=list)

    @property
    def active_envelope(self) -> BuildableBounds:
        return self.footprint if self.footprint is not None else self.buildable


class CriticIssue(BaseModel):
    """Actionable validation finding from Agent 4 (Spatial Critic)."""

    severity: IssueSeverity
    code: str
    room_ids: list[str] = Field(default_factory=list)
    message: str
    suggested_fix: str = ""


class CriticResult(BaseModel):
    """Output of Agent 4 (Spatial Critic)."""

    passed: bool
    score: float = Field(ge=0.0, le=100.0)
    hard_errors: int = 0
    warnings: int = 0
    reachable_rooms: list[str] = Field(default_factory=list)
    unreachable_rooms: list[str] = Field(default_factory=list)
    adjacency_satisfied: int = 0
    adjacency_total: int = 0
    door_counts: dict[str, int] = Field(default_factory=dict)
    single_entry_bedrooms_ok: bool = True
    hard_constraints_satisfied: tuple[int, int] = (0, 0)
    soft_constraints_satisfied: tuple[int, int] = (0, 0)
    constraint_audit: list[ExtractedConstraint] = Field(default_factory=list)
    issues: list[CriticIssue] = Field(default_factory=list)
    summary: str = ""


class CriticAttempt(BaseModel):
    """Audit entry for one Layout Generator -> Spatial Critic iteration."""

    iteration: int
    score: float
    passed: bool
    hard_errors: int
    warnings: int
    zoning_notes: str = ""
    issues: list[CriticIssue] = Field(default_factory=list)


class ArchAgentState(TypedDict, total=False):
    """Shared state object passing through the LangGraph StateGraph."""

    raw_prompt: str
    ui_params: UIParameters
    brief: ArchitecturalBrief | None
    compliance: ComplianceReport | None
    zoning_plan: ZoningPlan | None
    layout: FloorPlanLayout | None
    critic_result: CriticResult | None
    best_layout: FloorPlanLayout | None
    best_critic_result: CriticResult | None
    best_critic_score: float
    iteration: int
    max_iterations: int
    critic_history: list[CriticAttempt]
    errors: list[str]
    agent_logs: list[str]
    terminal_status: TerminalStatus | None
    fallback_info: list[AgentFallbackInfo]
