from decimal import Decimal
from dataclasses import dataclass
from typing import Literal, NotRequired, Protocol, TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    import numpy as np
else:
    # Resolve array annotations on introspection. Importing the error and wire
    # types alone must work in the stdlib-only schema/statistics environment.
    class _ArrayTypes:
        @property
        def ndarray(self):
            from numpy import ndarray
            return ndarray

    np = _ArrayTypes()

Variant = Literal["fog", "full"]
Mode = Literal["haul", "sprint"]
ObsFormat = Literal["ascii_json", "json"]
ActionSet = Literal["macro", "primitive"]
Outcome = Literal["running", "arrived", "destroyed", "stranded", "timeout",
                  "call_cap", "abandoned", "invalid_streak"]
Direction = Literal["U", "D", "L", "R"]
PrimitiveRefusal = Literal["out_of_bounds", "keel", "heat_lock", "hold_full",
                           "insufficient_fuel", "budget"]
Interrupt = Literal["hazard_damage", "unexpected_terrain", "blocked", "hold_full",
                    "fuel_low", "heat_lock", "budget"]
Error = Literal["episode_over", "bad_action", "not_available", "not_at_base",
                "tier_max", "item_max", "already_owned", "no_item", "not_owned",
                "already_active", "insufficient_cargo", "nothing_to_sell",
                "already_full", "insufficient_credits", "insufficient_fuel",
                "blocked", "stale_plan", "unreachable", "budget", "recall_limit"]
Warning = Literal["unknown_ore", "flagged", "heat", "fuel_upper_exceeds_current", "budget"]

LINES = ("tank", "hull", "hold", "shield", "scanner")
BITS = ("stock", "comb", "punch", "auger")
ITEMS = ("fuel_cell", "repair_kit", "charge", "recall")
ORE_GLYPHS = "hctaqn"
TERRAIN_GLYPHS = "~.:=#%^&;X$_"
ActionType = Literal["move_to", "return_to_base", "moves", "scan", "sell", "buy",
                     "use", "jettison", "end_run", "switch_bit"]
Line = Literal["tank", "hull", "hold", "shield", "scanner"]
Bit = Literal["stock", "comb", "punch", "auger"]
Item = Literal["fuel_cell", "repair_kit", "charge", "recall"]
Service = Literal["refuel", "repair"]
Objective = Literal["fuel", "ticks"]
Question = Literal["fuel_to_surface", "p_hazard", "hold_value"]


@dataclass(frozen=True, slots=True)
class RulesProfile:
    name: str
    width: int
    height: int
    spawn: tuple[int, int]
    base_x: tuple[int, int]
    depot_row: int
    bands: tuple[tuple[str, int, int], ...]
    band_terrains: tuple[tuple[int, ...], ...]
    keel_rows: tuple[tuple[int, ...], ...]
    heat_bands: tuple[tuple[int, int, int], ...]
    tier_value: tuple[tuple[int, ...], ...]
    tier_price: tuple[tuple[int, ...], ...]
    bit_price: tuple[int, int, int, int]
    item_price: tuple[int, int, int, int]
    item_max: tuple[int, int, int, int]
    start_fuel: int
    start_hull: int
    start_credits: int
    budgets: tuple[tuple[int, int], tuple[int, int]]

    def __post_init__(self) -> None:
        if len(self.bands) != len(self.band_terrains) or not isinstance(self.band_terrains, tuple):
            raise ValueError("band_terrains must align with bands")
        for codes in self.band_terrains:
            if (not codes or any(type(code) is not int or not 2 <= code <= 7 for code in codes)
                    or codes != tuple(sorted(set(codes)))):
                raise ValueError("expected increasing natural terrain codes")


@dataclass(frozen=True, slots=True)
class Config:
    rules_version: str = "dh-0.2.1"
    profile: str = "default"
    variant: Variant = "fog"
    mode: Mode = "haul"
    tick_budget: int = 3000
    call_cap: int = 400
    obs_format: ObsFormat = "ascii_json"
    view_radius: int = 5
    action_set: ActionSet = "macro"


@dataclass(frozen=True, slots=True)
class Rig:
    x: int
    y: int
    fuel: int
    hull: int
    credits: int
    cargo: tuple[int, ...]
    tiers: tuple[int, ...]
    bits_owned: int
    bit_active: int
    items: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Knowledge:
    terrain_k: "np.ndarray"
    ore_k: "np.ndarray"
    hz_pos: "np.ndarray"
    hz_tot: "np.ndarray"
    price_lo: tuple[int, ...]
    price_hi: tuple[int, ...]
    burn_lo: tuple[int, ...]
    burn_hi: tuple[int, ...]
    dmg_seen: tuple[int, int]
    heat_rate_seen: int

    def __post_init__(self) -> None:
        for array in (self.terrain_k, self.ore_k, self.hz_pos, self.hz_tot):
            array.flags.writeable = False


@dataclass(frozen=True, slots=True)
class KnowledgeView:
    profile: str
    width: int
    height: int
    variant: Variant
    mode: Mode
    know: Knowledge
    rig: Rig
    tick: int
    tick_budget: int
    calls: int
    call_cap: int
    sold_surface: tuple[int, ...]
    outcome: Outcome


@dataclass(frozen=True, slots=True)
class KnowledgeView03(KnowledgeView):
    """dh-0.3: the public view plus the recall uses so far (status.recalls_used; one use per game).

    A subclass, so that the frozen dh-0.2.1 KnowledgeView and its records stay unchanged.
    """
    recalls_used: int = 0


class UnsolvableSeed(Exception):
    pass


class SchemaError(Exception):
    def __init__(self, path: str, message: str):
        self.path = path
        self.message = message
        super().__init__(f"{path or '/'}: {message}")


OreGlyph = Literal["h", "c", "t", "a", "q", "n"]
BurnGlyph = Literal[":", "=", "#", "%", "^", "&"]
WirePos = list[int]
IntInterval = list[int]
ViewTile = list[int | str | None]


class ConfigOverrides(TypedDict, total=False):
    rules_version: str
    profile: str
    tick_budget: int
    call_cap: int
    obs_format: ObsFormat
    view_radius: int
    action_set: ActionSet


class RouteOptions(TypedDict, total=False):
    confirm: bool
    objective: Objective
    avoid_flagged: bool


class MoveTo(RouteOptions):
    type: Literal["move_to"]
    x: int
    y: int


class ReturnToBase(RouteOptions):
    type: Literal["return_to_base"]


class Commit(TypedDict):
    type: Literal["move_to", "return_to_base"]
    plan_id: str
    confirm: Literal[True]


class Moves(TypedDict):
    type: Literal["moves"]
    seq: str


class Scan(TypedDict):
    type: Literal["scan"]


class Sell(TypedDict):
    type: Literal["sell"]
    items: NotRequired[dict[OreGlyph, int]]


class BuyUpgrade(TypedDict):
    type: Literal["buy"]
    item: Line | Literal["comb", "punch", "auger"]


class BuySupply(TypedDict):
    type: Literal["buy"]
    item: Item | Service
    qty: NotRequired[int]


class UseCharge(TypedDict):
    type: Literal["use"]
    item: Literal["charge"]
    dir: Direction


class UseSupply(TypedDict):
    type: Literal["use"]
    item: Literal["fuel_cell", "repair_kit", "recall"]


class Jettison(TypedDict):
    type: Literal["jettison"]
    items: dict[OreGlyph, int]


class EndRun(TypedDict):
    type: Literal["end_run"]


class SwitchBit(TypedDict):
    type: Literal["switch_bit"]
    bit: Bit


Action = MoveTo | ReturnToBase | Commit | Moves | Scan | Sell | BuyUpgrade | BuySupply | UseCharge | UseSupply | Jettison | EndRun | SwitchBit


class Bounds(TypedDict):
    lo: int
    hi: int


class FuelBounds(Bounds):
    mid: int


class PlanEstimate(TypedDict):
    target: WirePos
    steps: int
    seq: str
    est_ticks: Bounds
    est_fuel: FuelBounds
    est_heat_dmg: Bounds
    unknown_tiles: int
    flagged_tiles: int
    ore_on_path: dict[OreGlyph, int]
    mass_after: int
    warnings: list[Warning]


class Preview(PlanEstimate):
    ok: Literal[True]
    kind: Literal["preview"]
    plan_id: str
    end: NotRequired["EndEvent"]
    cargo_lost: NotRequired[dict[OreGlyph, int]]


class ActionDelta(TypedDict):
    ticks: int
    fuel: int
    hull: int
    credits: int
    cargo: dict[OreGlyph, int]
    pos: list[WirePos]


class Assay(TypedDict):
    price: dict[OreGlyph, IntInterval]
    burn: dict[BurnGlyph, IntInterval]


class Learned(TypedDict, total=False):
    price: dict[OreGlyph, int]
    burn: dict[BurnGlyph, int]
    dmg: dict[str, int]
    heat_rate: int
    assay: Assay


class SaleLine(TypedDict):
    ore: OreGlyph
    units: int
    unit_prices: list[int]
    credits: int


class ScanResult(TypedDict):
    tiles_read: int
    positive: int
    revealed: int
    assay: Assay


class AtPosition(TypedDict):
    pos: WirePos


class MovementEvent(AtPosition):
    ticks: int
    fuel: int


class MoveEvent(MovementEvent):
    e: Literal["move"]


class DigEvent(MovementEvent):
    e: Literal["dig"]
    terrain: str
    burn: int


class PickupEvent(AtPosition):
    e: Literal["pickup"]
    ore: OreGlyph
    mass: int


class GasEvent(AtPosition):
    e: Literal["gas"]
    raw_dmg: int
    dmg: int


class CaveEvent(AtPosition):
    e: Literal["cave"]
    raw_dmg: int
    dmg: int
    rubble: list[list[int]]


class FallEvent(AtPosition):
    e: Literal["fall"]
    dmg: int


class HeatEvent(TypedDict):
    e: Literal["heat"]
    y: int
    ticks: int
    raw_rate: int
    dmg: int


class ScanEvent(TypedDict):
    e: Literal["scan"]
    tiles_read: int
    positive: int
    revealed: int


class SellEvent(TypedDict):
    e: Literal["sell"]
    market: Literal["surface", "depot"]
    lines: list[SaleLine]
    credits: int


class BuyEvent(TypedDict):
    e: Literal["buy"]
    item: Line | Literal["comb", "punch", "auger"] | Item | Service
    qty: int
    cost: int
    tier: int | None


class SwitchBitEvent(TypedDict):
    e: Literal["switch_bit"]
    bit: Bit


class UseEvent(TypedDict):
    e: Literal["use"]
    item: Item
    dir: Direction | None
    gained: int
    wasted: int
    cleared: int
    ore_destroyed: dict[OreGlyph, int]


class JettisonEvent(TypedDict):
    e: Literal["jettison"]
    items: dict[OreGlyph, int]


class ArriveEvent(AtPosition):
    e: Literal["arrive"]


class EndEvent(TypedDict):
    e: Literal["end"]
    outcome: Literal["arrived", "destroyed", "stranded", "timeout", "call_cap", "abandoned", "invalid_streak"]


class MoreEvent(TypedDict):
    e: Literal["more"]
    count: int


Event = (MoveEvent | DigEvent | PickupEvent | GasEvent | CaveEvent | FallEvent | HeatEvent |
         ScanEvent | SellEvent | BuyEvent | SwitchBitEvent | UseEvent | JettisonEvent | ArriveEvent | EndEvent)


class Receipt(TypedDict):
    ok: bool
    kind: Literal["result"]
    action: ActionType | None
    executed: int
    interrupted: Interrupt | None
    d: ActionDelta
    learned: Learned
    revealed_tiles: int
    error: Error | None


class ReceiptFull(Receipt):
    events: list[Event]


class ReceiptPublic(Receipt):
    events: list[Event | MoreEvent]


ReplyFull = Preview | ReceiptFull
ReplyPublic = Preview | ReceiptPublic


class BitStatus(TypedDict):
    owned: list[Bit]
    active: Bit


class DamageSeen(TypedDict):
    gas: int | None
    cave: int | None


class Status(TypedDict):
    tick: int
    tick_budget: int
    calls_used: int
    call_cap: int
    pos: WirePos
    depth: int
    at_base: bool
    outcome: Outcome
    fuel: int
    fuel_cap: int
    hull: int
    hull_cap: int
    armour_pct: int
    cargo: dict[OreGlyph, int]
    cargo_mass: int
    cargo_cap: int
    credits: int
    tiers: dict[Line, int]
    bits: BitStatus
    items: dict[Item, int]
    prices: dict[OreGlyph, IntInterval]
    burn: dict[BurnGlyph, IntInterval]
    sold_surface: dict[OreGlyph, int]
    surface_market_pct: dict[OreGlyph, int]
    damage_seen: DamageSeen
    heat_rate_seen: int | None
    recalls_used: NotRequired[int]      # dh-0.3 only


class ObservationFields(TypedDict):
    schema: Literal["deephaul.obs/0.2"]
    profile: str
    mode: Mode
    variant: Variant
    status: Status
    last_receipt: ReplyPublic | None
    known_terrain: list[str]
    ores: list[list[int | str]]
    hz: list[list[int]]
    scan_tot: dict[str, list[int]]


class AsciiObservation(ObservationFields):
    view: str


class JsonObservation(ObservationFields):
    view_tiles: list[ViewTile]


Obs = AsciiObservation | JsonObservation


class ParsedOutput(TypedDict):
    action: Action | None
    notes: str | None
    valid: bool
    error: str | None


Tokens = TypedDict("Tokens", {"in": int | None, "out": int | None,
                            "cached_in": int | None, "reasoning": int | None})


class CliAttempt(TypedDict):
    invocation_id: int
    attempt: int
    started_utc: str | None
    model_reported: str | None
    user_sha: str | None
    outcome: Literal["ok", "crash", "timeout", "transport", "acceptance", "refusal",
                     "tool_attempt", "model_changed", "quota", "interrupted"]
    error: str | None
    exit_code: int | None
    stdout_sha: str | None
    tokens: Tokens | None
    latency_ms: int | None
    reservation: Literal["action", "probe", "shared", "preflight"]


class QuotaWindow(TypedDict):
    used_pct: float
    reset_utc: str | None


class Quota(TypedDict):
    five_hour: QuotaWindow | None
    seven_day: QuotaWindow | None


class RunnerFailure(TypedDict):
    error: Literal["timeout", "crash", "exception", "bad_json"]
    raw: str | None
    bytes_sha: str | None


class CliProvenance(TypedDict):
    runner: None
    raw: str
    stdout_sha: str
    valid: bool
    notes_sha: str
    system_sha: str
    user_sha: str
    prompt_bytes: int
    effort: str
    exit_code: int
    tool_attempts: Literal[0]
    overhead_tokens: int | None
    quota: Quota | None
    cred_rewritten: bool
    tokens: Tokens | None
    usage_missing: bool
    latency_ms: int
    retries: int
    model_reported: str
    attempts: list[CliAttempt]


class SyntheticProvenance(TypedDict):
    raw: str
    valid: bool
    runner: RunnerFailure | None
    stdout_sha: None
    notes_sha: None
    system_sha: None
    user_sha: None
    prompt_bytes: None
    effort: None
    exit_code: None
    tool_attempts: None
    overhead_tokens: None
    quota: None
    cred_rewritten: Literal[False]
    tokens: None
    usage_missing: Literal[False]
    latency_ms: None
    retries: Literal[0]
    model_reported: None
    attempts: list[CliAttempt]


CallProvenance = CliProvenance | SyntheticProvenance


class ProbePayload(TypedDict):
    schema: Literal["deephaul.probe/0.2"]
    seq: str
    questions: list[Question]


class ProbeAnswer(TypedDict):
    fuel_to_surface: float
    p_hazard: float
    hold_value: float


class RecordedProbeAnswer(TypedDict):
    fuel_to_surface: int | float | Decimal | None
    p_hazard: int | float | Decimal | None
    hold_value: int | float | Decimal | None


class ProbeScores(TypedDict):
    fuel_rel_err: float | None
    brier: float
    log_loss: float
    value_rel_err: float
    malformed: list[Question]


Track = Literal["step", "controller"]


class ProbeTruth(TypedDict):
    fuel_to_surface: int | None
    fuel_reason: Literal["no_route", "bound"] | None
    hazard_on_path: Literal[0, 1]
    hold_value: int


class CurvePoint(TypedDict):
    cpu_s: float
    work_units: int
    haul: int
    arrival_tick: int | None


class Incumbent(TypedDict):
    actions: list[Action]
    world_hash: str
    config_hash: str
    initial_state_hash: str
    source_log_hash: str


class PlanSummary(TypedDict):
    objective: Mode
    arrived: bool
    outcome: Outcome
    haul: int
    arrival_tick: int | None
    calls: int
    initial_state_hash: str
    config_hash: str
    code_hash: str
    world_hash: str
    cpu_model: str
    schedule: str
    checkpoint_parent_sha: str | None
    cpu_s: float
    work_units: int
    search_seed: int
    checkpoint_id: str | None
    curve: list[CurvePoint]


class PlanResult(PlanSummary):
    actions: list[Action]


class Divergence(TypedDict):
    i: int
    field: str


class Report(TypedDict):
    status: Literal["valid_final", "valid_missing", "invalid"]
    ok: bool
    log: str
    first_divergence: Divergence | None
    checks: int


class BoundStart(TypedDict):
    y: int
    credits: int
    cargo: list[int]
    sold_surface: list[int]
    hold_tier: int
    shield_tier: int


class Replay(TypedDict):
    job_id: str
    log: str
    final_hash: str
    initial_state_hash: str
    config_hash: str


class ProbeRecord(TypedDict):
    i: int
    tick: int
    seq: str
    payload: ProbePayload
    user_sha: str | None
    raw: str | None
    answers: RecordedProbeAnswer | None
    prior_forecast: RecordedProbeAnswer
    expert_forecast: RecordedProbeAnswer
    scores: ProbeScores
    truth: ProbeTruth
    tokens: Tokens | None
    attempts: list[CliAttempt]


class ProbeOps(Protocol):
    def due(self, previous_tick: int, new_tick: int, calls: int, running: bool, track: Track) -> bool: ...
    def choose_seq(self, obs: Obs) -> str: ...
    def build_payload(self, seq: str) -> ProbePayload: ...
    def parse_answer(self, raw: str | None) -> RecordedProbeAnswer | None: ...
    def score(self, answers: RecordedProbeAnswer | None, truth: ProbeTruth) -> ProbeScores: ...


class OrdinaryGrant(TypedDict):
    kind: Literal["ordinary"]


class RandomGrant(TypedDict):
    kind: Literal["random"]
    rollout: int


class DiagnosticGrant(TypedDict):
    kind: Literal["diagnostic"]
    bundle_sha: str
    projection: Literal["rules", "rules+hazards", "map", "singleton"]


GrantSpec = OrdinaryGrant | RandomGrant | DiagnosticGrant
JobPurpose = Literal["policy", "qualification", "planner", "planner_replay", "tiny", "a1",
                     "a4", "acceptance", "tuning", "diagnostic", "preflight", "stage_b"]


class JobRow(TypedDict):
    job_id: str
    phase: int
    agent: dict
    agent_tag: str
    seed_ref: str
    seed_commitment: str
    config: dict
    rollout: int | None
    grant: GrantSpec
    launcher_key: str | None
    canary_run_id: str | None
    purpose: JobPurpose
    replay_of: str | None


class JobRegistry(TypedDict):
    schema: Literal["deephaul.job_registry/0.2"]
    run_id: str
    phase: int
    parent_sha: str | None
    prereg_sha: str | None
    rows: list[JobRow]
