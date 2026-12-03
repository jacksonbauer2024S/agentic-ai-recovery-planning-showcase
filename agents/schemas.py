"""Pydantic schemas for everything the modeler reads or writes (mitigation 11: structured outputs).

HOW TO READ THIS FILE
  What the LLM must return
    ParseReply        step 3 of the sequence: the disruption read from the user's words, with the exact quote
                      behind every filled field, the IDs it resolved, and questions for anything missing
    DraftReply        step 7: function replacements for optimization_engine.py / world.py (+ optional new rows)
  What the modeler hands to the orchestrator
    ParseResult       ParseReply after deterministic checks (unknown IDs and unquoted values become questions)
    ModelerResult     the draft folder, check report, diff and status; `skeptic_packet()` is exactly what the
                      skeptic may see (no modeler reasoning: mitigation 3)
  DisruptionTemplate  template.json as the twin reads it (twin/models.py TEMPLATE_REQUIRED)
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------------------------------------------
# template.json
# ---------------------------------------------------------------------------------------------------------------


class DisruptionDetails(BaseModel):
    """Free-form in the twin; these keys follow the demonstration scenarios so the interpreter can read them."""
    model_config = ConfigDict(extra="allow")
    disruption_type: Optional[str] = None       # capacity_loss, outage, lane_closure, shipping_delay, demand_change,
                                                # price_change, stock_loss, sourcing_rule, new_supplier, other
    supplier_id: Optional[str] = None
    product_id: Optional[str] = None            # None = all products of the supplier
    warehouse_id: Optional[str] = None
    impact_pct: Optional[float] = None          # e.g. 50 for "loses half its capacity"
    location: Optional[str] = None


class DisruptionTemplate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    disruption_name: str
    description: str
    start_period: int
    end_period: int
    known_from_period: Optional[int] = None
    details: DisruptionDetails = Field(default_factory=DisruptionDetails)

    def to_json_dict(self) -> dict:
        d = self.model_dump()
        d["details"] = {k: v for k, v in self.details.model_dump().items()}
        return d


# ---------------------------------------------------------------------------------------------------------------
# Parse step (sequence steps 2-3)
# ---------------------------------------------------------------------------------------------------------------

TEMPLATE_FIELDS = ("disruption_name", "description", "start_period", "end_period", "known_from_period",
                   "disruption_type", "supplier_id", "product_id", "warehouse_id", "impact_pct", "location")


class ResolvedEntity(BaseModel):
    mention: str                                # the user's words, e.g. "our supplier in Taiwan"
    kind: Literal["supplier", "product", "warehouse"]
    id: str                                     # dataset ID, e.g. "S2"
    evidence: str = ""                          # the dataset row that matches, e.g. "suppliers.csv: S2 ... Taiwan"


class ParseReply(BaseModel):
    """What the LLM returns when it reads a disruption report. Unknown values stay null, never guessed."""
    model_config = ConfigDict(extra="ignore")
    fields: dict[str, Any] = Field(default_factory=dict)        # TEMPLATE_FIELDS -> value or null
    quotes: dict[str, str] = Field(default_factory=dict)        # field -> exact words of the user that give it
    entities: list[ResolvedEntity] = Field(default_factory=list)
    candidates: dict[str, list[str]] = Field(default_factory=dict)  # ambiguous mention -> possible IDs
    missing: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("fields")
    @classmethod
    def _known_fields(cls, v: dict) -> dict:
        return {k: val for k, val in v.items() if k in TEMPLATE_FIELDS}


class ParseResult(BaseModel):
    """Handed to the orchestrator, which shows `confirmation_text` (or `questions`) to the user."""
    status: Literal["needs_clarification", "ready_for_confirmation"]
    template: dict                              # draft template.json; may hold nulls while clarifying
    questions: list[str]
    assumptions: list[str]                      # things the user must explicitly confirm
    entities: list[ResolvedEntity]
    findings: list[str]                         # what the deterministic checks changed in the LLM's reading
    confirmation_text: str                      # plain-language summary for the approval pop-up
    model: str = ""


# ---------------------------------------------------------------------------------------------------------------
# Draft step (sequence step 7)
# ---------------------------------------------------------------------------------------------------------------


class FunctionEdit(BaseModel):
    file: Literal["optimization_engine.py", "world.py"]
    function: str
    code: str                                   # one complete top-level `def`, same name and parameters as base
    implements: str = ""                        # the template line it implements


class DataRow(BaseModel):
    """A new row for the scenario's data/ copy (new supplier, offer or lane only)."""
    table: Literal["suppliers.csv", "supplier_products.csv", "lanes.csv"]
    row: dict[str, Any]


class DraftReply(BaseModel):
    model_config = ConfigDict(extra="ignore")
    edits: list[FunctionEdit] = Field(default_factory=list)
    data_rows: list[DataRow] = Field(default_factory=list)
    cannot_express: Optional[str] = None        # set when the disruption needs a base-model change
    notes: str = ""                             # the modeler's own reasoning: logged, never shown to the skeptic


class Attempt(BaseModel):
    number: int
    edits: list[FunctionEdit]
    data_rows: list[DataRow] = Field(default_factory=list)
    guard_errors: list[str] = Field(default_factory=list)   # rejected before the twin's check ran
    check_errors: list[str] = Field(default_factory=list)
    check_warnings: list[str] = Field(default_factory=list)
    ok: bool = False


class ModelerResult(BaseModel):
    status: Literal["ready_for_review", "check_failed", "infeasible", "cannot_express", "llm_unavailable",
                    "environment_error"]
    dataset: str
    template: dict
    draft_folder: str                           # scenario folder of the last attempt (work/, not committed)
    check_report: dict = Field(default_factory=dict)
    diff: str = ""                              # unified diff of the two model files against the base copies
    findings: list[str] = Field(default_factory=list)       # guard findings for the skeptic (e.g. scope)
    attempts: list[Attempt] = Field(default_factory=list)
    round: int = 1
    model: str = ""
    message: str = ""                           # plain-language status for the orchestrator / user

    def skeptic_packet(self) -> dict:
        """Everything the skeptic is allowed to see: template, diff, the check's facts. No modeler reasoning."""
        rep = self.check_report or {}
        return {"template": self.template, "dataset": self.dataset, "diff": self.diff,
                "check": {k: rep.get(k) for k in ("ok", "errors", "warnings", "changes", "test_run")},
                "guard_findings": self.findings, "draft_folder": self.draft_folder}


# ---------------------------------------------------------------------------------------------------------------
# Skeptic review (sequence step 8-10)
# ---------------------------------------------------------------------------------------------------------------


class SkepticObjection(BaseModel):
    """One reason to reject (blocking) or a risk worth recording (advisory)."""
    model_config = ConfigDict(extra="ignore")
    severity: Literal["blocking", "advisory"] = "blocking"
    category: Literal["template_mismatch", "relaxation", "wrong_side", "mechanics_change", "check_warning",
                      "incomplete_edit", "other"] = "other"
    message: str
    evidence_refs: list[str] = Field(default_factory=list)   # ids from the numbered facts in the prompt
    suggested_fix: str = ""


class WarningJudgment(BaseModel):
    """The skeptic must judge every deterministic-check warning (W1, W2, ...)."""
    model_config = ConfigDict(extra="ignore")
    id: str
    judgment: Literal["intended", "unintended", "unclear"]
    reason: str = ""


class SkepticVerdict(BaseModel):
    """The LLM's structured review. Objections with severity=blocking always mean reject."""
    model_config = ConfigDict(extra="ignore")
    verdict: Literal["approve", "reject"]
    summary: str
    objections: list[SkepticObjection] = Field(default_factory=list)
    warning_judgments: list[WarningJudgment] = Field(default_factory=list)
    changed_items_reviewed: list[str] = Field(default_factory=list)
    residual_risks: list[str] = Field(default_factory=list)


class SkepticResult(BaseModel):
    """What the orchestrator stores next to the modeler result (round_N.skeptic.json)."""
    status: Literal["approved", "rejected", "invalid", "llm_unavailable"]
    verdict: Optional[SkepticVerdict] = None
    model: str = ""
    message: str = ""
    reviewed_files: dict[str, str] = Field(default_factory=dict)   # path -> sha256
    rounds: int = 1

    def blocking(self) -> list[str]:
        if self.verdict is None:
            return []
        return [o.message for o in self.verdict.objections if o.severity == "blocking"]

    def advisory(self) -> list[str]:
        if self.verdict is None:
            return []
        return [o.message for o in self.verdict.objections if o.severity == "advisory"]


class ReviewStep(BaseModel):
    """One modeler draft plus the skeptic's verdict on it."""
    round: int
    result: ModelerResult
    skeptic: SkepticResult


class ReviewResult(BaseModel):
    """The deterministic review loop's final outcome and the full audit trail."""
    status: Literal["approved", "rejected", "check_failed", "infeasible", "cannot_express", "llm_unavailable",
                    "environment_error", "invalid"]
    result: ModelerResult
    skeptic: Optional[SkepticResult] = None
    history: list[ReviewStep] = Field(default_factory=list)
    message: str = ""

    def open_objections(self) -> list[str]:
        return self.skeptic.blocking() if self.skeptic else []


# ---------------------------------------------------------------------------------------------------------------
# Interpreter (sequence step 7 and follow-up questions)
# ---------------------------------------------------------------------------------------------------------------


class InterpreterClaim(BaseModel):
    """One plain-language statement plus the evidence ids and named metrics it is based on."""
    model_config = ConfigDict(extra="ignore")
    text: str
    evidence_refs: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)      # required when the claim contains numbers


class InterpreterReply(BaseModel):
    """What the interpreter LLM returns; every claim must cite ids from the supplied fact sheet."""
    model_config = ConfigDict(extra="ignore")
    headline: str = ""
    claims: list[InterpreterClaim] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    needs_modeler: Optional[str] = None         # set when the question asks for a new plan or a change


class InterpretationResult(BaseModel):
    """A validated explanation or answer. `fallback` marks the deterministic summary used when the LLM fails."""
    status: Literal["ok", "invalid", "llm_unavailable", "needs_modeler"]
    dataset: str = ""
    question: str = ""
    headline: str = ""
    claims: list[InterpreterClaim] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    evidence: dict[str, str] = Field(default_factory=dict)     # cited id -> fact text
    model: str = ""
    message: str = ""
    fallback: bool = False
    run_sha256: str = ""                            # fingerprint of the explained results file
    fact_version: str = ""                          # fact-sheet version (cache invalidation)
    saved_path: str = ""                            # where work/interpretations/ holds this result
