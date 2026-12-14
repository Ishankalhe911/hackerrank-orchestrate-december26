"""Strict Pydantic v2 schemas and compact CSV serialization for output.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

StatusType = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
ObjectiveType = Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]


def _compact_json(data: list[dict[str, Any]]) -> str:
    """Serialize a list of dicts to compact single-line JSON."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


class ScopeRef(BaseModel):
    """Reference to a delivery scope."""

    model_config = ConfigDict(extra="forbid")

    scope_id: str = Field(..., min_length=1)


class AllocationItem(BaseModel):
    """One funded placement allocation in USD."""

    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str = Field(..., min_length=1)
    scope: ScopeRef
    allocation_usd: int = Field(..., gt=0)

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
            "allocation_usd": self.allocation_usd,
        }


class PrimaryMetric(BaseModel):
    """Primary optimization metric for an (ad_variant_id, scope_id) decision row."""

    model_config = ConfigDict(extra="forbid")

    name: ObjectiveType
    value: float | int | None
    unit: Literal["USD", "count"]
    status: StatusType
    projected_outcomes: int | None = None

    def to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "status": self.status,
        }
        if self.projected_outcomes is not None:
            out["projected_outcomes"] = self.projected_outcomes
        return out


class SecondaryMetric(BaseModel):
    """Secondary guardrail metric with operator, limit, and pass/fail check."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    value: float | None
    unit: Literal["percent"] = "percent"
    status: StatusType
    operator: Literal["<=", ">=", "<", ">", "=="]
    limit: float | int
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None
    best_case_rate: float | None = None
    worst_case_rate: float | None = None
    max_additional_failures_tolerable: int | None = None

    def to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "status": self.status,
            "operator": self.operator,
            "limit": self.limit,
            "meets_limit": self.meets_limit,
        }
        for opt in (
            "numerator",
            "denominator",
            "best_case_rate",
            "worst_case_rate",
            "max_additional_failures_tolerable",
        ):
            val = getattr(self, opt)
            if val is not None:
                out[opt] = val
        return out


class DecisionMetricItem(BaseModel):
    """Primary and secondary metrics supporting one eligible (ad, scope) option."""

    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str = Field(..., min_length=1)
    scope: ScopeRef
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric

    def to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
        }
        if self.spend_usd is not None:
            out["spend_usd"] = self.spend_usd
        if self.qualifying_outcomes is not None:
            out["qualifying_outcomes"] = self.qualifying_outcomes
        out["primary"] = self.primary.to_compact_dict()
        out["secondary"] = self.secondary.to_compact_dict()
        return out


class CreativeRecommendationItem(BaseModel):
    """Actionable creative edit, preservation, or new creative brief."""

    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str | None = None
    element: str = Field(..., min_length=1)
    proposed_change: str = Field(..., min_length=1)
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None

    def to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "element": self.element,
            "proposed_change": self.proposed_change,
        }
        for opt in ("reference", "reason", "source_id"):
            val = getattr(self, opt)
            if val is not None:
                out[opt] = val
        return out


class ComparisonItem(BaseModel):
    """Analyzed historical A/B test or proposed future comparison design."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    @model_validator(mode="after")
    def _validate_status_fields(self) -> ComparisonItem:
        if self.status == "analyzed" and not self.comparison_id:
            raise ValueError("Analyzed comparison must set comparison_id.")
        if self.status == "analyzed" and not self.finding:
            raise ValueError("Analyzed comparison must include finding.")
        if self.status == "proposed" and self.comparison_id is not None:
            raise ValueError("Proposed comparison must set comparison_id to null.")
        if self.status == "proposed" and not self.decision_rule:
            raise ValueError("Proposed comparison must include decision_rule.")
        return self

    def to_compact_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": self.arms,
            "varied": self.varied,
            "held_fixed": self.held_fixed,
        }
        for opt in (
            "finding",
            "decision_rule",
            "estimated_cost_usd",
            "available_for_test_usd",
            "fits_budget",
            "fits_deadline",
        ):
            val = getattr(self, opt)
            if val is not None:
                out[opt] = val
        return out


class EvidenceRefItem(BaseModel):
    """Citation linking a source record ID to the claim it supports."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=1)
    detail: str = Field(..., min_length=1)

    def to_compact_dict(self) -> dict[str, Any]:
        return {"source_id": self.source_id, "detail": self.detail}


class CampaignPlan(BaseModel):
    """Complete 8-column output record for one marketing request."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(..., min_length=1)
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: int = Field(..., ge=0)
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(
        default_factory=list
    )
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)

    def to_csv_row(self) -> dict[str, str]:
        """Serialize plan into exact output.csv column strings with compact JSON."""
        clean_rationale = " ".join(self.rationale.splitlines()).strip()
        return {
            "case_id": self.case_id,
            "allocations_json": _compact_json(
                [item.to_compact_dict() for item in self.allocations_json]
            ),
            "unallocated_budget_usd": str(self.unallocated_budget_usd),
            "decision_metrics_json": _compact_json(
                [item.to_compact_dict() for item in self.decision_metrics_json]
            ),
            "creative_recommendations_json": _compact_json(
                [item.to_compact_dict() for item in self.creative_recommendations_json]
            ),
            "comparisons_json": _compact_json(
                [item.to_compact_dict() for item in self.comparisons_json]
            ),
            "evidence_refs_json": _compact_json(
                [item.to_compact_dict() for item in self.evidence_refs_json]
            ),
            "rationale": clean_rationale,
        }


def write_plans_csv(plans: list[CampaignPlan], output_path: Path) -> None:
    """Write CampaignPlan rows to CSV using UTF-8 and LF line endings."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for plan in plans:
            writer.writerow(plan.to_csv_row())
