from __future__ import annotations

from typing import Any

import numpy as np

from neraium_intelligence import (
    ConfidenceDimension,
    ConfidenceLevel,
    DataQuality,
    EvidenceItem,
    EvidencePackage,
    EvidencePackageAssembler,
    HistoricalComparison,
    Limitation,
    MemoryMatch,
    PackageProvenance,
    Unknown,
    assess_evidence_support,
)

from .features import FEATURE_VERSION
from .memory import MEMORY_ALGORITHM_VERSION
from .models import MarketBehavioralState


EVIDENCE_ANALYSIS_VERSION = "neraium-market-evidence-v1"


class MarketEvidencePackageFactory:
    def __init__(self) -> None:
        self.assembler = EvidencePackageAssembler()

    def build(
        self,
        *,
        state: MarketBehavioralState,
        matches: list[MemoryMatch],
        outcomes: list[dict[str, Any]],
        dataset_id: str,
    ) -> EvidencePackage:
        completeness = sum(value is not None for value in state.memory_features.values()) / max(
            len(state.memory_features), 1
        )
        supporting = self._supporting_evidence(state, matches, completeness)
        contradicting = self._contradicting_evidence(state)
        historical = [
            self._comparison(match, outcomes[index] if index < len(outcomes) else {})
            for index, match in enumerate(matches)
        ]
        evidence_refs = ["ev-historical-memory"] if matches else []
        retrieval_support = assess_evidence_support(
            comparable_count=len(matches),
            similarities=[float(match.similarity) for match in matches if match.similarity is not None],
            data_completeness=completeness,
            contradiction_count=len(contradicting),
            evidence_refs=evidence_refs,
        )
        quality_issues = list(state.data_quality_issues)
        quality_level = ConfidenceLevel.low if quality_issues else (
            ConfidenceLevel.high if completeness >= 0.9 else ConfidenceLevel.medium if completeness >= 0.75 else ConfidenceLevel.low
        )
        confidence = {
            "historical_retrieval_support": retrieval_support,
            "data_quality_support": ConfidenceDimension(
                level=quality_level,
                score=round(completeness, 6),
                reason=(
                    "Stored market-data quality limitations are present; feature completeness does not override missing or questionable source observations."
                    if quality_issues
                    else "Completeness measures availability of configured state dimensions; it does not validate market truth or future direction."
                ),
                method="configured_feature_completeness_v1",
                evidence_refs=["ev-data-quality"],
            ),
            "outcome_direction": ConfidenceDimension(
                level=ConfidenceLevel.unknown,
                score=None,
                reason="Neraium does not convert historical outcome observations into a directional forecast.",
                method="not_calculated_by_design",
                evidence_refs=[],
            ),
        }
        limitations = [
            Limitation(
                category="historical_similarity_non_causal",
                description="Similar market states do not establish cause, recurrence, or future direction.",
                evidence_refs=["ev-historical-memory"] if matches else [],
            ),
            Limitation(
                category="catalyst_context_unavailable",
                description="News, earnings, economic events, and other catalysts are not included in V1.",
                evidence_refs=[],
            ),
        ]
        if state.source_is_synthetic:
            limitations.append(
                Limitation(
                    category="synthetic_demonstration_data",
                    description="This package uses deterministic synthetic bars, not actual market history.",
                    evidence_refs=["ev-data-quality"],
                )
            )
        if not matches:
            limitations.append(
                Limitation(
                    category="insufficient_historical_evidence",
                    description="No prior completed session supplied enough comparable state dimensions.",
                    evidence_refs=[],
                )
            )
        important_differences = _important_differences(matches)
        unknowns = [
            Unknown(
                question="Will the current behavior persist?",
                reason="Persistence beyond the current replay timestamp has not occurred yet and is not inferred from matches.",
            ),
            Unknown(
                question="Is an unobserved catalyst driving the behavior?",
                reason="V1 has no news, earnings, options, order-flow, or economic-calendar feed.",
            ),
        ]
        return self.assembler.assemble(
            domain="intraday_financial_markets",
            subject=state.symbol,
            observed_at=state.timestamp,
            title=f"{state.symbol} — Historical Behavior Comparison",
            observed_behavior=state.observed_behavior,
            persistence=state.persistence.model_dump(mode="json"),
            current_context={
                "time_of_day": state.time_of_day,
                "minutes_since_open": state.minutes_since_open,
                "relative_strength": state.relative_strength.model_dump(mode="json"),
                "gap": state.gap_context.model_dump(mode="json"),
                "volatility": state.volatility.model_dump(mode="json"),
                "relationship_changes": state.relationship_changes,
            },
            supporting_evidence=supporting,
            contradicting_evidence=contradicting,
            historical_comparisons=historical,
            confidence=confidence,
            important_differences=important_differences,
            data_quality=DataQuality(
                status="limited" if quality_issues else "usable",
                completeness=round(completeness, 6),
                issues=quality_issues,
                is_synthetic=state.source_is_synthetic,
                source=dataset_id,
            ),
            limitations=limitations,
            unknowns=unknowns,
            provenance=PackageProvenance(
                analysis_version=EVIDENCE_ANALYSIS_VERSION,
                algorithm_version=f"{FEATURE_VERSION}+{MEMORY_ALGORITHM_VERSION}",
                source_dataset_ids=[dataset_id],
                generated_at=state.timestamp,
                replay_as_of=state.timestamp,
            ),
        )

    @staticmethod
    def _supporting_evidence(
        state: MarketBehavioralState,
        matches: list[MemoryMatch],
        completeness: float,
    ) -> list[EvidenceItem]:
        return [
            EvidenceItem(
                id="ev-price-vwap",
                kind="market_observation",
                label="Price and VWAP relationship",
                summary=f"Price was {state.price.vwap_relationship} VWAP at the observed timestamp.",
                value={
                    "close": state.price.close,
                    "vwap": state.price.vwap,
                    "distance": state.price.distance_from_vwap,
                },
                unit="ratio",
                observed_at=state.timestamp,
                source="causal intraday feature engine",
            ),
            EvidenceItem(
                id="ev-volume",
                kind="market_observation",
                label="Volume behavior",
                summary=f"Relative volume condition was {state.volume.condition}.",
                value=state.volume.model_dump(mode="json"),
                observed_at=state.timestamp,
                source="causal intraday feature engine",
            ),
            EvidenceItem(
                id="ev-market-context",
                kind="context_observation",
                label="Broader-market context",
                summary="SPY, QQQ, and available sector-relative behavior at the same timestamp.",
                value=state.relative_strength.model_dump(mode="json"),
                observed_at=state.timestamp,
                source="synchronized context instruments",
            ),
            EvidenceItem(
                id="ev-persistence",
                kind="persistence_observation",
                label="Recent persistence",
                summary=state.persistence.description,
                value=state.persistence.model_dump(mode="json"),
                observed_at=state.timestamp,
                source="causal rolling feature engine",
            ),
            EvidenceItem(
                id="ev-historical-memory",
                kind="historical_comparison",
                label="Comparable historical states",
                summary=f"{len(matches)} temporally eligible, prior-session matches were retrieved.",
                value={
                    "count": len(matches),
                    "similarities": [match.similarity for match in matches],
                },
                observed_at=state.timestamp,
                source=MEMORY_ALGORITHM_VERSION,
                quality="insufficient" if not matches else "usable",
            ),
            EvidenceItem(
                id="ev-data-quality",
                kind="data_quality",
                label="State feature completeness",
                summary=f"{completeness:.0%} of configured comparison dimensions were available.",
                value=completeness,
                unit="fraction",
                observed_at=state.timestamp,
                source="configured feature completeness",
            ),
        ]

    @staticmethod
    def _contradicting_evidence(state: MarketBehavioralState) -> list[EvidenceItem]:
        items: list[EvidenceItem] = []
        session_return = state.price.cumulative_session_return
        qqq = state.relative_strength.qqq_return_5m
        if session_return is not None and qqq is not None and session_return * qqq < 0:
            items.append(
                EvidenceItem(
                    id="ev-contradiction-market-direction",
                    kind="contradicting_context",
                    label="Broader market divergence",
                    summary="The symbol's session direction and QQQ's recent direction differ.",
                    value={"symbol_session_return": session_return, "qqq_return_5m": qqq},
                    observed_at=state.timestamp,
                    source="synchronized context instruments",
                )
            )
        sector_relative = state.relative_strength.sector_relative_performance
        recent = state.price.return_5m
        if sector_relative is not None and recent is not None and sector_relative * recent < 0:
            items.append(
                EvidenceItem(
                    id="ev-contradiction-sector",
                    kind="contradicting_context",
                    label="Sector-relative divergence",
                    summary="The recent symbol move and session sector-relative performance point in different directions.",
                    value={"return_5m": recent, "sector_relative": sector_relative},
                    observed_at=state.timestamp,
                    source="synchronized sector context",
                )
            )
        return items

    @staticmethod
    def _comparison(match: MemoryMatch, outcome: dict[str, Any]) -> HistoricalComparison:
        ranked = sorted(
            [component for component in match.components if component.score is not None],
            key=lambda component: float(component.score or 0.0),
            reverse=True,
        )
        relationships = [component.explanation for component in ranked[:4]]
        differences = [
            component.explanation
            for component in match.components
            if component.normalized_difference is not None and component.normalized_difference >= 1.0
        ][:4]
        return HistoricalComparison(
            reference_id=match.record.record_id,
            subject=match.record.subject,
            observed_at=match.record.observed_at,
            similarity=match.similarity,
            status=match.status,
            components=match.components,
            matched_relationships=relationships,
            important_differences=differences,
            historical_outcomes=outcome,
            evidence_refs=["ev-historical-memory"],
        )


def _important_differences(matches: list[MemoryMatch]) -> list[str]:
    if not matches:
        return ["No comparable history is available, so differences cannot be assessed."]
    values: dict[str, list[float]] = {}
    labels: dict[str, str] = {}
    for match in matches:
        for component in match.components:
            if component.normalized_difference is not None:
                values.setdefault(component.feature, []).append(component.normalized_difference)
                labels[component.feature] = component.explanation.split(":", 1)[0]
    ranked = sorted(
        ((float(np.median(differences)), feature) for feature, differences in values.items()),
        reverse=True,
    )
    return [
        f"{labels[feature]} differs from the typical retrieved match (median normalized difference {difference:.2f})."
        for difference, feature in ranked
        if difference >= 0.65
    ][:5] or ["No configured dimension differs materially from the median retrieved match."]
