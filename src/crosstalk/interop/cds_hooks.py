"""HL7 CDS Hooks v2.0.1 feedback store tracking accepted/overridden & ignored cards.

Crucial real-world subtlety documented by HL7 CDS Hooks v2.0.1:
  Ignored cards are NOT reported via /feedback. Tracking total issued cards
  lets Crosstalk compute Manski worst-case adherence bounds [lower, upper]!
"""

from __future__ import annotations

import threading
from collections import Counter

from crosstalk.schemas import CDSAdherenceSummary, CDSHooksFeedbackRequest


class CDSFeedbackStore:
    """Thread-safe in-memory CDS Hooks v2.0.1 feedback log (PHI-free research demo)."""

    def __init__(self, initial_cards_issued: int = 120) -> None:
        self._lock = threading.Lock()
        self._cards_issued: dict[str, int] = {"aki-alert-monitor": initial_cards_issued}
        self._seen_cards: dict[str, dict[str, str]] = {"aki-alert-monitor": {}}
        self._override_reasons: dict[str, Counter[str]] = {"aki-alert-monitor": Counter()}

    def record_card_issued(self, service_id: str, count: int = 1) -> None:
        with self._lock:
            self._cards_issued[service_id] = self._cards_issued.get(service_id, 0) + max(0, count)

    def ingest_feedback(
        self, service_id: str, payload: CDSHooksFeedbackRequest
    ) -> CDSAdherenceSummary:
        with self._lock:
            seen = self._seen_cards.setdefault(service_id, {})
            reasons = self._override_reasons.setdefault(service_id, Counter())
            issued = self._cards_issued.setdefault(service_id, 0)

            for item in payload.feedback:
                if item.card not in seen:
                    if len(seen) >= issued:
                        issued += 1
                    seen[item.card] = item.outcome
                    if item.outcome == "overridden":
                        code = (
                            item.overrideReason.reason.code
                            if (item.overrideReason and item.overrideReason.reason)
                            else "unspecified"
                        )
                        # NOTE: Deliberately do NOT log raw userComment free-text (PHI hygiene)
                        reasons[code] += 1
            self._cards_issued[service_id] = max(issued, len(seen))
            return self._summarize_unlocked(service_id)

    def summary(self, service_id: str) -> CDSAdherenceSummary:
        with self._lock:
            return self._summarize_unlocked(service_id)

    def _summarize_unlocked(self, service_id: str) -> CDSAdherenceSummary:
        seen = self._seen_cards.get(service_id, {})
        issued = max(self._cards_issued.get(service_id, 0), len(seen))
        accepted = sum(1 for v in seen.values() if v == "accepted")
        overridden = sum(1 for v in seen.values() if v == "overridden")
        ignored = max(0, issued - len(seen))
        reported = accepted + overridden
        obs_rate = round(accepted / reported, 4) if reported > 0 else None
        # Manski worst-case bounds accounting for unreported ignored cards
        lo_rate = round(accepted / issued, 4) if issued > 0 else None
        hi_rate = round((accepted + ignored) / issued, 4) if issued > 0 else None
        return CDSAdherenceSummary(
            service_id=service_id,
            cards_issued=issued,
            cards_accepted=accepted,
            cards_overridden=overridden,
            cards_ignored_missing=ignored,
            observed_acceptance_rate=obs_rate,
            lower_bound_acceptance_rate=lo_rate,
            upper_bound_acceptance_rate=hi_rate,
            override_reason_counts=dict(self._override_reasons.get(service_id, Counter())),
        )
