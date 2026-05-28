#!/usr/bin/env python3
"""Layer 1: Deterministic Longitudinal EHR Encoder.

Converts raw EHRSHOT event CSV data into a structured PatientTimeline JSON.
No LLM call — this is pure Python. The output PatientTimeline is the input
to the Information Foraging agent.

Usage:
    from layer1_ehr_encoder import EHRShotEncoder
    from ehrshot_code_mappings import CodeLookup

    encoder = EHRShotEncoder(CodeLookup())
    timeline_json = encoder.process(patient_id=115967321,
                                     prediction_time="2015-06-01 00:00:00",
                                     events_df=df,
                                     target_disease="hypertension")
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ehrshot_code_mappings import (
    CodeLookup,
    GENDER_MAP,
    RACE_MAP,
    ETHNICITY_MAP,
    VISIT_MAP,
)

logger = logging.getLogger(__name__)


class EHRShotEncoder:
    """Deterministic encoder: raw EHR events -> PatientTimeline JSON."""

    def __init__(self, code_lookup: CodeLookup, max_events: int = -1):
        self.code_lookup = code_lookup
        self.max_events = max_events

    # ---- public API ----

    def process(
        self,
        patient_id: int,
        prediction_time: str,
        events_df: pd.DataFrame,
        target_disease: Optional[str] = None,
    ) -> str:
        """Encode raw events into PatientTimeline JSON string.

        Args:
            patient_id: Patient identifier.
            prediction_time: Cutoff time string (ISO-format).
            events_df: DataFrame with columns [start, code, value, unit].
            target_disease: Optional disease key for relevance tagging.

        Returns:
            JSON string of PatientTimeline.
        """
        prediction_dt = pd.to_datetime(prediction_time, errors="coerce")
        if pd.isna(prediction_dt):
            return json.dumps(self._empty_timeline(patient_id, prediction_time, "Invalid prediction_time"))

        # Filter to events before prediction_time
        df = events_df.copy()
        df["start"] = pd.to_datetime(df["start"], errors="coerce")
        df = df.dropna(subset=["start"])
        historical = df[df["start"] < prediction_dt].copy()
        if historical.empty:
            return json.dumps(self._empty_timeline(patient_id, prediction_time, "No events before prediction_time"))

        # Demographics from event codes
        code_list = historical["code"].astype(str).tolist()
        demographics = self._extract_demographics(code_list)

        # Event summary
        first_event = historical.iloc[0]["start"]
        last_event = historical.iloc[-1]["start"]
        timeline_years = (prediction_dt - first_event).total_seconds() / (365.25 * 24 * 3600)
        total_events = len(historical)

        # Normalize and classify events
        events = self._normalize_events(historical)

        # Truncate to max_events if needed (keep most recent)
        if self.max_events > 0 and len(events) > self.max_events:
            events = events[-self.max_events:]

        # Build chronological timeline
        chronological = self._build_chronological(events)

        # Build grouped events
        grouped = self._build_grouped(events)

        timeline = {
            "patient_id": patient_id,
            "prediction_time": prediction_time,
            "target_disease": target_disease,
            "demographics": demographics,
            "event_summary": {
                "total_events_before_prediction": total_events,
                "events_included": len(events),
                "timeline_years": round(timeline_years, 2),
                "first_event": str(first_event),
                "last_event": str(last_event),
            },
            "chronological_events": chronological,
            "grouped_events": grouped,
        }
        return json.dumps(timeline, indent=2, ensure_ascii=False, default=str)

    # ---- demographics ----

    def _extract_demographics(self, code_list: List[str]) -> Dict[str, Any]:
        dem = {"gender": "unknown", "race": "unknown", "ethnicity": "unknown"}
        for code in code_list:
            if code in GENDER_MAP:
                dem["gender"] = GENDER_MAP[code]
            if code in RACE_MAP:
                dem["race"] = RACE_MAP[code]
            if code in ETHNICITY_MAP:
                dem["ethnicity"] = ETHNICITY_MAP[code]
        return dem

    # ---- normalization ----

    @staticmethod
    def _is_missing(value: Any) -> bool:
        if pd.isna(value):
            return True
        s = str(value).strip()
        return s == "" or s.lower() == "nan"

    def _normalize_events(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Normalize each event row into a dict with clinical names."""
        events = []
        for _, row in df.iterrows():
            code = str(row["code"])
            info = self.code_lookup.lookup(code)

            value = row.get("value")
            unit = row.get("unit")
            val_clean = None if self._is_missing(value) else float(value) if self._is_numeric(value) else str(value)
            unit_clean = None if self._is_missing(unit) else str(unit).strip()

            event = {
                "time": row["start"].strftime("%Y-%m-%d %H:%M:%S"),
                "raw_code": code,
                "normalized_name": info["normalized_name"],
                "event_type": info["event_type"],
                "category": info["category"],
                "value": val_clean,
                "unit": unit_clean,
            }
            events.append(event)
        return events

    @staticmethod
    def _is_numeric(value: Any) -> bool:
        try:
            float(value)
            return True
        except (ValueError, TypeError):
            return False

    # ---- chronological timeline ----

    def _build_chronological(self, events: List[Dict]) -> List[Dict]:
        """Build the chronological timeline (compact format)."""
        return [
            {
                "time": e["time"],
                "event": e["normalized_name"],
                "type": e["event_type"],
                "value": e["value"],
                "unit": e["unit"],
            }
            for e in events
        ]

    # ---- grouped events ----

    def _build_grouped(self, events: List[Dict]) -> Dict[str, List[Dict]]:
        """Group events by event_type."""
        grouped: Dict[str, List[Dict]] = {
            "labs": [],
            "medications": [],
            "diagnoses": [],
            "procedures": [],
            "vitals": [],
            "visits": [],
            "demographics": [],
        }

        for e in events:
            etype = e["event_type"]
            item = {
                "time": e["time"],
                "raw_code": e["raw_code"],
                "normalized_name": e["normalized_name"],
                "value": e["value"],
                "unit": e["unit"],
            }
            if etype == "lab":
                grouped["labs"].append(item)
            elif etype == "medication":
                grouped["medications"].append(item)
            elif etype == "diagnosis" or etype == "symptom":
                grouped["diagnoses"].append(item)
            elif etype == "procedure":
                grouped["procedures"].append(item)
            elif etype == "vital" or etype == "assessment":
                grouped["vitals"].append(item)
            elif etype == "visit":
                grouped["visits"].append(item)
            elif etype == "demographic" or etype == "social_history":
                grouped["demographics"].append(item)
            # Skip "system", "history", "other", "unknown"

        return grouped

    # ---- empty / error ----

    def _empty_timeline(self, patient_id: int, prediction_time: str,
                        reason: str) -> Dict[str, Any]:
        return {
            "patient_id": patient_id,
            "prediction_time": prediction_time,
            "demographics": {"gender": "unknown", "race": "unknown", "ethnicity": "unknown"},
            "event_summary": {
                "total_events_before_prediction": 0,
                "events_included": 0,
                "timeline_years": 0.0,
                "first_event": None,
                "last_event": None,
                "note": reason,
            },
            "chronological_events": [],
            "grouped_events": {
                "labs": [], "medications": [], "diagnoses": [], "procedures": [],
                "vitals": [], "visits": [], "demographics": [],
            },
        }
