"""Shared utilities for the multi-agent clinical reasoning system."""

import re
import pandas as pd
from typing import Dict, List, Optional


def df2chron_str(df: pd.DataFrame) -> str:
    """Convert a DataFrame with REL_TIME and TEXT columns to a chronological string."""
    timestamps = df["REL_TIME"].to_list()
    text = df["TEXT"].to_list()

    chron_str = ""
    for ts, txt in zip(timestamps, text):
        chron_str += "\t".join(map(str, [ts, txt]))
        chron_str += "\n"
    return chron_str


def load_ap_patient(filepath: str) -> pd.DataFrame:
    """Load an AP input CSV file, ensuring required columns exist."""
    df = pd.read_csv(filepath)
    for col in ["TIME", "TEXT", "IS_NOTE", "DAY", "REL_TIME"]:
        if col not in df.columns:
            raise ValueError(f"AP input missing required column: {col}")
    return df


def load_ds_patient(filepath: str) -> pd.DataFrame:
    """Load a DS input CSV file, ensuring required columns exist."""
    df = pd.read_csv(filepath)
    for col in ["REL_TIME", "TIME", "TEXT"]:
        if col not in df.columns:
            raise ValueError(f"DS input missing required column: {col}")
    return df


def parse_agent_output(text: str, section_markers: List[str]) -> Dict[str, str]:
    """Split agent output text into sections based on === MARKER === delimiters.

    Returns a dict mapping marker name (without ===) to section content.
    Sections not found will have empty string values.
    """
    sections: Dict[str, str] = {}
    pattern = "|".join(re.escape(m) for m in section_markers)
    parts = re.split(f"({pattern})", text)

    current_marker = None
    for part in parts:
        part_stripped = part.strip()
        if part_stripped in section_markers:
            current_marker = part_stripped.strip("=").strip()
            if current_marker not in sections:
                sections[current_marker] = ""
        elif current_marker:
            sections[current_marker] += part

    # Trim whitespace from all sections
    for key in sections:
        sections[key] = sections[key].strip()

    # Ensure all expected markers have entries
    for marker in section_markers:
        name = marker.strip("=").strip()
        if name not in sections:
            sections[name] = ""

    return sections


def extract_section(text: str, marker: str, next_marker: Optional[str] = None) -> str:
    """Extract content between two section markers."""
    pattern = re.escape(marker)
    match = re.search(pattern, text)
    if not match:
        return ""

    start = match.end()
    if next_marker:
        next_match = re.search(re.escape(next_marker), text[start:])
        if next_match:
            return text[start : start + next_match.start()].strip()

    return text[start:].strip()


def build_daily_ehr(day_df: pd.DataFrame, previous_pn: str = "") -> str:
    """Build EHR string for a single AP day: structured data + prior progress notes."""
    structured = day_df[day_df["IS_NOTE"] == 0]
    ehr_str = df2chron_str(structured)
    if previous_pn:
        ehr_str += previous_pn
    return ehr_str


def build_ds_input(df: pd.DataFrame) -> str:
    """Build the full chronological input string for a DS window."""
    return df2chron_str(df)
