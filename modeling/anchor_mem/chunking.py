"""Converts med project clinical DataFrames into List[str] documents for indexing.

Strategy: temporal sliding windows of consecutive clinical events, preserving
chronological order within each chunk.
"""

from typing import List
import pandas as pd


class ClinicalChunker:
    """Converts DS/AP/EHRSHOT DataFrames to document strings."""

    @staticmethod
    def chunk_df(
        df: pd.DataFrame,
        chunk_size: int = 10,
        time_col: str = "REL_TIME",
        text_col: str = "TEXT",
        prefix: str = "",
    ) -> List[str]:
        """Generic temporal chunking of a DataFrame.

        Groups consecutive rows into chunks, formatting each row with its
        timestamp and text content.

        Args:
            df: DataFrame with time and text columns.
            chunk_size: Number of rows per chunk.
            time_col: Column name for timestamps.
            text_col: Column name for text content.
            prefix: Optional prefix string prepended to each chunk.

        Returns:
            List of formatted chunk strings.
        """
        if df.empty:
            return []

        chunks = []
        for i in range(0, len(df), chunk_size):
            window = df.iloc[i:i + chunk_size]
            lines = []
            for _, row in window.iterrows():
                time_val = row.get(time_col, "")
                text_val = row.get(text_col, "")
                if pd.notna(time_val) and str(time_val).strip():
                    lines.append(f"[{time_val}] {text_val}")
                else:
                    lines.append(str(text_val))
            chunk_text = prefix + "\n".join(lines) if prefix else "\n".join(lines)
            if chunk_text.strip():
                chunks.append(chunk_text)
        return chunks

    @classmethod
    def chunk_ds(cls, df: pd.DataFrame, chunk_size: int = 10) -> List[str]:
        """Chunk DS (Discharge Summary) DataFrame.

        DS DataFrames have columns: REL_TIME, TIME, TEXT.
        Groups ~50-100 rows for a 24h ICU window into temporal chunks.
        """
        return cls.chunk_df(df, chunk_size=chunk_size,
                            time_col="REL_TIME", text_col="TEXT")

    @classmethod
    def chunk_ap(cls, df: pd.DataFrame, chunk_size: int = 10) -> List[str]:
        """Chunk AP (Assessment & Plan) DataFrame.

        AP DataFrames have columns: TIME, TEXT, IS_NOTE, DAY, REL_TIME.
        Only chunks structured events (IS_NOTE == 0), skipping clinical notes.
        """
        if "IS_NOTE" in df.columns:
            events = df[df["IS_NOTE"] == 0].copy()
        else:
            events = df.copy()

        return cls.chunk_df(events, chunk_size=chunk_size,
                            time_col="REL_TIME", text_col="TEXT")

    @classmethod
    def chunk_ehrshot(
        cls, events_df: pd.DataFrame, chunk_size: int = 15
    ) -> List[str]:
        """Chunk EHRSHOT events DataFrame.

        EHRSHOT DataFrames have columns: start, code, value, unit.
        Formats each event with its normalized code and value.
        """
        if events_df.empty:
            return []

        # Ensure chronological order
        if "start" in events_df.columns:
            df = events_df.sort_values("start").copy()
        else:
            df = events_df.copy()

        chunks = []
        for i in range(0, len(df), chunk_size):
            window = df.iloc[i:i + chunk_size]
            lines = []
            for _, row in window.iterrows():
                start = row.get("start", "")
                code = row.get("code", "")
                value = row.get("value", "")
                unit = row.get("unit", "")
                norm_name = row.get("normalized_name", code)

                parts = [f"[{start}]"]
                if norm_name:
                    parts.append(str(norm_name))
                if pd.notna(value):
                    parts.append(f": {value}")
                    if pd.notna(unit) and str(unit).strip():
                        parts.append(f" {unit}")
                lines.append("".join(parts))
            chunk_text = "\n".join(lines)
            if chunk_text.strip():
                chunks.append(chunk_text)
        return chunks
