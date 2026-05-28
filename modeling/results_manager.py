"""Structured results manager for multi-agent clinical reasoning runs.

Creates timestamped run directories and saves four categories of artifacts:
  1. intermediate/  — each agent's input/output per patient
  2. final/         — generated summaries
  3. scores/        — evaluation metrics as JSON
  4. summary.json   — aggregate overview of the run
"""

import json
import os
from datetime import datetime
from typing import Optional, Dict, Any


class RunResults:
    """Manages a single run's output directory and artifact saving.

    Directory layout (AP task with method)::

        results/runs/{run_name}/
          intermediate/method{m}/{patient_id}/[day_{N}/]{step}.txt
          final/method{m}/
          scores/
          summary.json

    Directory layout (DS task, no method)::

        results/runs/{run_name}/
          intermediate/{patient_id}/{step}.txt
          final/
          scores/
          summary.json
    """

    def __init__(
        self,
        base_dir: str,
        model: str,
        task: str,
        method: Optional[int] = None,
        approach: Optional[str] = None,
        run_name: Optional[str] = None,
    ):
        self.approach = approach
        if run_name:
            self.run_name = run_name
        else:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            suffix = f"_{approach}" if approach else ""
            self.run_name = f"{ts}_{model}_{task}{suffix}"

        self.method = method
        self.run_dir = os.path.join(base_dir, "results", "runs", self.run_name)

        # Method-specific subdirectories for AP; flat layout for DS
        if method is not None:
            method_dir = f"method{method}"
            self.intermediate_dir = os.path.join(
                self.run_dir, "intermediate", method_dir
            )
            self.final_dir = os.path.join(self.run_dir, "final", method_dir)
        else:
            self.intermediate_dir = os.path.join(self.run_dir, "intermediate")
            self.final_dir = os.path.join(self.run_dir, "final")

        self.scores_dir = os.path.join(self.run_dir, "scores")

        for d in [self.intermediate_dir, self.final_dir, self.scores_dir]:
            os.makedirs(d, exist_ok=True)

    # ---- intermediate ----

    def save_input(
        self, patient_id: str, content: str, day: Optional[int] = None
    ) -> str:
        """Save raw EHR input for a patient."""
        return self._write_intermediate(patient_id, "00_input_ehr.txt", content, day)

    def save_intermediate(
        self,
        patient_id: str,
        step_name: str,
        content: str,
        day: Optional[int] = None,
    ) -> str:
        """Save an agent's output.  step_name e.g. '01_forager_output.txt'."""
        return self._write_intermediate(patient_id, step_name, content, day)

    def _write_intermediate(
        self, patient_id: str, filename: str, content: str, day: Optional[int]
    ) -> str:
        patient_dir = os.path.join(self.intermediate_dir, str(patient_id))
        if day is not None:
            patient_dir = os.path.join(patient_dir, f"day_{day}")
        os.makedirs(patient_dir, exist_ok=True)
        path = os.path.join(patient_dir, filename)
        with open(path, "w") as f:
            f.write(content if content else "")
        return path

    # ---- final ----

    def save_final(self, patient_id: str, content, ext: str = "txt") -> str:
        """Save a generated summary.  ext='csv' for AP, 'txt' for DS.

        For CSV (AP task), content may be a pandas DataFrame or a CSV string.
        For TXT (DS task), content is a plain-text string.
        """
        os.makedirs(self.final_dir, exist_ok=True)
        if ext == "csv":
            filename = f"genpns_{patient_id}.csv"
            path = os.path.join(self.final_dir, filename)
            if hasattr(content, "to_csv"):
                content.to_csv(path, index=False)
            else:
                with open(path, "w") as f:
                    f.write(str(content) if content else "")
        else:
            filename = f"gensummary_{patient_id}.txt"
            path = os.path.join(self.final_dir, filename)
            with open(path, "w") as f:
                f.write(content if content else "")
        return path

    # ---- scores ----

    def save_final_json(self, filename: str, data: Any) -> str:
        """Save a JSON-serializable object to the final directory."""
        os.makedirs(self.final_dir, exist_ok=True)
        path = os.path.join(self.final_dir, filename)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return path

    def save_scores(self, scores: Dict[str, Any]) -> str:
        """Save all score files at once.

        Args:
            scores: dict with keys like 'rouge_l', 'sapbert', 'per_file', 'total'.
                    Each value is written to its own JSON file.
        """
        os.makedirs(self.scores_dir, exist_ok=True)
        for key, data in scores.items():
            path = os.path.join(self.scores_dir, f"{key}.json")
            with open(path, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        # Also write a combined all_scores.json for convenience
        all_path = os.path.join(self.scores_dir, "all_scores.json")
        with open(all_path, "w") as f:
            json.dump(scores, f, indent=2, ensure_ascii=False)
        return self.scores_dir

    # ---- summary ----

    def write_summary(self, summary: Dict[str, Any]) -> str:
        """Write run-level summary.json."""
        summary.setdefault("run_name", self.run_name)
        summary.setdefault("run_dir", self.run_dir)
        path = os.path.join(self.run_dir, "summary.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return path
