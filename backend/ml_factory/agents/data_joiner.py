from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


class AutoDataJoiner:
    """Detects likely join keys for multiple CSV uploads and performs safe left joins."""

    def propose(self, csv_paths: list[Path]) -> list[dict[str, Any]]:
        frames = [pd.read_csv(path, nrows=5000, low_memory=False) for path in csv_paths]
        proposals: list[dict[str, Any]] = []
        for left_idx, left in enumerate(frames):
            for right_idx, right in enumerate(frames[left_idx + 1 :], start=left_idx + 1):
                shared = set(left.columns).intersection(right.columns)
                for column in shared:
                    left_values = set(left[column].dropna().astype(str).head(5000))
                    right_values = set(right[column].dropna().astype(str).head(5000))
                    if not left_values or not right_values:
                        continue
                    overlap = len(left_values & right_values) / max(1, min(len(left_values), len(right_values)))
                    if overlap >= 0.35:
                        proposals.append(
                            {
                                "left_file": str(csv_paths[left_idx]),
                                "right_file": str(csv_paths[right_idx]),
                                "key": column,
                                "overlap": round(overlap, 4),
                            }
                        )
        return sorted(proposals, key=lambda item: item["overlap"], reverse=True)

    def execute(self, csv_paths: list[Path], output_path: Path) -> Path:
        if not csv_paths:
            raise ValueError("At least one CSV is required")
        base = pd.read_csv(csv_paths[0], low_memory=False)
        proposals = self.propose(csv_paths)
        used: set[int] = {0}
        for proposal in proposals:
            right_path = Path(proposal["right_file"])
            right_idx = csv_paths.index(right_path)
            if right_idx in used:
                continue
            key = proposal["key"]
            right = pd.read_csv(right_path, low_memory=False)
            base = base.merge(right, on=key, how="left", suffixes=("", f"__{right_path.stem}"))
            used.add(right_idx)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        base.to_csv(output_path, index=False)
        return output_path

