"""Check the saved Sorting experiments without starting TextWorldExpress."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from verify_final import ROOT, main as verify


def main():
    with TemporaryDirectory() as folder:
        with ZipFile(ROOT / "results/full_audit/run.zip") as archive:
            for name in ("episodes.jsonl", "permutations.csv", "traces.csv", "summary.json"):
                archive.extract(name, folder)

        summary = Path(folder) / "verification.json"
        verify([
            folder,
            str(ROOT / "numeric_only_test/results/numeric-only-probe"),
            str(ROOT / "results/error_position"),
            "--output",
            str(summary),
        ])
        saved = ROOT / "results/final_verification.json"
        if json.loads(summary.read_text(encoding="utf-8")) != json.loads(saved.read_text(encoding="utf-8")):
            raise ValueError("Saved verification summary is outdated")


if __name__ == "__main__":
    main()
