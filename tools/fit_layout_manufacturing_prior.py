"""Build a prior from three separately generated, audited Calc corpus directories."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets

from taiwan_lottery.ml.layout.blind.calc import frozen_values
from taiwan_lottery.ml.layout.blind.protocol import save_new
from taiwan_lottery.ml.layout.manufacturing_prior import fit_prior, provenance, source_key


def load_corpus(root, workbook, source, hidden, *, development=False):
    manifest_path = root / "calc_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest["source_audit"] != source["formula_audit"]
            or manifest["engine"] != source["spreadsheet_engine"]):
        raise ValueError("Corpus source or engine differs from requested provenance")
    snapshots = manifest["snapshots"]
    if manifest["completion_callbacks_verified"] != len(snapshots) or manifest["count"] != len(snapshots):
        raise ValueError("Missing confirmed Calc recalculations")
    entries = []
    for snapshot in snapshots:
        folder = root / f'board-{snapshot["index"]:06d}'
        archive = folder / workbook.name
        event = json.loads((folder / "recalculation.json").read_text())
        if (event.get("commandName") != ".uno:CalculateHard" or event.get("success") is not True
                or hashlib.sha256(archive.read_bytes()).hexdigest() != snapshot["snapshot_sha256"]):
            raise ValueError("Missing recalculation proof or modified snapshot")
        truth, _ = frozen_values(archive)
        entry = {"source_key": source_key(source),
                 "board_fingerprint": hashlib.sha256(bytes(truth)).hexdigest()}
        if development:
            entry["cells"] = truth
        else:
            # Entropy selects public masks only. Values come from the Calc snapshots.
            positions = secrets.SystemRandom().sample(range(len(truth)), hidden)
            target = truth[positions[0]]
            cells = truth.copy()
            for position in positions:
                cells[position] = None
            entry.update(prediction={"target": target, "cells": cells}, revealed_position=positions[0])
        entries.append(entry)
    return entries


class BlindTrace:
    def __init__(self, root):
        self.root = root
        (root / "validation").mkdir(parents=True, exist_ok=False)
        (root / "fresh").mkdir()

    def validation(self, fingerprint, record):
        save_new(self.root / "validation" / f"{fingerprint}.json", record)

    def policy(self, record):
        save_new(self.root / "policy.json", record)

    def fresh(self, fingerprint, record):
        save_new(self.root / "fresh" / f"{fingerprint}.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workbook", "development", "validation", "fresh", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--unknown-count", type=int, required=True)
    args = parser.parse_args()
    if not args.workbook.is_file():
        parser.error("Original manufacturing workbook is required")
    if len({p.resolve() for p in (args.development, args.validation, args.fresh)}) != 3:
        parser.error("Use three separately generated corpus directories")
    manifest_path = args.fresh / "calc_manifest.json"
    source = provenance(
        args.workbook, json.loads(manifest_path.read_text())["engine"],
        datetime.fromtimestamp(manifest_path.stat().st_mtime, timezone.utc).isoformat()
    )
    rows, cols = (source["board_size"][field] for field in ("rows", "cols"))
    if not 1 <= args.unknown_count <= rows*cols:
        parser.error("Unknown count outside audited board")
    corpora = [load_corpus(root, args.workbook, source, args.unknown_count, development=index == 0)
               for index, root in enumerate((args.development, args.validation, args.fresh))]
    if args.output.exists():
        parser.error("Output already exists")
    trace = BlindTrace(args.output.with_suffix(".trace"))
    artifact = fit_prior(source, rows, cols, args.unknown_count, *corpora, freeze=trace)
    save_new(args.output, artifact)
    print(json.dumps({key: artifact[key] for key in ("source_key", "alpha", "alpha_reason")}))


if __name__ == "__main__":
    main()
