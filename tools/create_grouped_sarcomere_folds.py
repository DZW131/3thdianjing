"""Create deterministic patient-grouped folds from a line-based sample manifest."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def assign_grouped_folds(sample_ids: list[str], n_folds: int = 5, seed: int = 20261125) -> dict:
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    groups: dict[str, list[str]] = {}
    for sample_id in sample_ids:
        group_id = sample_id.split("__", 1)[0]
        groups.setdefault(group_id, []).append(sample_id)
    if len(groups) < n_folds:
        raise ValueError("Need at least one group per fold")

    rng = random.Random(seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(key=lambda item: len(item[1]), reverse=True)
    folds = [{"group_ids": [], "sample_ids": []} for _ in range(n_folds)]
    for group_id, ids in group_items:
        fold_index = min(range(n_folds), key=lambda index: (len(folds[index]["sample_ids"]), index))
        folds[fold_index]["group_ids"].append(group_id)
        folds[fold_index]["sample_ids"].extend(ids)

    return {"seed": seed, "n_folds": n_folds, "group_count": len(groups), "folds": folds}


def write_folds(manifest: Path, output_dir: Path, n_folds: int, seed: int) -> dict:
    sample_ids = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Manifest contains duplicate sample IDs")
    assignment = assign_grouped_folds(sample_ids, n_folds=n_folds, seed=seed)
    output_dir.mkdir(parents=True, exist_ok=False)
    all_ids = set(sample_ids)
    for index, fold in enumerate(assignment["folds"]):
        fold_dir = output_dir / f"fold_{index}"
        fold_dir.mkdir()
        val_ids = set(fold["sample_ids"])
        train_ids = all_ids - val_ids
        (fold_dir / "train.txt").write_text("\n".join(sorted(train_ids)) + "\n", encoding="utf-8")
        (fold_dir / "val.txt").write_text("\n".join(sorted(val_ids)) + "\n", encoding="utf-8")
        (fold_dir / "test.txt").write_text("", encoding="utf-8")
        fold["train_count"] = len(train_ids)
        fold["val_count"] = len(val_ids)
    summary = {**assignment, "sample_count": len(sample_ids), "source_manifest": str(manifest)}
    (output_dir / "fold_assignment.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    print(json.dumps(write_folds(args.manifest, args.output_dir, args.n_folds, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
