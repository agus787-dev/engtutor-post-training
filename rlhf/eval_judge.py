"""Evaluate any judge on chosen/rejected preference pairs.

Every judge is measured on exactly the same data and metrics. A judge class is
loaded as ``module:ClassName`` and must implement ``rlhf.judges.Judge``.

Example (after a trained judge is implemented):
    python3 rlhf/eval_judge.py \
        --judge rlhf.judges:TrainedRewardJudge \
        --judge-kwargs '{"model_path": "rlhf/models/1_base_05b"}'
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlhf.judges import Judge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "dpo" / "data" / "val.jsonl"))
    parser.add_argument(
        "--judge",
        required=True,
        help="Judge import path in module:ClassName format",
    )
    parser.add_argument(
        "--judge-kwargs",
        default="{}",
        help="JSON object passed to the judge constructor",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out", help="Optional path for the JSON report")
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    required = {"prompt", "chosen", "rejected"}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            missing = required - row.keys()
            if missing:
                raise ValueError(f"{path}:{line_number} is missing fields: {sorted(missing)}")
            if not all(isinstance(row[key], str) and row[key].strip() for key in required):
                raise ValueError(f"{path}:{line_number} has an empty or non-string preference field")
            rows.append(row)
    if not rows:
        raise ValueError(f"no preference pairs found in {path}")
    return rows


def load_judge(spec: str, kwargs: dict[str, Any]) -> Judge:
    if ":" not in spec:
        raise ValueError("--judge must use module:ClassName format")
    module_name, class_name = spec.rsplit(":", 1)
    judge_class = getattr(importlib.import_module(module_name), class_name)
    judge = judge_class(**kwargs)
    if not isinstance(judge, Judge):
        raise TypeError(f"{spec} must inherit from rlhf/judges.py:Judge")
    return judge


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var == 0 or y_var == 0:
        return None
    covariance = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return covariance / math.sqrt(x_var * y_var)


def evaluate(judge: Judge, rows: list[dict[str, Any]], batch_size: int = 16) -> dict[str, Any]:
    """Return preference accuracy and length-bias diagnostics."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    records = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [row["prompt"] for row in batch]
        chosen = [row["chosen"] for row in batch]
        rejected = [row["rejected"] for row in batch]
        scores = judge.checked_score(prompts + prompts, chosen + rejected)
        split = len(batch)
        for row, chosen_score, rejected_score in zip(batch, scores[:split], scores[split:]):
            records.append(
                {
                    "id": row.get("id"),
                    "task": row.get("task", "unknown"),
                    "chosen_score": chosen_score,
                    "rejected_score": rejected_score,
                    "margin": chosen_score - rejected_score,
                    "chosen_chars": len(row["chosen"]),
                    "rejected_chars": len(row["rejected"]),
                }
            )

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_task[record["task"]].append(record)

    def summary(group: list[dict[str, Any]]) -> dict[str, Any]:
        wins = sum(record["margin"] > 0 for record in group)
        ties = sum(record["margin"] == 0 for record in group)
        return {
            "pairs": len(group),
            "correct": wins,
            "ties": ties,
            "accuracy": round(wins / len(group), 4),
            "mean_margin": round(sum(record["margin"] for record in group) / len(group), 4),
        }

    unequal = [r for r in records if r["chosen_chars"] != r["rejected_chars"]]
    shorter_wins = 0
    non_tied_unequal = 0
    for record in unequal:
        if record["margin"] == 0:
            continue
        non_tied_unequal += 1
        judge_chose_chosen = record["margin"] > 0
        chosen_is_shorter = record["chosen_chars"] < record["rejected_chars"]
        shorter_wins += judge_chose_chosen == chosen_is_shorter

    length_deltas = [r["chosen_chars"] - r["rejected_chars"] for r in records]
    margins = [r["margin"] for r in records]
    report = {
        "overall": summary(records),
        "by_task": {task: summary(group) for task, group in sorted(by_task.items())},
        "length_bias": {
            "unequal_length_pairs": len(unequal),
            "non_tied_decisions": non_tied_unequal,
            "shorter_answer_preference": (
                round(shorter_wins / non_tied_unequal, 4) if non_tied_unequal else None
            ),
            "pair_length_margin_correlation": (
                round(value, 4) if (value := pearson(length_deltas, margins)) is not None else None
            ),
        },
        "pairs": records,
    }
    return report


def print_report(report: dict[str, Any]) -> None:
    overall = report["overall"]
    print(
        f"overall: {overall['correct']}/{overall['pairs']} "
        f"accuracy={overall['accuracy']:.3f} ties={overall['ties']} "
        f"mean_margin={overall['mean_margin']:.3f}"
    )
    print("by task:")
    for task, result in report["by_task"].items():
        print(
            f"  {task:12s} {result['correct']:3d}/{result['pairs']:<3d} "
            f"accuracy={result['accuracy']:.3f} margin={result['mean_margin']:.3f}"
        )
    bias = report["length_bias"]
    shorter = bias["shorter_answer_preference"]
    correlation = bias["pair_length_margin_correlation"]
    print(
        "length bias: "
        f"prefers_shorter={shorter if shorter is not None else 'n/a'} "
        f"pair_corr={correlation if correlation is not None else 'n/a'}"
    )


def main() -> None:
    args = parse_args()
    try:
        kwargs = json.loads(args.judge_kwargs)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid --judge-kwargs JSON: {exc}") from exc
    if not isinstance(kwargs, dict):
        raise SystemExit("--judge-kwargs must be a JSON object")

    rows = load_rows(Path(args.data))
    judge = load_judge(args.judge, kwargs)
    report = evaluate(judge, rows, args.batch_size)
    print_report(report)

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved: {out}")


if __name__ == "__main__":
    main()
