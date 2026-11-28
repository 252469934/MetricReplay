"""Enumerate the declared changes and construct a replayable audit receipt."""

from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from itertools import combinations
from math import fsum

import numpy as np
import scipy

from . import __version__
from .data import Sample, Study
from .exact import exact_score
from .metrics import ground_truth, partial_area, threshold_curve
from .protocol import OPTIONS, Protocol, check_fields


def protocol_configs(study: Study) -> tuple[dict, list[dict], list[dict]]:
    before = asdict(Protocol.parse(study.baseline))
    after = asdict(Protocol.parse(study.target))
    forbid = [check_fields(values, partial=True) for values in study.forbidden]
    delta = {
        field: {"baseline": before[field], "target": after[field]}
        for field in OPTIONS if before[field] != after[field]
    }
    rows = []
    for size in range(len(delta) + 1):
        for changes in combinations(delta, size):
            values = before | {field: after[field] for field in changes}
            reason = next((
                f"Study exclusion {index}" for index, rule in enumerate(forbid, start=1)
                if all(values[field] == value for field, value in rule.items())
            ), None)
            rows.append({
                "id": f"p{len(rows)}", "changes": list(changes), "protocol": values,
                "valid": reason is None, "reason": reason, "scores": None,
                "category_scores": {} if reason is None else None, "gap": None,
                "winner": None, "flip": False,
            })
    for name, row in (("baseline", rows[0]), ("target", rows[-1])):
        if not row["valid"]:
            raise ValueError(f"the {name} protocol is excluded by {row['reason'].lower()}")
    return delta, forbid, rows


def score_protocols(study: Study, rows: list[dict], categories: dict) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        if row["valid"]:
            protocol = Protocol(**row["protocol"])
            grouped[protocol.curve_key()].append((protocol, row))

    previews = []
    for (resize, connectivity, weighting), candidates in grouped.items():
        for category, samples in categories.items():
            masks = [sample.mask for sample in samples]
            truth = ground_truth(masks, connectivity, weighting)
            for index, model in enumerate(study.models):
                maps = [sample.maps[index] for sample in samples]
                curve = threshold_curve(maps, masks, truth, resize)
                for protocol, row in candidates:
                    score, truncated = partial_area(curve, protocol.fpr_limit, protocol.interpolation)
                    row["category_scores"].setdefault(category, {})[model] = score
                    fpr, pro = truncated.preview()
                    previews.append({
                        "configuration": row["id"], "category": category, "model": model,
                        "fpr": fpr, "pro": pro, "interpolation": protocol.interpolation,
                    })
    return previews


def refine_scores(
    models: tuple[str, str], categories: dict[str, list[Sample]], row: dict,
) -> tuple[dict[str, float], Fraction]:
    protocol = Protocol(**row["protocol"])
    exact = {}
    for category, samples in categories.items():
        masks = [sample.mask for sample in samples]
        exact[category] = {
            model: exact_score([sample.maps[index] for sample in samples], masks, protocol)
            for index, model in enumerate(models)
        }
    totals = [sum(values[model] for values in exact.values()) / len(categories) for model in models]
    row["category_scores"] = {
        category: {model: float(value) for model, value in values.items()}
        for category, values in exact.items()
    }
    return dict(zip(models, map(float, totals))), totals[0] - totals[1]


def run_audit(study: Study) -> dict:
    delta, forbid, rows = protocol_configs(study)
    categories: dict[str, list[Sample]] = {name: [] for name in sorted({sample.category for sample in study.samples})}
    for sample in study.samples:
        categories[sample.category].append(sample)
    previews = score_protocols(study, rows, categories)

    left, right = study.models
    # More threshold events allow more roundoff in the cumulative overlap and
    # area calculation. Use the pixel count as a conservative event bound;
    # the band selects when to recompute, and does not change the user's margin.
    max_pixels = max(sum(sample.mask.size for sample in samples) for samples in categories.values())
    refinement_band = 32 * np.finfo(np.float64).eps * max_pixels
    exact_margin = Fraction(str(study.margin))
    for row in rows:
        if not row["valid"]:
            continue
        category_scores = row["category_scores"]
        scores = {
            model: fsum(category_scores[category][model] for category in categories) / len(categories)
            for model in study.models
        }
        gap: float | Fraction = scores[left] - scores[right]
        margin: float | Fraction = study.margin
        if abs(abs(gap) - margin) <= refinement_band:
            scores, gap = refine_scores(study.models, categories, row)
            margin = exact_margin
        winner = (left if gap > 0 else right) if abs(gap) > margin else None
        row.update(scores=scores, gap=float(gap), winner=winner)

    baseline, target = rows[0], rows[-1]
    baseline_winner = baseline["winner"]
    for row in rows:
        row["flip"] = (baseline_winner is not None and row["winner"] is not None and row["winner"] != baseline_winner)
    minimum = min((len(row["changes"]) for row in rows if row["flip"]), default=None)
    witnesses = [row["id"] for row in rows if row["flip"] and len(row["changes"]) == minimum]
    selected = {baseline["id"], target["id"], *witnesses}
    outcome = "baseline_tie" if baseline_winner is None else ("flip" if witnesses else "no_flip")

    return {
        "schema_version": 1, "tool_version": __version__,
        "study": {
            "name": study.name, "models": list(study.models), "metric": "AU-PRO",
            "margin": study.margin,
            "inputs": {**study.inputs, "numeric_runtime": {"numpy": np.__version__, "scipy": scipy.__version__}},
            "delta": delta, "forbidden": forbid,
            "categories": [
                {"name": name, "samples": len(samples), "defective": sum(bool(sample.mask.any()) for sample in samples)}
                for name, samples in categories.items()
            ],
        },
        "baseline_id": baseline["id"], "target_id": target["id"],
        "total_combinations": len(rows), "valid_combinations": sum(row["valid"] for row in rows),
        "minimum_changes": minimum, "outcome": outcome, "witnesses": witnesses,
        "configurations": rows,
        "curves": [curve for curve in previews if curve["configuration"] in selected],
    }
