"""Enumerate the declared changes and construct a replayable audit receipt."""

from collections import defaultdict
from dataclasses import asdict
from decimal import Decimal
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
                "category_scores": {} if reason is None else None, "category_results": None,
                "gap": None, "winner": None, "flip": False,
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


def _winner(gap: float | Fraction, margin: float | Decimal, models: tuple[str, str]) -> str | None:
    if abs(gap) <= margin:
        return None
    return models[0] if gap > 0 else models[1]


def _rank_configuration(
    row: dict, models: tuple[str, str], categories: dict[str, list[Sample]],
    bands: dict[str, float], overall_band: float, margin: Decimal, display_margin: float,
) -> None:
    left, right = models
    category_scores = row["category_scores"]
    totals = {
        model: fsum(scores[model] for scores in category_scores.values()) / len(categories)
        for model in models
    }
    overall_gap = totals[left] - totals[right]
    refine_overall = abs(abs(overall_gap) - display_margin) <= overall_band
    protocol = Protocol(**row["protocol"])
    exact_categories = []
    category_results = {}
    for category, samples in categories.items():
        displayed = category_scores[category]
        gap: float | Fraction = displayed[left] - displayed[right]
        threshold: float | Decimal = display_margin
        if refine_overall or abs(abs(gap) - display_margin) <= bands[category]:
            masks = [sample.mask for sample in samples]
            exact = {
                model: exact_score([sample.maps[index] for sample in samples], masks, protocol)
                for index, model in enumerate(models)
            }
            exact_categories.append(exact)
            category_scores[category] = {model: float(score) for model, score in exact.items()}
            gap = exact[left] - exact[right]
            threshold = margin
        category_results[category] = {"gap": float(gap), "winner": _winner(gap, threshold, models)}

    if refine_overall:
        exact_totals = {
            model: sum(scores[model] for scores in exact_categories) / len(categories)
            for model in models
        }
        gap = exact_totals[left] - exact_totals[right]
        winner = _winner(gap, margin, models)
        totals = {model: float(score) for model, score in exact_totals.items()}
    else:
        if exact_categories:
            totals = {
                model: fsum(scores[model] for scores in category_scores.values()) / len(categories)
                for model in models
            }
        gap = totals[left] - totals[right]
        winner = _winner(gap, display_margin, models)
    row.update(scores=totals, gap=float(gap), winner=winner, category_results=category_results)


def run_audit(study: Study) -> dict:
    delta, forbid, rows = protocol_configs(study)
    categories: dict[str, list[Sample]] = {name: [] for name in sorted({sample.category for sample in study.samples})}
    for sample in study.samples:
        categories[sample.category].append(sample)
    previews = score_protocols(study, rows, categories)

    # More threshold events allow more roundoff in the cumulative overlap and
    # area calculation. Use the pixel count as a conservative event bound;
    # the band selects when to recompute, and does not change the user's margin.
    error_per_pixel = 32 * float(np.finfo(np.float64).eps)
    bands = {category: error_per_pixel * sum(sample.mask.size for sample in samples)
             for category, samples in categories.items()}
    overall_band = max(bands.values())
    margin = Decimal(str(study.margin))
    display_margin = float(margin)
    for row in rows:
        if row["valid"]:
            _rank_configuration(row, study.models, categories, bands, overall_band, margin, display_margin)

    baseline, target = rows[0], rows[-1]
    baseline_winner = baseline["winner"]
    for row in rows:
        row["flip"] = (baseline_winner is not None and row["winner"] is not None and row["winner"] != baseline_winner)
    minimum = min((len(row["changes"]) for row in rows if row["flip"]), default=None)
    witnesses = [row["id"] for row in rows if row["flip"] and len(row["changes"]) == minimum]
    selected = {baseline["id"], target["id"], *witnesses}
    outcome = "baseline_tie" if baseline_winner is None else ("flip" if witnesses else "no_flip")
    margin_fields = {"margin": display_margin}
    if margin != Decimal(str(display_margin)):
        margin_fields["margin_decimal"] = str(margin)

    return {
        "schema_version": 1, "tool_version": __version__,
        "study": {
            "name": study.name, "models": list(study.models), "metric": "AU-PRO",
            **margin_fields,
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
