"""Full-resolution threshold sweeps and normalized partial AU-PRO."""

from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
from scipy.ndimage import generate_binary_structure, label, zoom


@dataclass(frozen=True)
class GroundTruth:
    background: np.ndarray
    weight: np.ndarray


@dataclass(frozen=True)
class Curve:
    fpr: np.ndarray
    pro: np.ndarray

    def preview(self, max_points: int = 241) -> tuple[list[float], list[float]]:
        indices = np.linspace(0, len(self.fpr) - 1, min(len(self.fpr), max_points), dtype=int)
        return self.fpr[indices].tolist(), self.pro[indices].tolist()


def label_regions(masks: Sequence[np.ndarray], connectivity: int) -> list[tuple[np.ndarray, int]]:
    structure = generate_binary_structure(2, 1 if connectivity == 4 else 2)
    return [label(mask, structure=structure) for mask in masks]


def ground_truth(masks: Sequence[np.ndarray], connectivity: int, weighting: str) -> GroundTruth:
    components = label_regions(masks, connectivity)
    units = sum(count for _, count in components) if weighting == "region" else sum(count > 0 for _, count in components)
    background = np.concatenate([~mask.ravel() for mask in masks])
    if units == 0 or not np.any(background):
        raise ValueError("AU-PRO requires both a defect region and background pixels")
    weight = []
    for regions, count in components:
        regions = regions.ravel()
        region_sizes = np.bincount(regions, minlength=count + 1)
        lookup = np.zeros(count + 1, dtype=np.float64)
        if count:
            units_per_region = units if weighting == "region" else units * count
            lookup[1:] = 1 / (units_per_region * region_sizes[1:])
        weight.append(lookup[regions])
    return GroundTruth(background, np.concatenate(weight))


def resize_score_map(values: np.ndarray, shape: tuple[int, int], method: str) -> np.ndarray:
    values = values.astype(np.float64, copy=False)
    if values.shape == shape:
        return values
    scale = tuple(output / original for output, original in zip(shape, values.shape))
    return zoom(
        values, scale, order=0 if method == "nearest" else 1,
        mode="nearest", grid_mode=True, prefilter=False,
    )


def threshold_curve(
    maps: Sequence[np.ndarray], masks: Sequence[np.ndarray], truth: GroundTruth, resize: str,
) -> Curve:
    values = np.concatenate([resize_score_map(score_map, mask.shape, resize).ravel() for score_map, mask in zip(maps, masks)])
    if not np.all(np.isfinite(values)):
        raise ValueError("non-finite score after conversion or map interpolation")
    order = np.argsort(values, kind="stable")[::-1]
    values = values[order]
    # Enter every pixel tied at the same score as a single threshold event.
    starts = np.r_[0, np.flatnonzero(values[:-1] != values[1:]) + 1]
    false_positives = np.add.reduceat(truth.background[order].astype(np.int64), starts)
    overlaps = np.add.reduceat(truth.weight[order], starts)
    fpr = np.r_[0, np.cumsum(false_positives) / np.count_nonzero(truth.background)]
    pro = np.r_[0, np.clip(np.cumsum(overlaps), 0, 1)]
    pro[-1] = 1.0
    return Curve(fpr, pro)


def partial_area(curve: Curve, limit: float, interpolation: str) -> tuple[float, Curve]:
    end = np.searchsorted(curve.fpr, limit, side="right")
    fpr, pro = curve.fpr[:end], curve.pro[:end]
    if fpr[-1] < limit:
        value = pro[-1]
        if interpolation == "linear":
            span = curve.fpr[end] - fpr[-1]
            value += (curve.pro[end] - value) * ((limit - fpr[-1]) / span)
        fpr, pro = np.r_[fpr, limit], np.r_[pro, value]
    # Normalize widths before multiplying, so a small but valid FPR cap still works.
    widths = np.diff(fpr) / limit
    heights = pro[:-1] if interpolation == "step" else (pro[:-1] + pro[1:]) / 2
    score = float(np.clip(np.sum(widths * heights), 0.0, 1.0))
    return score, Curve(fpr, pro)
