"""Integrate AU-PRO with rational arithmetic for close comparisons."""

from collections.abc import Sequence
from fractions import Fraction

import numpy as np
from scipy.ndimage import find_objects

from .metrics import label_regions, resize_score_map
from .protocol import Protocol


def integer_sum(counts: np.ndarray) -> int:
    if counts.size * int(counts.max(initial=0)) <= np.iinfo(np.int64).max:
        return int(counts.sum(dtype=np.int64))
    return sum(map(int, counts))


def region_area(scores: np.ndarray, background: np.ndarray, cap: Fraction, interpolation: str) -> Fraction:
    # Work in units of false-positive pixels. The two counts are the ends
    # of the threshold event at which each foreground pixel joins the curve.
    after = background.size - np.searchsorted(background, scores, side="left")
    last_full_count = cap.numerator // cap.denominator
    complete = after <= last_full_count
    area = int(np.count_nonzero(complete)) * cap

    if interpolation == "step":
        area -= integer_sum(after[complete])
    else:
        before = background.size - np.searchsorted(background, scores, side="right")
        area -= Fraction(integer_sum(before[complete]) + integer_sum(after[complete]), 2)
        # At most one threshold event with background pixels straddles the cap.
        partial = (before <= last_full_count) & ~complete
        if np.any(partial):
            event = int(np.argmax(partial))
            begin, end = int(before[event]), int(after[event])
            area += int(np.count_nonzero(partial)) * (cap - begin) ** 2 / (2 * (end - begin))

    return area / (cap * scores.size)


def exact_score(maps: Sequence[np.ndarray], masks: Sequence[np.ndarray], protocol: Protocol) -> Fraction:
    """Score the same resized maps over an exact decimal FPR limit."""
    aligned = [resize_score_map(values, mask.shape, protocol.resize) for values, mask in zip(maps, masks)]
    background = np.concatenate([values[~mask] for values, mask in zip(aligned, masks)])
    background.sort()
    cap = Fraction(str(protocol.fpr_limit)) * background.size
    components = label_regions(masks, protocol.connectivity)

    total = Fraction()
    units = 0
    for values, (labels, count) in zip(aligned, components):
        if count == 0:
            continue
        image_total = Fraction()
        for region, bounds in enumerate(find_objects(labels), start=1):
            scores = values[bounds][labels[bounds] == region]
            image_total += region_area(scores, background, cap, protocol.interpolation)
        if protocol.region_weighting == "region":
            total += image_total
            units += count
        else:
            total += image_total / count
            units += 1
    return total / units
