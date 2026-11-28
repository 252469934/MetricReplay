"""Declare the finite AU-PRO protocol space and its admissibility rules."""

from dataclasses import dataclass
import math


OPTIONS = {
    "resize": ("nearest", "bilinear"),
    "connectivity": (4, 8),
    "region_weighting": ("region", "image"),
    "fpr_limit": None,
    "interpolation": ("linear", "step"),
}


def check_fields(values: dict, *, partial: bool = False) -> dict:
    if not isinstance(values, dict):
        raise ValueError("each protocol or forbidden pattern must be a JSON object")
    unknown = values.keys() - OPTIONS.keys()
    if unknown:
        raise ValueError(f"unknown protocol field(s): {', '.join(sorted(unknown))}")
    if partial and not values:
        raise ValueError("a forbidden pattern must include at least one field")
    missing = OPTIONS.keys() - values.keys()
    if missing and not partial:
        raise ValueError(f"missing protocol field(s): {', '.join(sorted(missing))}")

    checked = {}
    for field, value in values.items():
        if field == "fpr_limit":
            if type(value) not in (int, float) or not 0 < value <= 1 or not math.isfinite(value):
                raise ValueError("fpr_limit must be a number in (0, 1]")
            checked[field] = float(value)
        else:
            allowed = OPTIONS[field]
            if type(value) is not type(allowed[0]) or value not in allowed:
                raise ValueError(f"{field} must be one of {allowed}")
            checked[field] = value
    return checked


@dataclass(frozen=True)
class Protocol:
    resize: str
    connectivity: int
    region_weighting: str
    fpr_limit: float
    interpolation: str

    @classmethod
    def parse(cls, values: dict) -> "Protocol":
        return cls(**check_fields(values))

    def curve_key(self) -> tuple[str, int, str]:
        return self.resize, self.connectivity, self.region_weighting
