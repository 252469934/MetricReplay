"""Regenerate the synthetic AU-PRO example, with analytically known results."""

from pathlib import Path

import numpy as np


def make_fixture(path: Path) -> None:
    first = np.zeros((4, 13), dtype=bool)
    first[1, 2] = True
    second = np.zeros_like(first)
    second[1, [1, 5, 9]] = True
    masks = {"one-defect": first, "three-defects": second}

    def maps(false_positives: dict[str, list[int]]) -> dict[str, np.ndarray]:
        result = {}
        backgrounds = np.arange(100, 0, -1, dtype=np.float64)
        position = 0
        for key, mask in masks.items():
            values = np.empty_like(mask, dtype=np.float64)
            size = int(np.count_nonzero(~mask))
            values[~mask] = backgrounds[position:position + size]
            # Placing a positive between integer levels sets its exact FPR of entry.
            values[mask] = 100.5 - np.array(false_positives[key])
            result[key] = values
            position += size
        return result

    np.savez_compressed(path / "masks.npz", **masks)
    np.savez_compressed(path / "a.npz", **maps({"one-defect": [10], "three-defects": [1, 1, 1]}))
    np.savez_compressed(path / "b.npz", **maps({"one-defect": [0], "three-defects": [20, 20, 20]}))


if __name__ == "__main__":
    make_fixture(Path(__file__).resolve().parent / "joint_flip")
