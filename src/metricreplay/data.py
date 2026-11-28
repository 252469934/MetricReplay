"""Load aligned evaluation inputs and write portable study bundles."""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import dataclass
from decimal import Decimal, DecimalException
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np


@dataclass(frozen=True)
class Sample:
    id: str
    category: str
    mask: np.ndarray
    maps: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class Study:
    name: str
    models: tuple[str, str]
    samples: tuple[Sample, ...]
    inputs: dict
    baseline: dict
    target: dict
    forbidden: list[dict]
    margin: Decimal
    source_files: tuple[Path, ...]


_REQUIRED_FIELDS = {"schema_version", "name", "models", "masks", "samples", "geometry", "baseline", "target"}
_CSV_FIELDS = {"id", "category", "mask", "left", "right"}


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"{value} is not a finite JSON number")


def read_strict_json(path: Path, *, parse_float: Callable[[str], float | Decimal] = float) -> object:
    return json.loads(
        path.read_text(encoding="utf-8-sig"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
        parse_float=parse_float,
    )


def _text(value: object, description: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise ValueError(f"{description} must be nonempty text without edge whitespace or control characters")
    return value


def _sample_id(value: object) -> str:
    identifier = _text(value, "Sample ID")
    if "\\" in identifier or ":" in identifier or set(identifier.split("/")) & {"", ".", ".."}:
        raise ValueError(f"Invalid sample ID {identifier!r}. Use slash-separated relative ID components")
    return identifier


def _sha256(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    stream.seek(0)
    return digest.hexdigest()


def _array(raw: np.ndarray, description: str, *, is_mask: bool) -> np.ndarray:
    if raw.ndim != 2 or raw.size == 0:
        raise ValueError(f"{description} must be a nonempty 2D array")
    if is_mask:
        if raw.dtype.kind not in "biuf" or not ((raw == 0) | (raw == 1)).all():
            raise ValueError(f"{description} must contain only boolean or 0/1 values")
        raw = raw.astype(np.bool_, copy=False)
    elif raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError(f"{description} must contain finite real scores")
    elif raw.dtype.kind in "iu" and (int(raw.min()) < -(2 ** 53) or int(raw.max()) > 2 ** 53):
        rounded = raw.astype(np.float64)
        bounds = np.iinfo(raw.dtype)
        # Python compares float and integer bounds exactly before attempting the cast back.
        if (
            float(rounded.min()) < int(bounds.min)
            or float(rounded.max()) > int(bounds.max)
            or not np.array_equal(raw, rounded.astype(raw.dtype))
        ):
            raise ValueError(f"{description} contains integer scores not exactly representable as float64")
    elif raw.dtype.kind == "f" and raw.dtype.itemsize > np.dtype(np.float64).itemsize:
        # The evaluator converts scores to float64 before ordering thresholds.
        with np.errstate(over="ignore", under="ignore"):
            round_trip = raw.astype(np.float64).astype(raw.dtype)
        if not np.array_equal(raw, round_trip):
            raise ValueError(f"{description} contains floating-point scores not exactly representable as float64")
    raw.setflags(write=False)
    return raw


def _read_archive(path: Path, ids: tuple[str, ...], *, is_mask: bool) -> tuple[dict[str, np.ndarray], str]:
    if path.suffix.lower() != ".npz":
        raise ValueError(f"Expected an NPZ archive at {path}")
    try:
        with path.open("rb") as stream:
            initial = os.fstat(stream.fileno())
            digest = _sha256(stream)
            with ZipFile(stream) as archive:
                members = archive.namelist()
                actual = set(members)
                if len(members) != len(actual):
                    raise ValueError("the archive contains duplicate entries")
                expected = {f"{identifier}.npy" for identifier in ids}
                if actual != expected:
                    missing = ", ".join(repr(item) for item in sorted(expected - actual)[:5]) or "none"
                    extra = ", ".join(repr(item) for item in sorted(actual - expected)[:5]) or "none"
                    raise ValueError(f"entries differ from declared sample IDs (missing {missing}; extra {extra})")
                arrays = {}
                for identifier in ids:
                    with archive.open(f"{identifier}.npy") as member:
                        raw = np.lib.format.read_array(member, allow_pickle=False)
                        if member.read(1):
                            raise ValueError(f"array {identifier!r} has trailing data")
                    arrays[identifier] = _array(raw, f"Array {identifier!r}", is_mask=is_mask)
            final = os.fstat(stream.fileno())
            if (initial.st_size, initial.st_mtime_ns) != (final.st_size, final.st_mtime_ns):
                raise ValueError("the archive changed while it was being read")
    except (BadZipFile, EOFError, OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Could not load {path} ({error})") from error
    return arrays, digest


def _check_categories(counts: dict[str, tuple[bool, bool]]) -> None:
    for category, (positive, negative) in counts.items():
        if not positive or not negative:
            missing = "positive" if not positive else "background"
            raise ValueError(f"Category {category!r} needs at least one {missing} pixel")


def _record_mask(counts: dict[str, tuple[bool, bool]], category: str, mask: np.ndarray) -> None:
    positive, negative = counts.get(category, (False, False))
    counts[category] = positive or bool(mask.any()), negative or not bool(mask.all())


def _protocol_values(protocol: dict) -> dict:
    return {key: float(value) if isinstance(value, Decimal) else value for key, value in protocol.items()}


def load_study(path: Path) -> Study:
    """Load a study and check that both models cover the declared samples exactly."""
    try:
        config = read_strict_json(path, parse_float=Decimal)
    except (OSError, UnicodeError, ValueError, DecimalException) as error:
        raise ValueError(f"Could not read study {path} ({error})") from error
    if not isinstance(config, dict):
        raise ValueError("The study must be a JSON object")
    missing = _REQUIRED_FIELDS - config.keys()
    extra = config.keys() - _REQUIRED_FIELDS - {"forbidden", "margin"}
    if missing or extra:
        raise ValueError(f"Invalid study fields (missing {sorted(missing)}, unexpected {sorted(extra)})")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("Only study schema_version 1 is supported")
    if config["geometry"] != "full_frame":
        raise ValueError("geometry must declare full_frame for every score map and mask")
    name = _text(config["name"], "Study name")
    model_files = config["models"]
    if not isinstance(model_files, dict) or len(model_files) != 2:
        raise ValueError("models must map exactly two distinct labels to NPZ paths")
    left, right = (_text(label, "Model label") for label in model_files)
    samples = config["samples"]
    if not isinstance(samples, dict) or not samples:
        raise ValueError("samples must map at least one sample ID to its category")
    sample_categories = {_sample_id(key): _text(value, "Category") for key, value in samples.items()}
    if not isinstance(config["baseline"], dict) or not isinstance(config["target"], dict):
        raise ValueError("baseline and target must be protocol objects")
    forbidden = config.get("forbidden", [])
    if not isinstance(forbidden, list) or any(not isinstance(item, dict) for item in forbidden):
        raise ValueError("forbidden must be an array of protocol objects")
    raw_margin = config.get("margin", Decimal("1e-9"))
    if type(raw_margin) not in (int, Decimal):
        raise ValueError("margin must be a finite nonnegative number")
    margin = Decimal(raw_margin)
    if not margin.is_finite() or margin < 0 or not math.isfinite(float(margin)):
        raise ValueError("margin must be a finite nonnegative number")

    ids = tuple(sorted(sample_categories))
    mask_file = path.parent / _text(config["masks"], "Mask archive path")
    masks, masks_hash = _read_archive(mask_file, ids, is_mask=True)
    counts: dict[str, tuple[bool, bool]] = {}
    for identifier in ids:
        _record_mask(counts, sample_categories[identifier], masks[identifier])
    _check_categories(counts)

    left_file = path.parent / _text(model_files[left], f"Archive path for {left}")
    right_file = path.parent / _text(model_files[right], f"Archive path for {right}")
    left_arrays, left_hash = _read_archive(left_file, ids, is_mask=False)
    right_arrays, right_hash = _read_archive(right_file, ids, is_mask=False)
    records = tuple(
        Sample(identifier, sample_categories[identifier], masks[identifier], (left_arrays[identifier], right_arrays[identifier]))
        for identifier in ids
    )
    serialized_samples = json.dumps(sample_categories, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return Study(
        name=name,
        models=(left, right),
        samples=records,
        inputs={
            "geometry": "full_frame",
            "masks_sha256": masks_hash,
            "models_sha256": {left: left_hash, right: right_hash},
            "samples_sha256": hashlib.sha256(serialized_samples.encode("utf-8")).hexdigest(),
        },
        baseline=_protocol_values(config["baseline"]),
        target=_protocol_values(config["target"]),
        forbidden=[_protocol_values(protocol) for protocol in forbidden],
        margin=margin,
        source_files=tuple(file.resolve() for file in (path, mask_file, left_file, right_file)),
    )


def _read_npy(path: Path, *, is_mask: bool) -> np.ndarray:
    if path.suffix.lower() != ".npy":
        raise ValueError(f"Expected a standalone NPY array at {path}")
    try:
        with path.open("rb") as stream:
            raw = np.lib.format.read_array(stream, allow_pickle=False)
            if stream.read(1):
                raise ValueError("the file contains trailing data")
        return _array(raw, str(path), is_mask=is_mask)
    except (EOFError, OSError, ValueError) as error:
        raise ValueError(f"Could not load {path} ({error})") from error


def _write_arrays(
    csv_path: Path, stage: Path, archive_names: tuple[str, str, str],
) -> dict[str, str]:
    masks_name, left_name, right_name = archive_names
    samples: dict[str, str] = {}
    counts: dict[str, tuple[bool, bool]] = {}
    with (
        csv_path.open("r", encoding="utf-8-sig", newline="") as stream,
        ZipFile(stage / masks_name, "x", ZIP_DEFLATED) as masks,
        ZipFile(stage / left_name, "x", ZIP_DEFLATED) as left,
        ZipFile(stage / right_name, "x", ZIP_DEFLATED) as right,
    ):
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(_CSV_FIELDS) or set(fields) != _CSV_FIELDS:
            raise ValueError("CSV needs exactly the columns id, category, mask, left, right")
        for row in reader:
            try:
                if None in row:
                    raise ValueError("Row has more values than the header")
                identifier = _sample_id(row["id"])
                if identifier in samples:
                    raise ValueError(f"Duplicate sample ID {identifier!r}")
                category = _text(row["category"], "Category")
                for field, archive in (("mask", masks), ("left", left), ("right", right)):
                    input_path = csv_path.parent / _text(row[field], f"{field} array path")
                    array = _read_npy(input_path, is_mask=field == "mask")
                    if field == "mask":
                        _record_mask(counts, category, array)
                    with archive.open(f"{identifier}.npy", "w", force_zip64=True) as member:
                        np.lib.format.write_array(member, array, allow_pickle=False)
                samples[identifier] = category
            except ValueError as error:
                raise ValueError(f"CSV row ending on line {reader.line_num} is invalid ({error})") from error
    if not samples:
        raise ValueError("The CSV needs at least one sample")
    _check_categories(counts)
    return samples


def pack_study(csv_path: Path, output_dir: Path, name: str, left_label: str, right_label: str) -> Path:
    """Pack a CSV and standalone NPY inputs into an entirely new study directory."""
    name = _text(name, "Study name")
    left_label = _text(left_label, "Left model label")
    right_label = _text(right_label, "Right model label")
    if left_label == right_label:
        raise ValueError("Choose distinct model labels")
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"Output directory already exists at {output_dir}")
    archive_names = ("masks.npz", "left.npz", "right.npz")
    with tempfile.TemporaryDirectory(prefix=".metricreplay-", dir=output_dir.parent) as temp_dir:
        stage = Path(temp_dir)
        try:
            samples = _write_arrays(csv_path, stage, archive_names)
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            raise ValueError(f"Could not pack {csv_path} ({error})") from error
        baseline = {
            "resize": "bilinear",
            "connectivity": 4,
            "region_weighting": "region",
            "fpr_limit": 0.30,
            "interpolation": "linear",
        }
        study = {
            "schema_version": 1,
            "name": name,
            "models": {left_label: archive_names[1], right_label: archive_names[2]},
            "masks": archive_names[0],
            "samples": samples,
            "geometry": "full_frame",
            "baseline": baseline,
            "target": {**baseline, "fpr_limit": 0.05},
        }
        (stage / "study.json").write_text(json.dumps(study, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        output_dir.mkdir()
        moved = []
        try:
            for filename in (*archive_names, "study.json"):
                dest = output_dir / filename
                (stage / filename).rename(dest)
                moved.append(dest)
        except BaseException:
            for dest in moved:
                dest.unlink(missing_ok=True)
            output_dir.rmdir()
            raise
    return output_dir / "study.json"
