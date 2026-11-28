"""Run, package, and verify an evaluation audit."""

import argparse
import io
import json
from pathlib import Path
import os
import sys
from tempfile import NamedTemporaryFile

from . import __version__
from .audit import run_audit
from .data import load_study, pack_study
from .report import render_report


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="metricreplay", description="Audit model rank reversals on fixed anomaly score maps.")
    cli.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = cli.add_subparsers(dest="command", required=True)

    audit = commands.add_parser("audit", help="find all smallest rule combinations that reverse the ranking")
    audit.add_argument("study", type=Path, help="path to the study JSON")
    audit.add_argument("--json", type=Path, help="write the replay receipt to this path")
    audit.add_argument("--html", type=Path, help="write a self-contained HTML report to this path")
    audit.add_argument("--fail-on-flip", action="store_true", help="return 1 if a ranking reversal is found")

    verify = commands.add_parser("verify", help="rerun the study and verify the receipt")
    verify.add_argument("study", type=Path)
    verify.add_argument("receipt", type=Path)

    pack = commands.add_parser("pack", help="build a new study from a paired CSV of NumPy arrays")
    pack.add_argument("csv", type=Path)
    pack.add_argument("output", type=Path, help="new output directory")
    pack.add_argument("--name", default="Evaluation comparison")
    pack.add_argument("--left-label", default="A")
    pack.add_argument("--right-label", default="B")
    return cli


def atomic_text(path: Path, content: str) -> None:
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".metricreplay-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content.encode("utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def json_text(data: dict, *, sort_keys: bool = False) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=sort_keys) + "\n"


def run(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "pack":
        print(pack_study(args.csv, args.output, args.name, args.left_label, args.right_label))
        return 0

    study = load_study(args.study)
    if args.command == "verify":
        receipt = json.loads(args.receipt.read_text(encoding="utf-8-sig"))
        if json_text(receipt, sort_keys=True) == json_text(run_audit(study), sort_keys=True):
            print("Verified: the complete audit receipt was reproduced.")
            return 0
        print("Receipt mismatch: input, protocol, result, or runtime differs from the saved audit.", file=sys.stderr)
        return 1

    outputs = [path.resolve() for path in (args.json, args.html) if path is not None]
    if set(outputs) & {path.resolve() for path in study.source_files}:
        raise ValueError("report paths must not overwrite study inputs")
    if len(set(outputs)) != len(outputs):
        raise ValueError("JSON and HTML must use different output paths")

    receipt = run_audit(study)
    if args.html is None and args.json is None:
        sys.stdout.write(json_text(receipt))
    else:
        if args.json is not None:
            atomic_text(args.json, json_text(receipt))
        if args.html is not None:
            atomic_text(args.html, render_report(receipt))
        print(f"Audited {receipt['valid_combinations']} valid combinations ({receipt['outcome']}).")
        if receipt["witnesses"]:
            print(f"Minimum changes: {receipt['minimum_changes']}. Witnesses: {', '.join(receipt['witnesses'])}.")
    return int(args.fail_on_flip and receipt["outcome"] == "flip")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    try:
        return run()
    except (OSError, ValueError) as exc:
        print(f"metricreplay: {exc}", file=sys.stderr)
        return 2
