from __future__ import annotations

import argparse
import datetime as dt
import re

from icenet_sipn_south.metrics.sipn_contract import validate_group_name

_VALID_DIAGNOSTICS = frozenset({"1", "2", "3"})


def csv_arg(string: str) -> list:
    string = re.sub(r"^\'(.*)\'$", r"\1", string)
    csv_items = [item.strip() for item in string.split(",")]
    if not csv_items or any(not item for item in csv_items):
        raise argparse.ArgumentTypeError(
            "Diagnostics must be a non-empty comma-separated list from 1,2,3."
        )
    invalid = sorted(set(csv_items).difference(_VALID_DIAGNOSTICS))
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Unknown diagnostic(s): {', '.join(invalid)}. Choose only from 1,2,3."
        )
    if len(set(csv_items)) != len(csv_items):
        raise argparse.ArgumentTypeError("Diagnostics must not contain duplicates.")
    return csv_items


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Forecast lead time must be an integer."
        ) from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("Forecast lead time must be at least one day.")
    return parsed


def iso_date(value: str) -> str:
    try:
        return dt.date.fromisoformat(value).isoformat()
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Forecast initialisation date must use ISO format YYYY-MM-DD."
        ) from error


def group_name(value: str) -> str:
    try:
        return validate_group_name(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def diagnostic_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate the public SIPN South submission CLI arguments."""
    ap = argparse.ArgumentParser()
    ap.add_argument("pipeline_path", help="Path to the root IceNet-pipeline directory")
    ap.add_argument(
        "predict_name",
        help="Name of prediction (found under `pipeline/results/predict/`)",
    )
    ap.add_argument(
        "forecast_init_date",
        type=iso_date,
        help="SIPN forecast initialisation date in ISO format (must be 30 November)",
    )
    ap.add_argument(
        "--group-name",
        required=True,
        type=group_name,
        help=(
            "Required output attribution for the participating group or individual. "
            "The CLI validates filename safety only; it cannot verify submission authority."
        ),
    )

    ap.add_argument(
        "-d",
        "--diagnostics",
        help="Comma separated list of diagnostics to run, Options: `1,2,3`",
        type=csv_arg,
        default=["1", "2", "3"],
    )
    ap.add_argument(
        "-fl",
        "--forecast_leadtime",
        type=positive_int,
        default=None,
        help=(
            "Optional number of forecast days. If omitted, use the calendar-derived "
            "SIPN window (90 days, or 91 when the terminal February is a leap month)."
        ),
    )
    ap.add_argument(
        "-go",
        "--get-obs",
        default=False,
        action="store_true",
        help="Whether to include OSI-SAF observational data in plot/processing",
    )
    method_choices = ["ensemble", "mean"]
    ap.add_argument(
        "-m",
        "--method",
        default="ensemble",
        choices=method_choices,
        help="Whether to process individual ensemble members or the ensemble mean",
    )
    ap.add_argument(
        "-p",
        "--plot",
        default=False,
        action="store_true",
        help="Whether to display any plots being generated",
    )

    args = ap.parse_args(argv)
    return args
