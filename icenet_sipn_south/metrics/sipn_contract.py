"""Pure validation and construction helpers for SIPN South submission files.

The helpers in this module deliberately do not depend on an IceNet forecast
loader.  That keeps the public submission contract testable with synthetic
arrays before a real forecast is produced or a NetCDF file is shared.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


_UNSAFE_GROUP_NAME_CHARS = re.compile(r"[\\/:*?\"<>|\x00-\x1f]")
_SIPN_REQUIRED_DATA_VARS = frozenset({"siconc", "areacello", "sftof"})


def validate_group_name(group_name: str | None) -> str:
    """Return a safe, explicit group identifier for SIPN output filenames.

    This validates a filename component; it does not establish whether a
    caller is authorised to submit on behalf of the named group.
    """
    if group_name is None:
        raise ValueError("A SIPN submission group name must be supplied explicitly.")

    cleaned = group_name.strip()
    if cleaned in {"", ".", ".."}:
        raise ValueError("SIPN submission group name must not be blank, '.' or '..'.")
    if _UNSAFE_GROUP_NAME_CHARS.search(cleaned):
        raise ValueError(
            "SIPN submission group name must not contain path separators, "
            "Windows-reserved filename characters, or control characters."
        )
    return cleaned


def validate_forecast_id(forecast_id: str | int) -> str:
    """Return the protocol's three-digit numeric forecast identifier."""
    identifier = str(forecast_id)
    if not identifier.isdecimal():
        raise ValueError("SIPN forecast ID must contain decimal digits only.")
    numeric_identifier = int(identifier)
    if not 1 <= numeric_identifier <= 999:
        raise ValueError("SIPN forecast ID must be in the inclusive range 001-999.")
    return str(numeric_identifier).zfill(3)


def sipn_south_daily_window(forecast_init_date: dt.date | str) -> pd.DatetimeIndex:
    """Return the calendar-derived December-to-February SIPN South window.

    SIPN South submissions start on 1 December after a 30 November forecast
    initialisation and end on the final day of February.  The derived range is
    therefore 90 days for a non-leap terminal February and 91 for a leap one.
    """
    init_date = pd.Timestamp(forecast_init_date).date()
    required_init_date = dt.date(init_date.year, 11, 30)
    if init_date != required_init_date:
        raise ValueError(
            "SIPN South submission forecasts must be initialised on 30 November; "
            f"received {init_date.isoformat()}."
        )

    start = pd.Timestamp(dt.date(init_date.year, 12, 1))
    end = pd.Timestamp(dt.date(init_date.year + 1, 2, 1)) + pd.offsets.MonthEnd(0)
    return pd.date_range(start=start, end=end, freq="D")


def validate_sipn_south_forecast_period(
    forecast_init_date: dt.date | str,
    forecast_end_date: dt.date | str,
) -> pd.DatetimeIndex:
    """Validate a forecast end date and return the required daily timestamps."""
    expected_times = sipn_south_daily_window(forecast_init_date)
    actual_end = pd.Timestamp(forecast_end_date).normalize()
    if actual_end != expected_times[-1]:
        raise ValueError(
            "SIPN South submission forecast period must end on "
            f"{expected_times[-1].date().isoformat()}; received "
            f"{actual_end.date().isoformat()}."
        )
    return expected_times


def build_diagnostic_3_dataset(
    *,
    siconc: xr.DataArray,
    longitude: Any,
    latitude: Any,
    xc: Any,
    yc: Any,
    land_mask: Any,
    time: pd.DatetimeIndex,
    proj4: str | None = None,
) -> xr.Dataset:
    """Build the SIPN-required Diagnostic 3 dataset from a forecast field.

    ``siconc`` is expected in percent with dimensions ``(time, yc, xc)`` or
    equivalent data ordered as ``(leadtime, yc, xc)``.  Geographic coordinate
    arrays and the land mask must match its two spatial dimensions.
    """
    values = np.asarray(siconc.data)
    if values.ndim != 3:
        raise ValueError(
            "Diagnostic 3 sea-ice concentration must be three-dimensional."
        )
    if values.shape[0] != len(time):
        raise ValueError(
            "Diagnostic 3 time length must match the SIPN submission window: "
            f"{values.shape[0]} values for {len(time)} dates."
        )

    spatial_shape = values.shape[1:]
    safe_longitude = np.array(longitude, copy=True)
    latitude_values = np.asarray(latitude)
    land_mask_values = np.asarray(land_mask, dtype=bool)
    for name, array in {
        "longitude": safe_longitude,
        "latitude": latitude_values,
        "land mask": land_mask_values,
    }.items():
        if array.shape != spatial_shape:
            raise ValueError(
                f"Diagnostic 3 {name} shape {array.shape} does not match "
                f"sea-ice concentration spatial shape {spatial_shape}."
            )

    # Avoid mutating the forecast's longitude coordinate while normalising it
    # into the [0, 360) convention expected by SIPN longitude bins.
    safe_longitude = np.mod(safe_longitude, 360.0)
    areacello = np.full(spatial_shape, 25 * 25 * 1e6, dtype=float)
    sftof = np.where(land_mask_values, 0.0, 100.0)

    dataset = xr.Dataset(
        data_vars={
            "siconc": (
                ("time", "yc", "xc"),
                values,
                {
                    "units": "%",
                    "long_name": "Sea-ice area fraction",
                    "standard_name": "sea_ice_area_fraction",
                    "coordinates": "longitude latitude",
                },
            ),
            "areacello": (
                ("yc", "xc"),
                areacello,
                {
                    "units": "m2",
                    "long_name": "Ocean Grid-Cell Area",
                },
            ),
            "sftof": (
                ("yc", "xc"),
                sftof,
                {
                    "units": "%",
                    "long_name": "Sea Area Fraction",
                    "standard_name": "sea_area_fraction",
                },
            ),
        },
        coords={
            "time": time,
            "xc": np.asarray(xc),
            "yc": np.asarray(yc),
            "latitude": (
                ("yc", "xc"),
                latitude_values,
                {
                    "units": "degrees_north",
                    "long_name": "Latitude",
                    "standard_name": "latitude",
                },
            ),
            "longitude": (
                ("yc", "xc"),
                safe_longitude,
                {
                    "units": "degrees_east",
                    "long_name": "Longitude",
                    "standard_name": "longitude",
                },
            ),
        },
    )
    dataset["xc"].attrs = {
        "units": "m",
        "long_name": "x-coordinate in Lambert Azimuthal Equal Area projection",
    }
    dataset["yc"].attrs = {
        "units": "m",
        "long_name": "y-coordinate in Lambert Azimuthal Equal Area projection",
    }
    dataset.attrs["projection"] = "Lambert Azimuthal Equal Area"
    if proj4:
        dataset.attrs["proj4"] = proj4

    validate_diagnostic_3_dataset(dataset, time)
    return dataset


def validate_diagnostic_3_dataset(
    dataset: xr.Dataset, expected_times: pd.DatetimeIndex
) -> None:
    """Raise ``ValueError`` unless a dataset meets the SIPN Diagnostic 3 contract."""
    missing = _SIPN_REQUIRED_DATA_VARS.difference(dataset.data_vars)
    if missing:
        raise ValueError(
            "Diagnostic 3 dataset is missing required data variables: "
            f"{', '.join(sorted(missing))}."
        )

    expected_spatial_dims = ("yc", "xc")
    if dataset["siconc"].dims != ("time", *expected_spatial_dims):
        raise ValueError("Diagnostic 3 siconc dimensions must be (time, yc, xc).")
    for name in ("areacello", "sftof", "latitude", "longitude"):
        if name not in dataset:
            raise ValueError(f"Diagnostic 3 dataset is missing required {name} field.")
        if dataset[name].dims != expected_spatial_dims:
            raise ValueError(
                f"Diagnostic 3 {name} dimensions must be (yc, xc), got "
                f"{dataset[name].dims}."
            )

    actual_times = pd.DatetimeIndex(dataset["time"].values)
    if not actual_times.equals(pd.DatetimeIndex(expected_times)):
        raise ValueError(
            "Diagnostic 3 time coordinate must exactly match the daily SIPN "
            "submission window."
        )

    required_attrs = {
        "siconc": {"units": "%"},
        "areacello": {"units": "m2"},
        "sftof": {"units": "%"},
        "latitude": {"units": "degrees_north", "standard_name": "latitude"},
        "longitude": {"units": "degrees_east", "standard_name": "longitude"},
    }
    for name, attrs in required_attrs.items():
        for key, expected_value in attrs.items():
            if dataset[name].attrs.get(key) != expected_value:
                raise ValueError(
                    f"Diagnostic 3 {name} attribute {key!r} must be {expected_value!r}."
                )

    # xarray moves CF's ``coordinates`` attribute into ``encoding`` when it
    # decodes a NetCDF file, so support both the in-memory and decoded forms.
    coordinates = dataset["siconc"].attrs.get(
        "coordinates", dataset["siconc"].encoding.get("coordinates")
    )
    if coordinates != "longitude latitude":
        raise ValueError(
            "Diagnostic 3 siconc coordinate association must be 'longitude latitude'."
        )

    if dataset["siconc"].shape[1:] != dataset["areacello"].shape:
        raise ValueError("Diagnostic 3 grid-cell area shape must match siconc.")
    if dataset["siconc"].shape[1:] != dataset["sftof"].shape:
        raise ValueError("Diagnostic 3 ocean-fraction shape must match siconc.")

    _validate_finite_range(
        "Diagnostic 3 latitude", dataset["latitude"].values, minimum=-90.0, maximum=90.0
    )
    _validate_finite_range(
        "Diagnostic 3 longitude",
        dataset["longitude"].values,
        minimum=0.0,
        maximum=360.0,
        maximum_inclusive=False,
    )
    _validate_finite_range(
        "Diagnostic 3 ocean fraction",
        dataset["sftof"].values,
        minimum=0.0,
        maximum=100.0,
    )

    areacello = np.asarray(dataset["areacello"].values)
    if not np.isfinite(areacello).all() or (areacello <= 0.0).any():
        raise ValueError(
            "Diagnostic 3 grid-cell area must be finite and strictly positive."
        )

    ocean_cells = np.asarray(dataset["sftof"].values) > 0.0
    ocean_siconc = np.asarray(dataset["siconc"].values)[:, ocean_cells]
    _validate_finite_range(
        "Diagnostic 3 sea-ice concentration over ocean cells",
        ocean_siconc,
        minimum=0.0,
        maximum=100.0,
    )


def _validate_finite_range(
    name: str,
    values: Any,
    *,
    minimum: float,
    maximum: float,
    maximum_inclusive: bool = True,
) -> None:
    """Validate that all values are finite and inside a declared physical range."""
    array = np.asarray(values)
    valid_upper_bound = array <= maximum if maximum_inclusive else array < maximum
    if (
        not np.isfinite(array).all()
        or (array < minimum).any()
        or not valid_upper_bound.all()
    ):
        maximum_operator = "<=" if maximum_inclusive else "<"
        raise ValueError(
            f"{name} must be finite and satisfy {minimum} <= value {maximum_operator} {maximum}."
        )
