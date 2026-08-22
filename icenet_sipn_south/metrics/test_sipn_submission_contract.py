"""Synthetic regression tests for the SIPN submission CLI and Diagnostic 3.

These tests intentionally avoid a real IceNet forecast, remote data, or HPC.
They exercise the public argument boundary, calendar-derived season contract,
in-memory export construction, and (when NetCDF4 is installed) file round-trip.
"""

from __future__ import annotations

import datetime as dt
import types

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from icenet_sipn_south.cli import diagnostic_args
from icenet_sipn_south.metrics import sipn_outputs
from icenet_sipn_south.metrics.sipn_contract import (
    build_diagnostic_3_dataset,
    sipn_south_daily_window,
    validate_diagnostic_3_dataset,
    validate_forecast_id,
    validate_sipn_south_forecast_period,
)


def _cli_args(*extra: str) -> list[str]:
    return [
        "pipeline",
        "fc.2024-11-30_south",
        "2024-11-30",
        "--group-name",
        "Zereo0317",
        *extra,
    ]


def _diagnostic_3_dataset(
    init_date: str = "2024-11-30",
) -> tuple[xr.Dataset, pd.DatetimeIndex]:
    times = sipn_south_daily_window(init_date)
    values = np.full((len(times), 2, 3), 50.0)
    siconc = xr.DataArray(values, dims=("time", "yc", "xc"))
    return (
        build_diagnostic_3_dataset(
            siconc=siconc,
            longitude=np.array([[-5.0, 0.0, 5.0], [170.0, 180.0, 355.0]]),
            latitude=np.array([[-70.0, -70.0, -70.0], [-71.0, -71.0, -71.0]]),
            xc=np.array([-25.0, 0.0, 25.0]) * 1000.0,
            yc=np.array([-25.0, 0.0]) * 1000.0,
            land_mask=np.array([[True, False, False], [False, True, False]]),
            time=times,
            proj4="+proj=laea +lat_0=-90",
        ),
        times,
    )


class TestSubmissionCli:
    def test_default_diagnostics_are_strings_and_method_is_ensemble(self):
        args = diagnostic_args(_cli_args())
        assert args.diagnostics == ["1", "2", "3"]
        assert args.method == "ensemble"
        assert args.forecast_leadtime is None

    @pytest.mark.parametrize(
        "extra",
        [
            ("--diagnostics", ""),
            ("--diagnostics", "1,,3"),
            ("--diagnostics", "1,4"),
            ("--diagnostics", "1,1"),
            ("--forecast-leadtime", "0"),
            ("--forecast-leadtime", "-1"),
            ("--group-name", "   "),
            ("--group-name", "."),
            ("--group-name", "../not-a-group"),
            ("--group-name", "not\\a-group"),
        ],
    )
    def test_rejects_invalid_submission_inputs(self, extra):
        args = _cli_args(*extra)
        with pytest.raises(SystemExit):
            diagnostic_args(args)

    def test_requires_explicit_group_name(self):
        with pytest.raises(SystemExit):
            diagnostic_args(["pipeline", "prediction", "2024-11-30"])

    def test_library_does_not_fall_back_to_bas_identity(self):
        with pytest.raises(ValueError, match="must be supplied explicitly"):
            sipn_outputs.SIPNSouthOutputs(
                prediction_pipeline_path="pipeline",
                prediction_name="prediction",
                forecast_init_date="2024-11-30",
            )

    @pytest.mark.parametrize(
        ("init_date", "leadtime"),
        [
            ("2024-11-29", None),
            ("2024-11-30", 89),
            ("2024-11-30", 91),
            ("2024-11-30", 90.5),
            ("2024-11-30", True),
        ],
    )
    def test_library_rejects_wrong_sipn_submission_window_before_loading_pipeline(
        self, init_date, leadtime
    ):
        with pytest.raises(ValueError):
            sipn_outputs.SIPNSouthOutputs(
                prediction_pipeline_path="pipeline",
                prediction_name="prediction",
                forecast_init_date=init_date,
                forecast_leadtime=leadtime,
                group_name="Zereo0317",
            )

    def test_rejects_invalid_initialisation_date_format(self):
        with pytest.raises(SystemExit):
            diagnostic_args(
                [
                    "pipeline",
                    "prediction",
                    "30-11-2024",
                    "--group-name",
                    "Zereo0317",
                ]
            )

    def test_main_dispatches_default_diagnostics_and_forwards_group(
        self, monkeypatch, tmp_path
    ):
        calls = []
        constructed = {}

        class FakeOutputs:
            def __init__(self, **kwargs):
                constructed.update(kwargs)

            def diagnostic_1(self, method):
                calls.append(("1", method))

            def diagnostic_2(self, method):
                calls.append(("2", method))

            def diagnostic_3(self, method):
                calls.append(("3", method))

        monkeypatch.setattr(sipn_outputs, "SIPNSouthOutputs", FakeOutputs)
        sipn_outputs.main(
            [
                str(tmp_path),
                "prediction",
                "2024-11-30",
                "--group-name",
                "Zereo0317",
            ]
        )

        assert constructed["group_name"] == "Zereo0317"
        assert calls == [
            ("1", "ensemble"),
            ("2", "ensemble"),
            ("3", "ensemble"),
        ]

    def test_main_runs_only_requested_diagnostics(self, monkeypatch, tmp_path):
        calls = []

        class FakeOutputs:
            def __init__(self, **kwargs):
                pass

            def diagnostic_1(self, method):
                calls.append("1")

            def diagnostic_2(self, method):
                calls.append("2")

            def diagnostic_3(self, method):
                calls.append("3")

        monkeypatch.setattr(sipn_outputs, "SIPNSouthOutputs", FakeOutputs)
        sipn_outputs.main(
            [
                str(tmp_path),
                "prediction",
                "2024-11-30",
                "--group-name",
                "Zereo0317",
                "--diagnostics",
                "1,3",
            ]
        )

        assert calls == ["1", "3"]


class TestSIPNCalendarContract:
    def test_non_leap_window_has_exactly_ninety_daily_steps(self):
        window = sipn_south_daily_window("2024-11-30")
        assert len(window) == 90
        assert window[0] == pd.Timestamp("2024-12-01")
        assert window[-1] == pd.Timestamp("2025-02-28")
        assert (window[1:] - window[:-1]).days.tolist() == [1] * 89

    def test_leap_terminal_february_has_ninety_one_daily_steps(self):
        window = sipn_south_daily_window(dt.date(2023, 11, 30))
        assert len(window) == 91
        assert window[-1] == pd.Timestamp("2024-02-29")

    @pytest.mark.parametrize(
        ("init_date", "end_date"),
        [
            ("2024-11-29", "2025-02-28"),
            ("2024-11-30", "2025-02-27"),
            ("2024-11-30", "2025-03-01"),
        ],
    )
    def test_rejects_wrong_initialisation_or_end_date(self, init_date, end_date):
        with pytest.raises(ValueError):
            validate_sipn_south_forecast_period(init_date, end_date)


class TestDiagnostic3Contract:
    @pytest.mark.parametrize(
        ("forecast_id", "expected"), [("1", "001"), (12, "012"), ("001", "001")]
    )
    def test_forecast_ids_are_numeric_and_three_digit_padded(
        self, forecast_id, expected
    ):
        assert validate_forecast_id(forecast_id) == expected

    @pytest.mark.parametrize(
        "forecast_id", ["", "0", "1000", "9999", "../1", "member-1"]
    )
    def test_rejects_unsafe_or_non_positive_forecast_ids(self, forecast_id):
        with pytest.raises(ValueError):
            validate_forecast_id(forecast_id)

    def test_builder_sets_required_fields_correct_units_and_does_not_mutate_longitude(
        self,
    ):
        source_longitude = np.array([[-5.0, 0.0, 5.0], [170.0, 180.0, 355.0]])
        times = sipn_south_daily_window("2024-11-30")
        siconc = xr.DataArray(np.ones((90, 2, 3)), dims=("time", "yc", "xc"))

        dataset = build_diagnostic_3_dataset(
            siconc=siconc,
            longitude=source_longitude,
            latitude=np.full((2, 3), -70.0),
            xc=np.array([-25.0, 0.0, 25.0]) * 1000.0,
            yc=np.array([-25.0, 0.0]) * 1000.0,
            land_mask=np.array([[True, False, False], [False, True, False]]),
            time=times,
        )

        assert set(dataset.data_vars) == {"siconc", "areacello", "sftof"}
        assert dataset["siconc"].dims == ("time", "yc", "xc")
        assert dataset["areacello"].dims == ("yc", "xc")
        assert dataset["sftof"].dims == ("yc", "xc")
        assert dataset["siconc"].attrs["coordinates"] == "longitude latitude"
        assert dataset["latitude"].attrs["units"] == "degrees_north"
        assert dataset["longitude"].attrs["units"] == "degrees_east"
        np.testing.assert_array_equal(source_longitude[0], [-5.0, 0.0, 5.0])
        np.testing.assert_allclose(dataset["longitude"].values[0], [355.0, 0.0, 5.0])
        np.testing.assert_allclose(dataset["areacello"].values, 625e6)
        np.testing.assert_allclose(
            dataset["sftof"].values, [[0.0, 100.0, 100.0], [100.0, 0.0, 100.0]]
        )
        validate_diagnostic_3_dataset(dataset, times)

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda dataset: dataset["latitude"].attrs.update(units="degrees_east"),
            lambda dataset: dataset["siconc"].attrs.update(
                coordinates="latitude longitude"
            ),
            lambda dataset: dataset.drop_vars("sftof"),
        ],
    )
    def test_validator_rejects_invalid_required_metadata(self, mutate):
        dataset, times = _diagnostic_3_dataset()
        result = mutate(dataset)
        if result is not None:
            dataset = result
        with pytest.raises(ValueError):
            validate_diagnostic_3_dataset(dataset, times)

    def test_validator_rejects_missing_or_extra_daily_steps(self):
        dataset, times = _diagnostic_3_dataset()
        truncated = dataset.isel(time=slice(None, -1))
        with pytest.raises(ValueError):
            validate_diagnostic_3_dataset(truncated, times)

    @pytest.mark.parametrize(
        "mutate",
        [
            lambda dataset: dataset["siconc"].values.__setitem__((0, 0, 1), 100.1),
            lambda dataset: dataset["latitude"].values.__setitem__((0, 0), -90.1),
            lambda dataset: dataset["longitude"].values.__setitem__((0, 0), 360.0),
            lambda dataset: dataset["areacello"].values.__setitem__((0, 0), 0.0),
            lambda dataset: dataset["sftof"].values.__setitem__((0, 0), 100.1),
        ],
    )
    def test_validator_rejects_invalid_physical_payload(self, mutate):
        dataset, times = _diagnostic_3_dataset()
        mutate(dataset)
        with pytest.raises(ValueError):
            validate_diagnostic_3_dataset(dataset, times)

    def test_diagnostic_3_mean_export_uses_real_integration_path_without_source_mutation(
        self, monkeypatch
    ):
        window = sipn_south_daily_window("2024-11-30")
        source_longitude = np.array([[-5.0, 0.0, 5.0], [170.0, 180.0, 355.0]])
        mean_fraction = np.full((1, len(window), 2, 3), 0.25)
        ensemble_fraction = np.stack(
            [
                np.full((1, 2, 3, len(window)), 0.10),
                np.full((1, 2, 3, len(window)), 0.80),
            ]
        )
        forecast = xr.Dataset(
            data_vars={
                "sic_mean": (("time", "leadtime", "yc", "xc"), mean_fraction),
                "sic": (
                    ("ensemble", "time", "yc", "xc", "leadtime"),
                    ensemble_fraction,
                ),
            },
            coords={
                "time": [pd.Timestamp("2024-11-30")],
                "leadtime": np.arange(1, len(window) + 1),
                "ensemble": [0, 1],
                "yc": [-25.0, 0.0],
                "xc": [-25.0, 0.0, 25.0],
                "lat": (("yc", "xc"), np.full((2, 3), -70.0)),
                "lon": (("yc", "xc"), source_longitude.copy()),
            },
        )
        captured = []

        class FakeMasks:
            def __init__(self, **kwargs):
                pass

            def get_land_mask(self):
                return np.array([[True, False, False], [False, True, False]])

        reference = types.SimpleNamespace(
            Lambert_Azimuthal_Grid=types.SimpleNamespace(
                attrs={"proj4_string": "+proj=laea +lat_0=-90"}
            )
        )
        obj = sipn_outputs.SIPNSouthOutputs.__new__(sipn_outputs.SIPNSouthOutputs)
        obj.xarr_ = forecast
        obj.north = False
        obj.south = True
        obj.forecast_init_date = "2024-11-30"
        obj.forecast_init_date_dt = dt.date(2024, 11, 30)
        obj.forecast_start_date = pd.Timestamp("2024-12-01")
        obj.forecast_end_date = pd.Timestamp("2025-02-28")
        obj.save_diagnostic_3 = lambda **kwargs: captured.append(kwargs)
        monkeypatch.setattr(sipn_outputs, "Masks", FakeMasks)
        monkeypatch.setattr(sipn_outputs, "get_refsic", lambda *args: "reference.nc")
        monkeypatch.setattr(sipn_outputs.xr, "open_dataset", lambda *args: reference)

        obj.diagnostic_3(method="mean")

        assert len(captured) == 1
        output = captured[0]["xarr"]
        assert captured[0]["forecast_id"] == "1"
        np.testing.assert_allclose(output["siconc"].values, 25.0)
        np.testing.assert_array_equal(forecast["lon"].values, source_longitude)
        validate_diagnostic_3_dataset(output, window)

    def test_save_diagnostic_3_round_trip_preserves_contract_and_filename(
        self, tmp_path
    ):
        pytest.importorskip("netCDF4")
        dataset, window = _diagnostic_3_dataset()
        obj = sipn_outputs.SIPNSouthOutputs.__new__(sipn_outputs.SIPNSouthOutputs)
        obj.group_name = "Zereo0317"
        obj.forecast_init_date_dt = dt.date(2024, 11, 30)
        obj.forecast_start_date = pd.Timestamp("2024-12-01")
        obj.forecast_end_date = pd.Timestamp("2025-02-28")

        obj.save_diagnostic_3(dataset, descr="concentration", output_dir=tmp_path)

        output_path = (
            tmp_path / "netcdf" / "Zereo0317_001_20241201-20250228_concentration.nc"
        )
        assert output_path.is_file()
        with xr.open_dataset(output_path, engine="netcdf4") as persisted:
            validate_diagnostic_3_dataset(persisted, window)
            assert persisted["siconc"].encoding["coordinates"] == "longitude latitude"
        with xr.open_dataset(
            output_path, engine="netcdf4", decode_coords=False
        ) as raw_persisted:
            assert raw_persisted["siconc"].attrs["coordinates"] == "longitude latitude"
