"""Unit tests for :mod:`icenet_sipn_south.metrics.sipn_outputs`.

Regression tests for a bug in ``save_diagnostic_1`` and ``save_diagnostic_2``:
both methods used to format each value to 4 decimal places as a *string*
(``f"{x:.4f}"``) and then immediately cast the result back to ``float``
(``.astype(float)``) before calling ``to_csv``. Since floats don't carry
trailing zeroes, that cast discarded the formatting -- pandas' ``to_csv``
then re-serialized the float column from scratch, producing e.g. ``1.0``
instead of ``1.0000`` and ``0.01`` instead of ``0.0100``.

This violates the SIPN South submission spec ("Numbers must be rounded to
four decimal digits and trailing zeroes must be included" -- see the
Diagnostics 1/2 format requirements in the official call for contributions,
e.g. https://fmassonn.github.io/sipn-south.github.io/doc/2024-2025/SIPNSouth_2024-2025_call.pdf),
which both Diagnostic 1 and Diagnostic 2 text files must satisfy (Diagnostic 2
explicitly follows "the same requirements as diagnostic 1"). Diagnostic 3 is
unaffected -- it writes NetCDF, not CSV/text.

These tests read the written file back as plain text (not through pandas)
so that the test itself cannot make the same float-round-trip mistake it is
meant to catch.
"""

import numpy as np
import xarray as xr

from icenet_sipn_south.metrics.sipn_outputs import SIPNSouthOutputs


def _bare_outputs(tmp_path, group_name="TESTGROUP"):
    """A minimal ``SIPNSouthOutputs`` instance for exercising the CSV writers.

    ``save_diagnostic_1``/``save_diagnostic_2`` only touch ``self.group_name``,
    ``self.forecast_start_date``/``self.forecast_end_date`` (via
    ``get_date_range``/``get_output_dir``), ``self.get_output_dir()`` and
    ``self.make_output_dir()`` -- none of which require the full
    ``icenet-pipeline`` prediction setup that the real ``__init__`` needs.
    Bypassing ``__init__`` with ``object.__new__`` keeps the test fast and
    focused on the CSV-writing logic under test.
    """
    obj = object.__new__(SIPNSouthOutputs)
    obj.group_name = group_name
    obj.forecast_start_date = "2024-12-01"
    obj.forecast_end_date = "2025-02-28"
    return obj


class TestDiagnostic1TrailingZeros:
    """Diagnostic 1 CSV output must keep 4-decimal trailing zeroes."""

    def test_save_diagnostic_1_preserves_trailing_zeros(self, tmp_path):
        values = [0.01, 1.0, 12.3, 0.0]
        sia = xr.DataArray(
            np.array(values, dtype=float),
            dims=("day",),
            coords={"day": np.arange(len(values))},
            name="sea_ice_area_daily_mean",
        )

        obj = _bare_outputs(tmp_path)
        obj.save_diagnostic_1(
            sia,
            column_name="sea_ice_area_daily_mean",
            descr="total-area",
            forecast_id="001",
            output_dir=tmp_path,
        )

        out_file = (
            tmp_path / "txt" / "TESTGROUP_001_20241201-20250228_total-area.txt"
        )
        assert out_file.exists()

        # Read the raw bytes back as text -- deliberately not via pandas --
        # so a float round-trip in the test itself can't mask the bug.
        raw_text = out_file.read_text()
        assert raw_text == "0.0100,1.0000,12.3000,0.0000\n"

        fields = raw_text.strip().split(",")
        assert fields == ["0.0100", "1.0000", "12.3000", "0.0000"]


class TestDiagnostic2TrailingZeros:
    """Diagnostic 2 CSV output must keep 4-decimal trailing zeroes."""

    def test_save_diagnostic_2_preserves_trailing_zeros(self, tmp_path):
        values = [0.01, 1.0, 12.3, 0.0]
        sia_binned = xr.DataArray(
            np.array(values, dtype=float).reshape(1, -1),
            dims=("bins", "day"),
            coords={"bins": [0], "day": np.arange(len(values))},
            name="sea_ice_area_binned_daily_mean",
        )

        obj = _bare_outputs(tmp_path)
        obj.save_diagnostic_2(
            sia_binned,
            descr="regional-area",
            forecast_id="001",
            output_dir=tmp_path,
        )

        out_file = (
            tmp_path / "txt" / "TESTGROUP_001_20241201-20250228_regional-area.txt"
        )
        assert out_file.exists()

        raw_text = out_file.read_text()
        assert raw_text == "0.0100,1.0000,12.3000,0.0000\n"

        fields = raw_text.strip().split(",")
        assert fields == ["0.0100", "1.0000", "12.3000", "0.0000"]
