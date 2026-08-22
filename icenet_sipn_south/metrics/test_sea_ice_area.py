"""Unit tests for :mod:`icenet_sipn_south.metrics.sea_ice_area`.

Addresses https://github.com/icenet-ai/icenet-sipn-south/issues/4 ("Add unit testing"),
which asks for coverage of the core diagnostic methods without requiring full
coverage. These tests focus on ``_compute_sea_ice_area`` and
``_compute_binned_sea_ice_area`` -- the two methods that actually implement the
SIPN South Diagnostic 1 / Diagnostic 2 calculations -- since they are pure
functions of their arguments (they read no other instance state) and can be
tested with small synthetic grids instead of real forecast/observation data.
"""

import numpy as np
import pytest
import xarray as xr

from icenet_sipn_south.metrics.sea_ice_area import SeaIceArea


@pytest.fixture
def sia():
    """A bare ``SeaIceArea`` instance.

    ``_compute_sea_ice_area`` and ``_compute_binned_sea_ice_area`` don't touch
    ``self`` beyond calling each other, so instantiating the mixin directly
    (rather than the full ``SIPNSouthOutputs``, which needs a real
    ``icenet-pipeline`` prediction on disk) is sufficient here.
    """
    return SeaIceArea()


def _sic(values):
    """Build a minimal (yc, xc) sea-ice-concentration DataArray from a 2D array."""
    return xr.DataArray(np.asarray(values, dtype=float), dims=("yc", "xc"))


class TestComputeSeaIceArea:
    """Diagnostic 1: total Sea Ice Area for a single day/field."""

    def test_full_coverage_default_grid_cell(self, sia):
        # 4x4 grid, every cell at SIC=1.0 (100%): 16 cells * 625 km^2 default
        # grid cell / 1e6 = 0.01 (in 10^6 km^2, the unit SIPN South requires).
        result = sia._compute_sea_ice_area(_sic(np.ones((4, 4))))
        assert float(result) == pytest.approx(16 * 625 / 1e6)

    def test_all_cells_below_threshold_gives_zero(self, sia):
        # Every cell under the default 0.15 threshold should be masked out
        # entirely, not contribute a partial amount.
        result = sia._compute_sea_ice_area(_sic(np.full((4, 4), 0.10)))
        assert float(result) == pytest.approx(0.0)

    def test_threshold_is_inclusive_at_the_boundary(self, sia):
        # A cell exactly at the threshold (0.15) must be counted, not excluded --
        # the implementation masks with `sic.where(sic >= threshold)`.
        result = sia._compute_sea_ice_area(_sic([[0.15, 0.05]]), threshold=0.15)
        expected_km2 = 0.15 * 625
        assert float(result) == pytest.approx(expected_km2 / 1e6)

    def test_area_is_concentration_weighted_not_binary_extent(self, sia):
        # SIPN South Diagnostic 1 is Sea Ice AREA, which sums the *fractional*
        # concentration of each included cell -- not Sea Ice EXTENT, which
        # would count each included cell as a full cell regardless of its
        # concentration. This test would fail if the implementation were ever
        # accidentally changed to binary/extent-style counting.
        result = sia._compute_sea_ice_area(
            _sic([[0.5, 0.3], [0.9, 0.1]]), threshold=0.15
        )
        # 0.1 is below threshold and excluded; the rest sum their own values.
        expected_km2 = (0.5 + 0.3 + 0.9) * 625
        assert float(result) == pytest.approx(expected_km2 / 1e6)

    def test_custom_grid_cell_area_is_applied(self, sia):
        result = sia._compute_sea_ice_area(_sic(np.ones((2, 2))), grid_cell_area=100)
        assert float(result) == pytest.approx(4 * 100 / 1e6)

    def test_ensemble_dimension_is_preserved_not_summed_over(self, sia):
        # `valid_dims` explicitly excludes "ensemble" so that a per-ensemble-
        # member breakdown survives the reduction, instead of being collapsed
        # into a single cross-ensemble total.
        data = np.ones((2, 3, 3))  # (ensemble, yc, xc), full coverage
        sic = xr.DataArray(data, dims=("ensemble", "yc", "xc"))
        result = sia._compute_sea_ice_area(sic)
        assert result.dims == ("ensemble",)
        expected_per_member = 9 * 625 / 1e6
        np.testing.assert_allclose(
            result.values, [expected_per_member, expected_per_member]
        )


class TestComputeBinnedSeaIceArea:
    """Diagnostic 2: Sea Ice Area binned by 10-degree longitude sectors."""

    def test_output_has_36_ten_degree_bins(self, sia):
        # Bins run 0<=lon<10, 10<=lon<20, ..., 350<=lon<360 -> 36 bins total,
        # per the method's own docstring.
        sic = xr.DataArray(
            np.ones((2, 2)),
            dims=("yc", "xc"),
            coords={"lon": (("yc", "xc"), np.array([[5.0, 45.0], [95.0, 355.0]]))},
        )
        result = sia._compute_binned_sea_ice_area(sic)
        bin_dim = [d for d in result.dims if d.startswith("lon_360")][0]
        assert result.sizes[bin_dim] == 36

    def test_negative_longitude_wraps_into_final_bin(self, sia):
        # lon=-5 must convert to 355 (the (350, 360] bin -- pandas/xarray bins
        # are right-closed by default, confirmed via pd.cut), not be dropped
        # or placed in the (0, 10] bin by an off-by-one in the wraparound
        # (`lon_360[lon_360 < 0] += 360`).
        sic = xr.DataArray(
            np.array([[1.0]]),
            dims=("yc", "xc"),
            coords={"lon": (("yc", "xc"), np.array([[-5.0]]))},
        )
        result = sia._compute_binned_sea_ice_area(sic)
        bin_dim = [d for d in result.dims if d.startswith("lon_360")][0]
        totals = result.sum(dim=[d for d in result.dims if d != bin_dim])
        nonzero_bins = np.flatnonzero(~np.isnan(totals.values) & (totals.values != 0))
        assert list(nonzero_bins) == [35]  # bin index 35 == (350, 360]

    def test_positive_longitude_is_unaffected_by_wraparound(self, sia):
        # A cell already in 0-360 form (e.g. lon=45, bin index 4) should land
        # in the same bin whether or not the wraparound branch runs.
        sic = xr.DataArray(
            np.array([[1.0]]),
            dims=("yc", "xc"),
            coords={"lon": (("yc", "xc"), np.array([[45.0]]))},
        )
        result = sia._compute_binned_sea_ice_area(sic)
        bin_dim = [d for d in result.dims if d.startswith("lon_360")][0]
        totals = result.sum(dim=[d for d in result.dims if d != bin_dim])
        nonzero_bins = np.flatnonzero(~np.isnan(totals.values) & (totals.values != 0))
        assert list(nonzero_bins) == [4]  # bin index 4 == (40, 50]
