"""Pytest tests for data transform functions.

Tests cover both src/data/transforms.py (numpy-array API) and
data/preprocess.py (pandas panel API).
All data is synthetic – no external API calls.
"""
import numpy as np
import pandas as pd
import pytest

from src.data.transforms import (
    log_returns,
    ohlc_range,
    parkinson_variance,
    garman_klass_variance,
    compute_W_kt,
    rogers_satchell_variance,
    ohlc_is_valid,
)
from data.preprocess import (
    compute_daily_transforms,
    compute_demeaned_returns,
    validate_ohlc,
)


# ---------------------------------------------------------------------------
# Shared synthetic OHLC helper
# ---------------------------------------------------------------------------

def _make_ohlc_array(T: int, N: int = 1, seed: int = 42) -> np.ndarray:
    """Return a (T, 4) array [Open, High, Low, Close] satisfying L<=O,C<=H.

    If N > 1 the function returns a list of N separate (T, 4) arrays.
    """
    rng = np.random.default_rng(seed)
    opens = np.ones(T) * 100.0
    mid = rng.standard_normal(T) * 0.01
    extra = np.abs(rng.standard_normal(T)) * 0.005 + 0.003
    closes = opens * np.exp(mid)
    highs = np.maximum(opens, closes) * np.exp(extra)
    lows = np.minimum(opens, closes) * np.exp(-extra)
    return np.column_stack([opens, highs, lows, closes])


def _make_panel(T: int, tickers: list, seed: int = 42) -> pd.DataFrame:
    """Return a MultiIndex panel DataFrame for compute_daily_transforms."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-02", periods=T, freq="B")
    arrays = {}
    for i, t in enumerate(tickers):
        opens = np.ones(T) * 100.0
        mid = rng.standard_normal(T) * 0.01 * (i + 1)
        extra = np.abs(rng.standard_normal(T)) * 0.005 + 0.003
        closes = opens * np.exp(mid)
        highs = np.maximum(opens, closes) * np.exp(extra)
        lows = np.minimum(opens, closes) * np.exp(-extra)
        arrays[(t, "open")]  = opens
        arrays[(t, "high")]  = highs
        arrays[(t, "low")]   = lows
        arrays[(t, "close")] = closes
    return pd.DataFrame(arrays, index=dates)


# ---------------------------------------------------------------------------
# src/data/transforms.py tests
# ---------------------------------------------------------------------------

class TestLogReturns:
    """Tests for the log_returns function."""

    def test_log_returns_finite_for_valid_prices(self):
        """Daily log returns are finite when close prices are strictly positive."""
        ohlc = _make_ohlc_array(T=100)
        close = ohlc[:, 3]
        r = log_returns(close)
        assert np.all(np.isfinite(r)), "log_returns contains non-finite values"

    def test_log_returns_length(self):
        """log_returns produces T-1 observations from T prices."""
        ohlc = _make_ohlc_array(T=50)
        close = ohlc[:, 3]
        r = log_returns(close)
        assert len(r) == 49

    def test_log_returns_multiasset_shape(self):
        """log_returns works for a 2-D array of prices."""
        rng = np.random.default_rng(0)
        prices = 100.0 * np.exp(np.cumsum(rng.standard_normal((60, 5)) * 0.01, axis=0))
        r = log_returns(prices)
        assert r.shape == (59, 5)
        assert np.all(np.isfinite(r))


class TestOHLCRange:
    """Tests for the ohlc_range function."""

    def test_range_nonnegative(self):
        """Log range log(H/L) is always >= 0 for valid OHLC."""
        ohlc = _make_ohlc_array(T=200)
        r = ohlc_range(ohlc)
        assert np.all(r >= 0.0), "ohlc_range returned negative values"

    def test_range_zero_when_high_equals_low(self):
        """Range is zero when H == L."""
        ohlc = np.ones((10, 4)) * 100.0  # H == L == O == C == 100
        r = ohlc_range(ohlc)
        assert np.allclose(r, 0.0)

    def test_range_finite(self):
        """Log range is finite for positive prices."""
        ohlc = _make_ohlc_array(T=500)
        r = ohlc_range(ohlc)
        assert np.all(np.isfinite(r))


class TestParkinsonVariance:
    """Tests for the Parkinson variance estimator."""

    def test_parkinson_variance_nonnegative(self):
        """Parkinson variance is non-negative for any valid OHLC."""
        ohlc = _make_ohlc_array(T=500)
        pv = parkinson_variance(ohlc)
        assert np.all(pv >= 0.0), "Parkinson variance contains negative values"

    def test_parkinson_variance_formula(self):
        """Parkinson variance equals (log H/L)^2 / (4 ln 2)."""
        ohlc = _make_ohlc_array(T=100)
        pv = parkinson_variance(ohlc)
        H, L = ohlc[:, 1], ohlc[:, 2]
        expected = (np.log(H / L)) ** 2 / (4.0 * np.log(2.0))
        assert np.allclose(pv, expected, rtol=1e-12)

    def test_parkinson_variance_zero_when_H_equals_L(self):
        """Parkinson variance is zero when H == L (no intraday movement)."""
        ohlc = np.column_stack([
            np.ones(20) * 100.0,
            np.ones(20) * 100.0,
            np.ones(20) * 100.0,
            np.ones(20) * 100.0,
        ])
        pv = parkinson_variance(ohlc)
        assert np.allclose(pv, 0.0)


class TestComputeWKt:
    """Tests for the W_kt = H_o + L_o - C_o transform."""

    def test_W_kt_formula_correct(self):
        """W_kt = log(H/O) + log(L/O) - log(C/O) exactly."""
        ohlc = _make_ohlc_array(T=100)
        O, H, L, C = ohlc[:, 0], ohlc[:, 1], ohlc[:, 2], ohlc[:, 3]
        expected = np.log(H / O) + np.log(L / O) - np.log(C / O)
        W = compute_W_kt(ohlc)
        assert np.allclose(W, expected, rtol=1e-12), \
            "W_kt does not match H_o + L_o - C_o"

    def test_W_kt_bounded_by_range(self):
        """W_kt is bounded: log(L/O) <= W_kt <= log(H/O) for all valid bars."""
        ohlc = _make_ohlc_array(T=500)
        O, H, L = ohlc[:, 0], ohlc[:, 1], ohlc[:, 2]
        W = compute_W_kt(ohlc)
        H_o = np.log(H / O)
        L_o = np.log(L / O)
        assert np.all(W >= L_o - 1e-12), "W_kt is below log(L/O)"
        assert np.all(W <= H_o + 1e-12), "W_kt exceeds log(H/O)"

    def test_W_kt_finite(self):
        """W_kt is always finite for valid positive prices."""
        ohlc = _make_ohlc_array(T=200)
        W = compute_W_kt(ohlc)
        assert np.all(np.isfinite(W))


class TestOHLCValidity:
    """Tests for the ohlc_is_valid function."""

    def test_valid_ohlc_all_true(self):
        """ohlc_is_valid returns True for all rows of synthetic valid data."""
        ohlc = _make_ohlc_array(T=200)
        valid = ohlc_is_valid(ohlc)
        assert np.all(valid), f"Expected all valid; {np.sum(~valid)} invalid rows found"

    def test_invalid_when_high_less_than_open(self):
        """ohlc_is_valid returns False when H < O."""
        ohlc = _make_ohlc_array(T=50)
        # Make High < Open for the first row
        bad = ohlc.copy()
        bad[0, 1] = bad[0, 0] * 0.5    # High = 0.5 * Open < Open
        bad[0, 2] = bad[0, 0] * 0.4    # Low still below open
        valid = ohlc_is_valid(bad)
        assert not valid[0], "Expected False for H < O row"
        assert np.all(valid[1:]), "Non-invalid rows should still be valid"

    def test_invalid_when_low_greater_than_close(self):
        """ohlc_is_valid returns False when L > C."""
        ohlc = _make_ohlc_array(T=50)
        bad = ohlc.copy()
        bad[5, 2] = bad[5, 3] * 1.5    # Low = 1.5 * Close > Close
        bad[5, 1] = bad[5, 2] * 1.1    # High must still be >= Low
        valid = ohlc_is_valid(bad)
        assert not valid[5]

    def test_invalid_when_price_is_zero(self):
        """ohlc_is_valid returns False when any price is non-positive."""
        ohlc = _make_ohlc_array(T=10)
        bad = ohlc.copy()
        bad[3, 0] = 0.0     # Open = 0
        valid = ohlc_is_valid(bad)
        assert not valid[3]


class TestGarmanKlassRogersSatchell:
    """Tests for Garman-Klass and Rogers-Satchell variance estimators."""

    def test_garman_klass_nonnegative(self):
        """Garman-Klass variance is non-negative (after floor at 0)."""
        ohlc = _make_ohlc_array(T=300)
        gk = garman_klass_variance(ohlc)
        assert np.all(gk >= 0.0)

    def test_rogers_satchell_nonnegative(self):
        """Rogers-Satchell variance is non-negative (after floor at 0)."""
        ohlc = _make_ohlc_array(T=300)
        rs = rogers_satchell_variance(ohlc)
        assert np.all(rs >= 0.0)


# ---------------------------------------------------------------------------
# data/preprocess.py tests (pandas panel interface)
# ---------------------------------------------------------------------------

class TestComputeDailyTransforms:
    """Tests for compute_daily_transforms from data/preprocess.py."""

    TICKERS = ["AAA", "BBB"]
    T = 100

    def _transforms(self):
        panel = _make_panel(self.T, self.TICKERS)
        return compute_daily_transforms(panel, self.TICKERS)

    def test_returns_keys(self):
        """compute_daily_transforms produces all expected output keys."""
        transforms = self._transforms()
        expected_keys = {"returns", "H_o", "L_o", "C_o", "W", "range_pct", "parkinson"}
        assert set(transforms.keys()) == expected_keys

    def test_returns_finite(self):
        """open-to-close returns are finite for synthetic OHLC."""
        transforms = self._transforms()
        returns = transforms["returns"]
        assert np.all(np.isfinite(returns.values)), "returns contains NaN/Inf"

    def test_parkinson_nonnegative(self):
        """Parkinson variance proxy is non-negative."""
        transforms = self._transforms()
        pv = transforms["parkinson"]
        assert np.all(pv.values >= 0.0), "Parkinson variance has negative values"

    def test_range_pct_nonnegative(self):
        """100*log(H/L) range is non-negative."""
        transforms = self._transforms()
        r = transforms["range_pct"]
        assert np.all(r.values >= 0.0), "range_pct has negative values"

    def test_W_formula_consistent(self):
        """W = H_o + L_o - C_o."""
        transforms = self._transforms()
        W = transforms["W"].values
        H_o = transforms["H_o"].values
        L_o = transforms["L_o"].values
        C_o = transforms["C_o"].values
        assert np.allclose(W, H_o + L_o - C_o, atol=1e-12), \
            "W does not equal H_o + L_o - C_o"

    def test_returns_equals_100_times_C_o(self):
        """returns = 100 * C_o (open-to-close)."""
        transforms = self._transforms()
        r = transforms["returns"].values
        C_o = transforms["C_o"].values
        assert np.allclose(r, 100.0 * C_o, atol=1e-10), \
            "returns != 100 * C_o"

    def test_parkinson_formula_from_range_pct(self):
        """Parkinson = range_pct^2 / (4 ln 2)."""
        transforms = self._transforms()
        pv = transforms["parkinson"].values
        r = transforms["range_pct"].values
        expected = r ** 2 / (4.0 * np.log(2.0))
        assert np.allclose(pv, expected, rtol=1e-10), \
            "Parkinson does not equal range_pct^2 / (4 ln 2)"


class TestComputeDemeanedReturns:
    """Tests for compute_demeaned_returns from data/preprocess.py."""

    def test_demeaned_has_zero_mean(self):
        """Demeaned returns have zero column means."""
        panel = _make_panel(T=200, tickers=["X", "Y"])
        transforms = compute_daily_transforms(panel, ["X", "Y"])
        returns = transforms["returns"]
        epsilon, means = compute_demeaned_returns(returns)
        assert np.allclose(epsilon.mean(axis=0).values, 0.0, atol=1e-10), \
            "Demeaned returns do not have zero mean"

    def test_means_equal_sample_means(self):
        """Returned means equal the original column means."""
        panel = _make_panel(T=200, tickers=["X", "Y"])
        transforms = compute_daily_transforms(panel, ["X", "Y"])
        returns = transforms["returns"]
        _, means = compute_demeaned_returns(returns)
        assert np.allclose(means.values, returns.mean(axis=0).values, atol=1e-10)


class TestValidateOHLC:
    """Tests for validate_ohlc from data/preprocess.py."""

    def test_valid_panel_passes(self):
        """validate_ohlc passes without error on synthetic valid OHLC panel."""
        panel = _make_panel(T=50, tickers=["A", "B"])
        validate_ohlc(panel, ["A", "B"])   # should not raise

    def test_invalid_panel_raises(self):
        """validate_ohlc raises AssertionError when H < O for any row."""
        panel = _make_panel(T=50, tickers=["A"])
        # Corrupt one High value to be below Open using .loc to avoid chained-assignment warning
        bad_high = panel[("A", "open")].iloc[10] * 0.5
        panel.loc[panel.index[10], ("A", "high")] = bad_high
        with pytest.raises(AssertionError):
            validate_ohlc(panel, ["A"])
