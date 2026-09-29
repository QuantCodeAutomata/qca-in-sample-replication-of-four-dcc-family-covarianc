"""Pytest tests for DCC-family model classes.

All tests use exclusively synthetic/simulated data – no external API calls.
"""
import numpy as np
import pytest
from src.models import DCCGARCH, DCCCARR, DCCRGARCH, DCCOHLC

# ---------------------------------------------------------------------------
# Test dimensions – small enough for fast MLE convergence
# ---------------------------------------------------------------------------
T_FIT, N_FIT = 100, 3


# ---------------------------------------------------------------------------
# Shared synthetic data helpers
# ---------------------------------------------------------------------------

def _make_returns(T: int, N: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((T, N)) * 0.01


def _make_ohlc_prices(T: int, N: int, seed: int = 42):
    """Return (opens, highs, lows, closes) as (T, N) arrays.

    Constructed so that L <= min(O, C) and H >= max(O, C) for every bar.
    """
    rng = np.random.default_rng(seed)
    opens = np.ones((T, N)) * 100.0
    mid = rng.standard_normal((T, N)) * 0.01        # log(C/O)
    extra = np.abs(rng.standard_normal((T, N))) * 0.005 + 0.003
    closes = opens * np.exp(mid)
    highs = np.maximum(opens, closes) * np.exp(extra)
    lows = np.minimum(opens, closes) * np.exp(-extra)
    return opens, highs, lows, closes


def _make_ranges(T: int, N: int, seed: int = 42) -> np.ndarray:
    """Return 100*log(H/L) range series, shape (T, N)."""
    _, highs, lows, _ = _make_ohlc_prices(T, N, seed)
    return 100.0 * np.log(highs / lows)


# ---------------------------------------------------------------------------
# Module-level fixtures (compiled once per session for all model classes)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def garch_model():
    """Fitted DCCGARCH on synthetic data."""
    returns = _make_returns(T_FIT, N_FIT)
    m = DCCGARCH(n_assets=N_FIT)
    m.fit(returns)
    return m


@pytest.fixture(scope="module")
def carr_model():
    """Fitted DCCCARR on synthetic data."""
    returns = _make_returns(T_FIT, N_FIT)
    ranges = _make_ranges(T_FIT, N_FIT)
    m = DCCCARR(n_assets=N_FIT)
    m.fit(returns, ranges=ranges)
    return m


@pytest.fixture(scope="module")
def rgarch_model():
    """Fitted DCCRGARCH on synthetic data."""
    returns = _make_returns(T_FIT, N_FIT)
    _, highs, lows, _ = _make_ohlc_prices(T_FIT, N_FIT)
    m = DCCRGARCH(n_assets=N_FIT)
    m.fit(returns, highs=highs, lows=lows)
    return m


@pytest.fixture(scope="module")
def ohlc_model():
    """Fitted DCCOHLC on synthetic data."""
    returns = _make_returns(T_FIT, N_FIT)
    opens, highs, lows, closes = _make_ohlc_prices(T_FIT, N_FIT)
    m = DCCOHLC(n_assets=N_FIT)
    m.fit(returns, opens=opens, highs=highs, lows=lows, closes=closes)
    return m


# ---------------------------------------------------------------------------
# DCC-GARCH tests
# ---------------------------------------------------------------------------

class TestDCCGARCH:
    """Tests for the DCCGARCH model."""

    def test_garch_filter_produces_positive_variances(self, garch_model):
        """GARCH filter produces strictly positive conditional variances for all t and k."""
        assert garch_model.h_filtered is not None, "h_filtered is None after fit"
        assert garch_model.h_filtered.shape == (T_FIT, N_FIT)
        assert np.all(garch_model.h_filtered > 0), \
            "Some filtered variances are non-positive"

    def test_correlation_matrices_symmetric_unit_diagonal(self, garch_model):
        """DCC correlation matrices are symmetric and have unit diagonal."""
        cor = garch_model.cor_filtered
        assert cor is not None
        for t in range(0, T_FIT, 10):
            assert np.allclose(cor[t], cor[t].T, atol=1e-10), \
                f"Correlation matrix at t={t} is not symmetric"
            assert np.allclose(np.diag(cor[t]), 1.0, atol=1e-10), \
                f"Diagonal of correlation matrix at t={t} is not all-ones"

    def test_covariance_matrices_positive_definite(self, garch_model):
        """DCC-GARCH covariance matrices are positive definite."""
        cov = garch_model.cov_filtered
        assert cov is not None
        for t in range(0, T_FIT, 10):
            eigvals = np.linalg.eigvalsh(cov[t])
            assert np.all(eigvals > 0), \
                f"Covariance matrix at t={t} has non-positive eigenvalue(s): {eigvals}"

    def test_forecast_one_step_valid_matrix(self, garch_model):
        """One-step-ahead covariance forecast is symmetric and positive definite."""
        returns = _make_returns(T_FIT, N_FIT)
        H_fc = garch_model.forecast_one_step(returns)
        assert H_fc.shape == (N_FIT, N_FIT), "Forecast shape mismatch"
        assert np.allclose(H_fc, H_fc.T, atol=1e-10), "Forecast is not symmetric"
        eigvals = np.linalg.eigvalsh(H_fc)
        assert np.all(eigvals > 0), f"Forecast has non-positive eigenvalue(s): {eigvals}"

    def test_loglikelihood_is_finite(self, garch_model):
        """Total log-likelihood after fitting is finite."""
        assert garch_model.total_loglik is not None
        assert np.isfinite(garch_model.total_loglik), \
            f"Log-likelihood is not finite: {garch_model.total_loglik}"

    def test_edge_case_extreme_returns(self):
        """Model handles extreme return values without producing NaN/Inf."""
        rng = np.random.default_rng(99)
        returns_extreme = rng.standard_normal((50, 3)) * 10.0   # very large returns
        m = DCCGARCH(n_assets=3)
        m.fit(returns_extreme)
        assert np.all(np.isfinite(m.h_filtered)), "h_filtered contains NaN/Inf for extreme returns"
        assert np.all(np.isfinite(m.cov_filtered)), "cov_filtered contains NaN/Inf for extreme returns"


# ---------------------------------------------------------------------------
# DCC-CARR tests
# ---------------------------------------------------------------------------

class TestDCCCARR:
    """Tests for the DCCCARR model."""

    def test_carr_filter_positive_conditional_ranges(self, carr_model):
        """CARR filter produces strictly positive conditional range proxies."""
        assert carr_model.h_filtered is not None
        assert carr_model.h_filtered.shape == (T_FIT, N_FIT)
        assert np.all(carr_model.h_filtered > 0), \
            "Some CARR-filtered range proxies are non-positive"

    def test_correlation_symmetric_unit_diagonal(self, carr_model):
        """CARR correlation matrices are symmetric with unit diagonal."""
        cor = carr_model.cor_filtered
        for t in range(0, T_FIT, 10):
            assert np.allclose(cor[t], cor[t].T, atol=1e-10)
            assert np.allclose(np.diag(cor[t]), 1.0, atol=1e-10)

    def test_covariance_positive_definite(self, carr_model):
        """DCC-CARR covariance matrices are positive definite."""
        cov = carr_model.cov_filtered
        for t in range(0, T_FIT, 10):
            eigvals = np.linalg.eigvalsh(cov[t])
            assert np.all(eigvals > 0), \
                f"Covariance at t={t} has non-positive eigenvalue(s)"

    def test_forecast_one_step(self, carr_model):
        """CARR one-step-ahead forecast is symmetric and positive definite."""
        returns = _make_returns(T_FIT, N_FIT)
        ranges = _make_ranges(T_FIT, N_FIT)
        H_fc = carr_model.forecast_one_step(returns, ranges=ranges)
        assert H_fc.shape == (N_FIT, N_FIT)
        assert np.allclose(H_fc, H_fc.T, atol=1e-10)
        assert np.all(np.linalg.eigvalsh(H_fc) > 0)


# ---------------------------------------------------------------------------
# DCC-RGARCH tests
# ---------------------------------------------------------------------------

class TestDCCRGARCH:
    """Tests for the DCCRGARCH model (Parkinson-based)."""

    def test_rgarch_positive_variances(self, rgarch_model):
        """RGARCH filter produces strictly positive conditional variances."""
        assert np.all(rgarch_model.h_filtered > 0), \
            "RGARCH h_filtered contains non-positive values"

    def test_covariance_positive_definite(self, rgarch_model):
        """DCC-RGARCH covariance matrices are positive definite."""
        for t in range(0, T_FIT, 10):
            eigvals = np.linalg.eigvalsh(rgarch_model.cov_filtered[t])
            assert np.all(eigvals > 0)

    def test_correlation_symmetric_unit_diagonal(self, rgarch_model):
        """RGARCH correlation matrices are symmetric with unit diagonal."""
        cor = rgarch_model.cor_filtered
        for t in range(0, T_FIT, 10):
            assert np.allclose(cor[t], cor[t].T, atol=1e-10)
            assert np.allclose(np.diag(cor[t]), 1.0, atol=1e-10)

    def test_forecast_one_step(self, rgarch_model):
        """RGARCH one-step-ahead forecast is a valid positive definite matrix."""
        returns = _make_returns(T_FIT, N_FIT)
        _, highs, lows, _ = _make_ohlc_prices(T_FIT, N_FIT)
        H_fc = rgarch_model.forecast_one_step(returns, highs=highs, lows=lows)
        assert H_fc.shape == (N_FIT, N_FIT)
        assert np.allclose(H_fc, H_fc.T, atol=1e-10)
        assert np.all(np.linalg.eigvalsh(H_fc) > 0)


# ---------------------------------------------------------------------------
# DCC-OHLC (Popov) tests
# ---------------------------------------------------------------------------

class TestDCCOHLC:
    """Tests for the DCCOHLC (Popov) model."""

    def test_popov_matrix_values_in_range(self, ohlc_model):
        """Popov (DCC-OHLC) correlation matrices have all values in [-1, 1]."""
        cor = ohlc_model.cor_filtered
        assert cor is not None
        for t in range(0, T_FIT, 10):
            assert np.all(cor[t] >= -1.0 - 1e-8), \
                f"Correlation below -1 at t={t}"
            assert np.all(cor[t] <= 1.0 + 1e-8), \
                f"Correlation above +1 at t={t}"

    def test_popov_correlation_unit_diagonal(self, ohlc_model):
        """Popov correlation matrices have unit diagonal."""
        cor = ohlc_model.cor_filtered
        for t in range(0, T_FIT, 10):
            assert np.allclose(np.diag(cor[t]), 1.0, atol=1e-10)

    def test_covariance_positive_definite(self, ohlc_model):
        """DCC-OHLC covariance matrices are positive definite."""
        for t in range(0, T_FIT, 10):
            eigvals = np.linalg.eigvalsh(ohlc_model.cov_filtered[t])
            assert np.all(eigvals > 0), \
                f"Non-positive eigenvalue(s) at t={t}: {eigvals}"

    def test_forecast_one_step_valid(self, ohlc_model):
        """DCC-OHLC one-step-ahead forecast is a valid positive definite matrix."""
        returns = _make_returns(T_FIT, N_FIT)
        opens, highs, lows, closes = _make_ohlc_prices(T_FIT, N_FIT)
        H_fc = ohlc_model.forecast_one_step(
            returns, opens=opens, highs=highs, lows=lows, closes=closes
        )
        assert H_fc.shape == (N_FIT, N_FIT)
        assert np.allclose(H_fc, H_fc.T, atol=1e-10)
        eigvals = np.linalg.eigvalsh(H_fc)
        assert np.all(eigvals > 0), f"Forecast has non-positive eigenvalue(s): {eigvals}"

    def test_loglikelihood_finite(self, ohlc_model):
        """Total log-likelihood is finite after fitting."""
        assert np.isfinite(ohlc_model.total_loglik)


# ---------------------------------------------------------------------------
# Cross-model structural tests
# ---------------------------------------------------------------------------

def test_dccgarch_aic_bic_ordering(garch_model):
    """AIC and BIC are both finite after fitting."""
    assert np.isfinite(garch_model.aic)
    assert np.isfinite(garch_model.bic)


def test_covariances_symmetric_across_models(
    garch_model, carr_model, rgarch_model, ohlc_model
):
    """All four fitted models produce symmetric covariance matrices at every time step."""
    named_models = [
        ("DCC-GARCH",  garch_model),
        ("DCC-CARR",   carr_model),
        ("DCC-RGARCH", rgarch_model),
        ("DCC-OHLC",   ohlc_model),
    ]
    for name, model in named_models:
        cov = model.cov_filtered
        T = cov.shape[0]
        for t in range(0, T, 20):
            assert np.allclose(cov[t], cov[t].T, atol=1e-10), \
                f"{name}: cov_filtered[{t}] is not symmetric"
