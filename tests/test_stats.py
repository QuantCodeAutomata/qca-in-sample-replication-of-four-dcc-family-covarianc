"""Pytest tests for src/stats modules.

Tests cover losses, model comparison, and VaR backtest functions.
All data is synthetic – no external API calls.
"""
import numpy as np
import pytest

from src.stats.losses import (
    frobenius_loss,
    frobenius_loss_series,
    portfolio_variance_forecast,
    var_forecast,
    sarma_sts_loss,
    caporin_c1_loss,
    caporin_c2_loss,
    caporin_c3_loss,
)
from src.stats.model_comparison import (
    rivers_vuong_test,
    spa_test,
    mcs_test,
)
from src.stats.var_backtests import (
    kupiec_test,
    christoffersen_independence_test,
    christoffersen_cc_test,
    candelon_test,
    run_all_var_backtests,
)


# ---------------------------------------------------------------------------
# Shared test data
# ---------------------------------------------------------------------------

np.random.seed(42)
T, N = 500, 5
returns = np.random.randn(T, N) * 0.01
parkinson = (np.abs(np.random.randn(T, N)) * 0.02 + 0.01) ** 2 / (4 * np.log(2))

# Covariance matrices for Frobenius tests
_rng = np.random.default_rng(0)
_A = _rng.standard_normal((N, N))
COV_PRED = _A @ _A.T + N * np.eye(N)        # PD covariance
_B = _rng.standard_normal((N, N))
COV_REAL = _B @ _B.T + N * np.eye(N)        # PD realized covariance

WEIGHTS = np.ones(N) / N


# ---------------------------------------------------------------------------
# Loss function tests
# ---------------------------------------------------------------------------

class TestFrobeniusLoss:
    """Tests for frobenius_loss and frobenius_loss_series."""

    def test_frobenius_loss_nonnegative(self):
        """Frobenius loss is always non-negative."""
        loss = frobenius_loss(COV_PRED, COV_REAL)
        assert loss >= 0.0, f"Frobenius loss is negative: {loss}"

    def test_frobenius_loss_zero_for_identical_matrices(self):
        """Frobenius loss is zero when predicted equals realized."""
        loss = frobenius_loss(COV_PRED, COV_PRED)
        assert np.isclose(loss, 0.0, atol=1e-12), f"Expected 0, got {loss}"

    def test_frobenius_loss_symmetric(self):
        """Frobenius loss is symmetric: L(A,B) = L(B,A)."""
        l1 = frobenius_loss(COV_PRED, COV_REAL)
        l2 = frobenius_loss(COV_REAL, COV_PRED)
        assert np.isclose(l1, l2, rtol=1e-10), f"Asymmetry: {l1} vs {l2}"

    def test_frobenius_loss_scalar_formula(self):
        """Frobenius loss equals sum of squared element differences."""
        diff = COV_PRED - COV_REAL
        expected = np.sum(diff ** 2)
        result = frobenius_loss(COV_PRED, COV_REAL)
        assert np.isclose(result, expected, rtol=1e-10)

    def test_frobenius_loss_series_nans_for_missing_dates(self):
        """frobenius_loss_series returns NaN when realized covariance is absent."""
        T_s = 5
        preds = np.stack([COV_PRED] * T_s)
        rcov_dict = {"2015-01-01": COV_REAL}  # only one date present
        dates = [f"2015-01-0{i+1}" for i in range(T_s)]
        losses = frobenius_loss_series(preds, rcov_dict, dates)
        assert np.isnan(losses[1]), "Expected NaN for missing date"
        assert not np.isnan(losses[0]), "Expected non-NaN for present date"
        assert losses[0] >= 0.0


class TestVarLosses:
    """Tests for VaR-based loss functions."""

    # Portfolio return series; occasional large negative returns
    _rng2 = np.random.default_rng(7)
    r_p = _rng2.standard_normal(T) * 0.01
    r_p[::50] = -0.05          # inject violations every 50 periods
    var_series = np.abs(_rng2.standard_normal(T)) * 0.01 + 0.005

    def test_var_forecast_positive(self):
        """VaR forecast is positive for any positive definite covariance."""
        v = var_forecast(COV_PRED, WEIGHTS, alpha=0.95)
        assert v > 0, f"VaR forecast is not positive: {v}"

    def test_var_forecast_increases_with_alpha(self):
        """VaR at 99% is larger than VaR at 95%."""
        v95 = var_forecast(COV_PRED, WEIGHTS, alpha=0.95)
        v99 = var_forecast(COV_PRED, WEIGHTS, alpha=0.99)
        assert v99 > v95, f"VaR(99%) = {v99} <= VaR(95%) = {v95}"

    def test_portfolio_variance_positive(self):
        """Portfolio variance is positive for PD covariance and non-zero weights."""
        pv = portfolio_variance_forecast(COV_PRED, WEIGHTS)
        assert pv > 0

    def test_sarma_sts_loss_nonnegative(self):
        """STS loss is elementwise non-negative."""
        loss = sarma_sts_loss(self.r_p, self.var_series)
        assert np.all(loss >= 0.0), "STS loss contains negative values"

    def test_sarma_sts_loss_zero_when_no_violation(self):
        """STS loss is zero when return is safely above -VaR."""
        r_p = np.array([0.01, 0.02, 0.03])
        var_s = np.array([0.005, 0.005, 0.005])
        loss = sarma_sts_loss(r_p, var_s)
        assert np.all(loss == 0.0)

    def test_caporin_c1_loss_nonnegative(self):
        """C1 loss is elementwise non-negative."""
        assert np.all(caporin_c1_loss(self.r_p, self.var_series) >= 0.0)

    def test_caporin_c2_loss_nonnegative(self):
        """C2 loss is elementwise non-negative."""
        assert np.all(caporin_c2_loss(self.r_p, self.var_series) >= 0.0)

    def test_caporin_c3_loss_nonnegative(self):
        """C3 loss is elementwise non-negative."""
        assert np.all(caporin_c3_loss(self.r_p, self.var_series) >= 0.0)

    def test_all_var_losses_zero_for_no_violations(self):
        """All four VaR loss functions return 0 when there are no violations."""
        r_p = np.ones(T) * 0.05       # always positive
        var_s = np.ones(T) * 0.01     # VaR = 0.01, violations require r < -0.01
        for fn in (sarma_sts_loss, caporin_c1_loss, caporin_c2_loss, caporin_c3_loss):
            assert np.all(fn(r_p, var_s) == 0.0), f"{fn.__name__} not zero"


# ---------------------------------------------------------------------------
# VaR backtest tests
# ---------------------------------------------------------------------------

class TestKupiecTest:
    """Tests for the Kupiec unconditional coverage test."""

    def test_high_pvalue_for_correct_rate(self):
        """Kupiec test gives high p-value when violation rate equals nominal alpha."""
        alpha = 0.05
        rng = np.random.default_rng(0)
        violations = (rng.uniform(size=1000) < alpha).astype(int)
        _, pval = kupiec_test(violations, alpha)
        assert pval >= 0.01, f"Kupiec p-value too low for correct rate: {pval}"

    def test_low_pvalue_for_excessive_violations(self):
        """Kupiec test rejects when violation rate is 3× the nominal level."""
        alpha = 0.05
        rng = np.random.default_rng(1)
        violations = (rng.uniform(size=1000) < 3 * alpha).astype(int)
        _, pval = kupiec_test(violations, alpha)
        assert pval < 0.05, f"Kupiec p-value not significant for excessive violations: {pval}"

    def test_returns_finite_values(self):
        """Kupiec test returns finite stat and p-value."""
        violations = np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 0])
        stat, pval = kupiec_test(violations, alpha=0.05)
        assert np.isfinite(stat)
        assert 0.0 <= pval <= 1.0


class TestChristoffersenTest:
    """Tests for Christoffersen independence and conditional coverage tests."""

    def test_independence_high_pvalue_for_iid_violations(self):
        """Christoffersen independence test gives high p-value for i.i.d. violations."""
        rng = np.random.default_rng(2)
        violations = (rng.uniform(size=500) < 0.05).astype(int)
        _, pval = christoffersen_independence_test(violations)
        assert pval >= 0.01, f"Independence p-value too low for i.i.d. violations: {pval}"

    def test_cc_stat_equals_uc_plus_ind(self):
        """Conditional coverage stat equals UC stat + independence stat."""
        rng = np.random.default_rng(3)
        violations = (rng.uniform(size=500) < 0.05).astype(int)
        lr_uc, _ = kupiec_test(violations, 0.05)
        lr_ind, _ = christoffersen_independence_test(violations)
        lr_cc, _ = christoffersen_cc_test(violations, 0.05)
        assert np.isclose(lr_cc, lr_uc + lr_ind, atol=1e-8)

    def test_pvalue_in_unit_interval(self):
        """All p-values are in [0, 1]."""
        violations = np.array([0, 1, 0, 0, 0, 1, 1, 0, 0, 0] * 10)
        for fn_name, fn in [
            ("kupiec", lambda v: kupiec_test(v, 0.05)),
            ("christoffersen_ind", christoffersen_independence_test),
            ("christoffersen_cc", lambda v: christoffersen_cc_test(v, 0.05)),
        ]:
            _, pval = fn(violations)
            assert 0.0 <= pval <= 1.0, f"{fn_name} p-value out of [0,1]: {pval}"


class TestCandelonTest:
    """Tests for the Candelon GMM-based VaR test."""

    def test_returns_dict_with_required_keys(self):
        """candelon_test returns dict with 'uc', 'ind', 'cc' keys."""
        rng = np.random.default_rng(5)
        violations = (rng.uniform(size=200) < 0.05).astype(int)
        result = candelon_test(violations, alpha=0.05, n_mc=500, seed=0)
        assert "uc" in result
        assert "ind" in result
        assert "cc" in result

    def test_statistics_are_nonnegative(self):
        """Candelon GMM statistics are non-negative (chi-squared type)."""
        rng = np.random.default_rng(6)
        violations = (rng.uniform(size=200) < 0.05).astype(int)
        result = candelon_test(violations, alpha=0.05, n_mc=500, seed=0)
        for key in ("uc", "ind", "cc"):
            stat, pval = result[key]
            assert stat >= 0.0, f"Candelon {key} stat is negative: {stat}"
            assert 0.0 <= pval <= 1.0, f"Candelon {key} p-value out of [0,1]: {pval}"


class TestRunAllBacktests:
    """Tests for the run_all_var_backtests convenience function."""

    def test_run_all_returns_expected_keys(self):
        """run_all_var_backtests returns all expected keys."""
        violations = (np.random.default_rng(0).uniform(size=500) < 0.05).astype(int)
        result = run_all_var_backtests(violations, alpha=0.05)
        required = [
            "n_obs", "n_violations", "violation_rate", "expected_violations",
            "kupiec_uc", "christoffersen_ind", "christoffersen_cc",
            "candelon_uc", "candelon_ind", "candelon_cc",
        ]
        for key in required:
            assert key in result, f"Missing key: {key}"

    def test_violation_rate_consistent(self):
        """Violation rate equals n_violations / n_obs."""
        violations = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0] * 50)
        result = run_all_var_backtests(violations, alpha=0.05)
        expected_rate = result["n_violations"] / result["n_obs"]
        assert np.isclose(result["violation_rate"], expected_rate, atol=1e-12)


# ---------------------------------------------------------------------------
# Model comparison tests
# ---------------------------------------------------------------------------

class TestRiversVuong:
    """Tests for the Rivers-Vuong non-nested model comparison test."""

    def test_identical_likelihoods_give_zero_stat(self):
        """RV test stat is 0 when both models have identical per-period likelihoods."""
        ll_series = np.random.default_rng(0).standard_normal(200)
        stat, pval = rivers_vuong_test(
            ll_model=float(np.sum(ll_series)),
            ll_benchmark=float(np.sum(ll_series)),
            ll_model_series=ll_series,
            ll_benchmark_series=ll_series,
        )
        assert np.isclose(stat, 0.0, atol=1e-8)
        assert np.isclose(pval, 1.0, atol=1e-6)

    def test_stat_positive_when_model_better(self):
        """RV stat is positive when model consistently outperforms benchmark."""
        rng = np.random.default_rng(10)
        ll_bench = rng.standard_normal(500)
        # Add a constant mean advantage plus tiny noise so d is not constant
        noise = rng.standard_normal(500) * 1e-4
        ll_model = ll_bench + 0.05 + noise   # model is better on average
        stat, pval = rivers_vuong_test(
            float(np.sum(ll_model)),
            float(np.sum(ll_bench)),
            ll_model,
            ll_bench,
        )
        assert stat > 0.0, f"Expected positive stat, got {stat}"

    def test_pvalue_in_unit_interval(self):
        """RV p-value is always in [0, 1]."""
        rng = np.random.default_rng(11)
        ll_a = rng.standard_normal(300)
        ll_b = rng.standard_normal(300)
        _, pval = rivers_vuong_test(
            float(np.sum(ll_a)), float(np.sum(ll_b)), ll_a, ll_b
        )
        assert 0.0 <= pval <= 1.0


class TestSPATest:
    """Tests for the Superior Predictive Ability test."""

    def test_benchmark_gets_pvalue_one(self):
        """SPA test assigns p-value 1.0 to the benchmark model itself."""
        rng = np.random.default_rng(20)
        losses = {
            "benchmark": rng.standard_normal(200) ** 2,
            "model_a":   rng.standard_normal(200) ** 2,
        }
        results = spa_test(losses, benchmark="benchmark", n_bootstrap=200, seed=0)
        assert results["benchmark"] == 1.0

    def test_identical_model_high_pvalue(self):
        """SPA test gives high p-value when model has same losses as benchmark."""
        rng = np.random.default_rng(21)
        base_loss = rng.standard_normal(300) ** 2
        losses = {
            "benchmark": base_loss.copy(),
            "model_same": base_loss.copy(),
        }
        results = spa_test(losses, benchmark="benchmark", n_bootstrap=300, seed=1)
        assert results["model_same"] >= 0.05, \
            f"Identical model has low SPA p-value: {results['model_same']}"

    def test_clearly_worse_model_low_pvalue(self):
        """SPA test gives low p-value for a model that is consistently worse."""
        rng = np.random.default_rng(22)
        bench = np.ones(400) * 0.01
        worse = np.ones(400) * 1.0    # always worse (higher loss)
        losses = {"benchmark": bench, "worse_model": worse}
        results = spa_test(losses, benchmark="benchmark", n_bootstrap=300, seed=2)
        assert results["worse_model"] < 0.10, \
            f"Worse model has unexpectedly high SPA p-value: {results['worse_model']}"

    def test_returns_dict_for_all_models(self):
        """SPA test returns a p-value for every model in the input dict."""
        rng = np.random.default_rng(23)
        losses = {
            "bench": rng.uniform(size=200),
            "m1": rng.uniform(size=200),
            "m2": rng.uniform(size=200),
        }
        results = spa_test(losses, benchmark="bench", n_bootstrap=100, seed=3)
        assert set(results.keys()) == set(losses.keys())


class TestMCSTest:
    """Tests for the Model Confidence Set."""

    def test_identical_models_all_in_mcs(self):
        """MCS includes all models when they share the same loss series."""
        rng = np.random.default_rng(30)
        base = rng.standard_normal(300) ** 2
        losses = {f"model_{i}": base.copy() for i in range(4)}
        surviving = mcs_test(losses, alpha=0.10, n_bootstrap=200, seed=0)
        assert set(surviving) == set(losses.keys()), \
            f"Not all identical models survived MCS: {surviving}"

    def test_clearly_dominated_model_eliminated(self):
        """MCS eliminates a model that is always much worse than the others."""
        rng = np.random.default_rng(31)
        good = rng.uniform(0.0, 0.1, size=400)
        losses = {
            "good_1": good + rng.uniform(0, 0.01, 400),
            "good_2": good + rng.uniform(0, 0.01, 400),
            "bad":    good + 5.0,                          # always 5 units worse
        }
        surviving = mcs_test(losses, alpha=0.05, n_bootstrap=300, seed=4)
        assert "bad" not in surviving, f"Dominated model survived MCS: {surviving}"

    def test_single_model_always_in_mcs(self):
        """A dictionary with one model always returns that model in the MCS."""
        losses = {"only": np.random.default_rng(32).standard_normal(200) ** 2}
        surviving = mcs_test(losses, alpha=0.10, n_bootstrap=100, seed=5)
        assert surviving == ["only"]
