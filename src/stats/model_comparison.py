import numpy as np
from scipy import stats
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _nw_variance(x: np.ndarray, bandwidth: int) -> float:
    """Newey-West HAC variance estimator for a zero-mean (or demeaned) series."""
    T = len(x)
    x = x - np.mean(x)
    gamma0 = np.sum(x ** 2) / T
    result = gamma0
    for h in range(1, bandwidth + 1):
        w = 1.0 - h / (bandwidth + 1)
        gamma_h = np.sum(x[h:] * x[:-h]) / T
        result += 2.0 * w * gamma_h
    return max(result, 0.0)


def _stationary_bootstrap_mean(
    x: np.ndarray,
    n_boot: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return n_boot stationary-bootstrap sample means of a 1-D series."""
    T = len(x)
    p = 1.0 / block_size
    boot_means = np.empty(n_boot)
    for b in range(n_boot):
        indices = []
        while len(indices) < T:
            start = int(rng.integers(0, T))
            block_len = int(rng.geometric(p))
            for k in range(block_len):
                indices.append((start + k) % T)
                if len(indices) >= T:
                    break
        boot_means[b] = np.mean(x[indices[:T]])
    return boot_means


def _mcs_bootstrap_tmax(
    loss_arr: Dict[str, np.ndarray],
    surviving: List[str],
    n_boot: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bootstrap T_max distribution for the MCS elimination test."""
    T = len(next(iter(loss_arr.values())))
    p = 1.0 / block_size
    boot_t_max = np.empty(n_boot)
    bw = int(np.ceil(T ** (1 / 3)))

    for b in range(n_boot):
        indices = []
        while len(indices) < T:
            start = int(rng.integers(0, T))
            block_len = int(rng.geometric(p))
            for k in range(block_len):
                indices.append((start + k) % T)
                if len(indices) >= T:
                    break
        idx = np.array(indices[:T])

        t_stats_b: Dict[str, float] = {}
        for m in surviving:
            others = [loss_arr[o] for o in surviving if o != m]
            if others:
                d_series = np.mean([loss_arr[m] - o for o in others], axis=0)
                d_orig_mean = np.mean(d_series)
                d_boot_mean = np.mean(d_series[idx]) - d_orig_mean  # centred under H0
                var_d = _nw_variance(d_series - d_orig_mean, bandwidth=bw)
                se = np.sqrt(max(var_d, 1e-12) / T)
                t_stats_b[m] = d_boot_mean / se
            else:
                t_stats_b[m] = 0.0

        boot_t_max[b] = max(t_stats_b.values())

    return boot_t_max


# ---------------------------------------------------------------------------
# Rivers-Vuong test
# ---------------------------------------------------------------------------

def rivers_vuong_test(
    ll_model: float,
    ll_benchmark: float,
    ll_model_series: np.ndarray,
    ll_benchmark_series: np.ndarray,
) -> Tuple[float, float]:
    """Rivers-Vuong (2002) non-nested model comparison test.

    H0: E[l_model] = E[l_benchmark]
    H1: model is strictly better (two-sided alternative used here).

    Test statistic: T_RV = sqrt(T) * mean(d_t) / std(d_t)
    where d_t = log-likelihood contribution of model minus benchmark.

    Parameters
    ----------
    ll_model : total log-likelihood of model
    ll_benchmark : total log-likelihood of benchmark
    ll_model_series : per-observation log-likelihood contributions of model
    ll_benchmark_series : per-observation log-likelihood contributions of benchmark

    Returns
    -------
    (test_statistic, p_value) two-sided
    """
    d = ll_model_series - ll_benchmark_series
    T = len(d)
    d_mean = np.mean(d)
    d_std = np.std(d, ddof=1)
    if d_std < 1e-12:
        return 0.0, 1.0
    stat = np.sqrt(T) * d_mean / d_std
    pval = 2.0 * (1.0 - stats.norm.cdf(np.abs(stat)))
    return float(stat), float(pval)


# ---------------------------------------------------------------------------
# SPA test (Hansen 2005)
# ---------------------------------------------------------------------------

def spa_test(
    losses: Dict[str, np.ndarray],
    benchmark: str,
    n_bootstrap: int = 1000,
    block_size: int = 5,
    seed: int = 42,
) -> Dict[str, float]:
    """Superior Predictive Ability test (Hansen 2005).

    H0: no alternative outperforms the benchmark (loss lower than benchmark).

    Uses stationary bootstrap and Newey-West HAC variance.

    Parameters
    ----------
    losses : dict model_name -> per-period loss series (lower is better)
    benchmark : name of benchmark model in losses
    n_bootstrap : bootstrap replications
    block_size : average block size for stationary bootstrap
    seed : random seed

    Returns
    -------
    dict model_name -> SPA p-value against benchmark (benchmark maps to 1.0)
    """
    rng = np.random.default_rng(seed)
    bench_loss = losses[benchmark]
    T = len(bench_loss)
    bw = int(np.ceil(T ** (1 / 3)))
    results: Dict[str, float] = {}

    for model_name, model_loss in losses.items():
        if model_name == benchmark:
            results[model_name] = 1.0
            continue

        # d_t > 0 means the alternative beats the benchmark
        d = bench_loss - model_loss
        d_mean = np.mean(d)

        hac_var = _nw_variance(d, bandwidth=bw)
        if hac_var < 1e-12:
            results[model_name] = 1.0 if d_mean >= 0 else 0.0
            continue

        t_stat = np.sqrt(T) * d_mean / np.sqrt(hac_var)

        boot_means = _stationary_bootstrap_mean(d, n_bootstrap, block_size, rng)
        boot_stats = np.sqrt(T) * (boot_means - d_mean) / np.sqrt(hac_var)

        pval = float(np.mean(boot_stats >= t_stat))
        results[model_name] = pval

    return results


# ---------------------------------------------------------------------------
# MCS (Hansen, Lunde, Nason 2011)
# ---------------------------------------------------------------------------

def mcs_test(
    losses: Dict[str, np.ndarray],
    alpha: float = 0.10,
    n_bootstrap: int = 1000,
    block_size: int = 5,
    seed: int = 42,
) -> List[str]:
    """Model Confidence Set (Hansen et al. 2011).

    Eliminates models sequentially until the surviving set passes the
    T_max equality test.  Returns the (1-alpha) MCS.

    Parameters
    ----------
    losses : dict model_name -> per-period loss array (lower is better)
    alpha : significance level (e.g. 0.10 gives 90% MCS)
    n_bootstrap : bootstrap replications
    block_size : stationary bootstrap average block size
    seed : random seed

    Returns
    -------
    list of model names surviving in the MCS
    """
    rng = np.random.default_rng(seed)
    surviving = list(losses.keys())
    loss_arr = {k: np.array(v, dtype=float) for k, v in losses.items()}

    while len(surviving) > 1:
        T = len(next(iter(loss_arr.values())))
        bw = int(np.ceil(T ** (1 / 3)))

        # Per-model mean relative loss d_bar_i = mean_j≠i mean(L_i - L_j)
        d_bar: Dict[str, float] = {}
        t_stats: Dict[str, float] = {}

        for m in surviving:
            others = [loss_arr[o] for o in surviving if o != m]
            if not others:
                d_bar[m] = 0.0
                t_stats[m] = 0.0
                continue
            d_series = np.mean([loss_arr[m] - o for o in others], axis=0)
            d_bar[m] = float(np.mean(d_series))
            var_d = _nw_variance(d_series - np.mean(d_series), bandwidth=bw)
            se = np.sqrt(max(var_d, 1e-12) / T)
            t_stats[m] = d_bar[m] / se

        t_max = max(t_stats.values())
        worst = max(t_stats, key=t_stats.__getitem__)

        boot_t_max = _mcs_bootstrap_tmax(loss_arr, surviving, n_bootstrap, block_size, rng)
        pval = float(np.mean(boot_t_max >= t_max))

        if pval < alpha:
            surviving.remove(worst)
        else:
            break

    return surviving
