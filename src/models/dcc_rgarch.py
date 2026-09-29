"""DCC-RGARCH model: RGARCH(1,1) stage-1 + Engle DCC stage-2.

Two-stage QML estimation using the Parkinson (1980) high-low range variance
proxy in the GARCH recursion (Range-GARCH, Brandt and Jones 2006).

Stage 1 – RGARCH(1,1) per asset:
    sigma2_P_kt = [100*ln(H_kt/L_kt)]^2 / (4*ln2)   Parkinson estimator
    h_kt        = alpha_k0 + alpha_k1*sigma2_P_{k,t-1} + beta_k1*h_{k,t-1}
    z_kt        = eps_kt / sqrt(h_kt)
    Log-likelihood: quasi-Gaussian  LL = -0.5*sum_t[log(h_t) + eps_t^2/h_t]

Stage 2 – Engle (2002) DCC:
    Q_t   = (1-a-b)*S + a*(z_{t-1}*z_{t-1}') + b*Q_{t-1}
    cor_t = diag(Q_t)^{-1/2} @ Q_t @ diag(Q_t)^{-1/2}

References
----------
Parkinson, M. (1980) – The Extreme Value Method for Estimating the Variance
of the Rate of Return. Journal of Business 53(1).
Brandt, M.W. and Jones, C.S. (2006) – Volatility Forecasting with
Range-Based EGARCH Models. JBES 24(4).
Engle, R.F. (2002) – Dynamic Conditional Correlation. JBES 20(3).
"""

import numpy as np
import logging
from typing import Any, Dict, List, Optional, Tuple

from numba import njit
from scipy.optimize import minimize

from .base import DCCBase

logger = logging.getLogger(__name__)

_4LN2 = 4.0 * np.log(2.0)


# ---------------------------------------------------------------------------
# Numba-accelerated RGARCH(1,1) filter
# ---------------------------------------------------------------------------

@njit(cache=True)
def _rgarch11_filter_nb(
    sigma2_P: np.ndarray,
    h0: float,
    alpha0: float,
    alpha1: float,
    beta1: float,
) -> np.ndarray:
    """RGARCH(1,1) variance filter (numba JIT).

    h_t = alpha0 + alpha1*sigma2_P_{t-1} + beta1*h_{t-1},  h[0] = h0.
    Pre-sample Parkinson proxy is treated as zero (not used at t=0).
    """
    T = len(sigma2_P)
    h = np.empty(T)
    h[0] = h0
    for t in range(1, T):
        h[t] = alpha0 + alpha1 * sigma2_P[t - 1] + beta1 * h[t - 1]
        if h[t] < 1e-8:
            h[t] = 1e-8
    return h


# ---------------------------------------------------------------------------
# DCC-RGARCH class
# ---------------------------------------------------------------------------

class DCCRGARCH(DCCBase):
    """DCC-RGARCH model with Engle-style DCC correlation recursion.

    Parameters
    ----------
    n_assets : int
        Number of assets N.
    """

    def __init__(self, n_assets: int) -> None:
        super().__init__(n_assets)

        # Stage-1 state
        self.params_stage1: Optional[List[np.ndarray]] = None
        self.loglik_stage1: Optional[float] = None

        # Stage-2 state
        self.params_stage2: Optional[np.ndarray] = None
        self.S: Optional[np.ndarray] = None
        self.loglik_stage2: Optional[float] = None

        # Stored for forecasting
        self.Z: Optional[np.ndarray] = None
        self.Q_last: Optional[np.ndarray] = None
        self.epsilon: Optional[np.ndarray] = None
        self.means: Optional[np.ndarray] = None
        self.sigma2_P_last: Optional[np.ndarray] = None  # (N,) last Parkinson vals

    # ------------------------------------------------------------------
    # Stage-1: RGARCH(1,1) per asset
    # ------------------------------------------------------------------

    @staticmethod
    def parkinson(highs: np.ndarray, lows: np.ndarray) -> np.ndarray:
        """Parkinson (1980) variance estimator.

        sigma2_P_kt = [100 * ln(H_kt / L_kt)]^2 / (4 * ln 2)

        Parameters
        ----------
        highs, lows : np.ndarray, shape (T, N)   raw price levels

        Returns
        -------
        sigma2_P : np.ndarray, shape (T, N)
        """
        log_hl = 100.0 * np.log(highs / lows)
        return log_hl ** 2 / _4LN2

    def _rgarch11_nll(
        self, params: np.ndarray, epsilon: np.ndarray, sigma2_P: np.ndarray
    ) -> float:
        """Negative quasi-Gaussian QML log-likelihood for RGARCH(1,1)."""
        alpha0, alpha1, beta1 = params
        if alpha0 <= 0 or alpha1 < 0 or beta1 < 0 or alpha1 + beta1 >= 1.0:
            return 1e10
        h0 = float(np.var(epsilon))
        h = _rgarch11_filter_nb(sigma2_P, h0, alpha0, alpha1, beta1)
        if np.any(h <= 0) or not np.all(np.isfinite(h)):
            return 1e10
        ll = -0.5 * np.sum(np.log(h) + epsilon ** 2 / h)
        return -ll if np.isfinite(ll) else 1e10

    def fit_stage1(
        self,
        epsilon: np.ndarray,
        sigma2_P: np.ndarray,
    ) -> Tuple[List[np.ndarray], np.ndarray, float]:
        """Fit RGARCH(1,1) for every asset by QML.

        Parameters
        ----------
        epsilon  : np.ndarray, shape (T, N)   demeaned returns
        sigma2_P : np.ndarray, shape (T, N)   Parkinson variance estimates

        Returns
        -------
        params_list  : list of ndarray, length N
        h_all        : np.ndarray, shape (T, N)
        total_loglik : float
        """
        T, N = epsilon.shape
        params_list: List[np.ndarray] = []
        h_all = np.empty((T, N))
        total_ll = 0.0

        for k in range(N):
            eps_k = np.ascontiguousarray(epsilon[:, k])
            sp2_k = np.ascontiguousarray(sigma2_P[:, k])
            var_k = float(np.var(eps_k))
            mean_sp2 = float(np.mean(sp2_k))

            # Initialise: unconditional h = var_k
            # alpha0 ≈ var_k*(1-alpha1-beta1), choose typical values
            x0 = np.array([var_k * 0.05, 0.10, 0.85])
            bounds = [(1e-8, None), (1e-8, 0.999), (1e-8, 0.999)]

            result = minimize(
                self._rgarch11_nll,
                x0,
                args=(eps_k, sp2_k),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
            )
            if not result.success:
                logger.warning(
                    "RGARCH stage-1 asset %d did not converge: %s", k, result.message
                )

            p = result.x.copy()
            if p[1] + p[2] >= 1.0:
                p[2] = max(0.98 - p[1], 1e-8)

            params_list.append(p)
            h0 = float(np.var(eps_k))
            h_all[:, k] = _rgarch11_filter_nb(sp2_k, h0, p[0], p[1], p[2])
            total_ll += -result.fun

        self.params_stage1 = params_list
        self.loglik_stage1 = total_ll
        return params_list, h_all, total_ll

    # ------------------------------------------------------------------
    # Stage-2: Engle DCC (identical to DCC-CARR stage-2)
    # ------------------------------------------------------------------

    def _stage2_nll(
        self,
        params: np.ndarray,
        Z: np.ndarray,
        S: np.ndarray,
        outer_prods: np.ndarray,
    ) -> float:
        zeta1, theta1 = params
        if zeta1 < 0 or theta1 < 0 or zeta1 + theta1 >= 1.0:
            return 1e10
        _, cor = self.engle_dcc_filter(Z, S, zeta1, theta1, outer_prods)
        ll = self.engle_dcc_loglik(Z, cor)
        return -ll if np.isfinite(ll) else 1e10

    def fit_stage2(
        self, Z: np.ndarray, S: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Fit Engle DCC parameters (zeta1, theta1).

        Parameters
        ----------
        Z : np.ndarray, shape (T, N)   standardised residuals
        S : np.ndarray, shape (N, N)   unconditional correlation

        Returns
        -------
        params2 : np.ndarray   [zeta1, theta1]
        loglik2 : float
        """
        outer_prods = np.einsum("ti,tj->tij", Z, Z)
        x0 = np.array([0.05, 0.90])
        bounds = [(1e-6, 0.999), (1e-6, 0.999)]

        result = minimize(
            self._stage2_nll,
            x0,
            args=(Z, S, outer_prods),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if not result.success:
            logger.warning("DCC-RGARCH stage-2 did not converge: %s", result.message)

        zeta1, theta1 = result.x
        if zeta1 + theta1 >= 1.0:
            theta1 = max(0.98 - zeta1, 1e-6)

        self.params_stage2 = np.array([zeta1, theta1])
        self.loglik_stage2 = -result.fun
        return self.params_stage2, self.loglik_stage2

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def _parse_hl_data(self, kwargs: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Extract highs and lows from kwargs."""
        if "highs" in kwargs and "lows" in kwargs:
            return (
                np.asarray(kwargs["highs"], dtype=float),
                np.asarray(kwargs["lows"], dtype=float),
            )
        raise ValueError("DCC-RGARCH requires 'highs' and 'lows' keyword arguments.")

    def fit(self, returns: np.ndarray, **kwargs: Any) -> "DCCRGARCH":
        """Fit the DCC-RGARCH model by two-stage QML.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)   open-to-close returns
        highs   : np.ndarray, shape (T, N)   daily high prices
        lows    : np.ndarray, shape (T, N)   daily low prices

        Returns
        -------
        self
        """
        T, N = returns.shape
        if N != self.n_assets:
            raise ValueError(f"Expected {self.n_assets} assets, got {N}.")
        self.n_obs = T

        highs, lows = self._parse_hl_data(kwargs)
        sigma2_P = self.parkinson(highs, lows)

        # Constant-only mean equation
        means = returns.mean(axis=0)
        epsilon = returns - means

        # ----- Stage 1 -----
        params1, h_all, ll1 = self.fit_stage1(epsilon, sigma2_P)

        Z = epsilon / np.sqrt(h_all)

        # Unconditional correlation
        S = np.corrcoef(Z.T)
        S = (S + S.T) * 0.5
        self.S = S

        # ----- Stage 2 -----
        params2, ll2 = self.fit_stage2(Z, S)
        zeta1, theta1 = self.params_stage2

        # Full-sample filter
        outer_prods = np.einsum("ti,tj->tij", Z, Z)
        Q, cor = self.engle_dcc_filter(Z, S, zeta1, theta1, outer_prods)

        cov = np.empty((T, N, N))
        sigma = np.sqrt(h_all)
        for t in range(T):
            D = np.diag(sigma[t])
            cov_t = D @ cor[t] @ D
            cov[t] = (cov_t + cov_t.T) * 0.5

        # Store results
        self.h_filtered = h_all
        self.cor_filtered = cor
        self.cov_filtered = cov
        self.Z = Z
        self.Q_last = Q[-1].copy()
        self.epsilon = epsilon
        self.means = means
        self.sigma2_P_last = sigma2_P[-1].copy()

        self.n_params = 3 * N + 2 + N
        self.total_loglik = ll1 + ll2

        return self

    def filter_covariances(
        self,
        returns: np.ndarray,
        params: Dict[str, Any],
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run full filtering with an arbitrary parameter set.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)
        params : dict with keys 'stage1', 'stage2', optionally 'means'
        highs, lows : np.ndarray, shape (T, N), keyword

        Returns
        -------
        h : (T, N), cor : (T, N, N), cov : (T, N, N)
        """
        T, N = returns.shape
        highs, lows = self._parse_hl_data(kwargs)
        sigma2_P = self.parkinson(highs, lows)
        means = params.get("means", returns.mean(axis=0))
        epsilon = returns - means

        stage1 = params["stage1"]
        h_all = np.empty((T, N))
        for k in range(N):
            p = stage1[k]
            h0 = float(np.var(epsilon[:, k]))
            h_all[:, k] = _rgarch11_filter_nb(
                np.ascontiguousarray(sigma2_P[:, k]), h0, p[0], p[1], p[2]
            )

        Z = epsilon / np.sqrt(h_all)
        S = np.corrcoef(Z.T)
        S = (S + S.T) * 0.5

        zeta1, theta1 = params["stage2"]
        outer_prods = np.einsum("ti,tj->tij", Z, Z)
        _, cor = self.engle_dcc_filter(Z, S, zeta1, theta1, outer_prods)

        sigma = np.sqrt(h_all)
        cov = np.empty((T, N, N))
        for t in range(T):
            D = np.diag(sigma[t])
            cov_t = D @ cor[t] @ D
            cov[t] = (cov_t + cov_t.T) * 0.5

        return h_all, cor, cov

    def forecast_one_step(self, returns: np.ndarray, **kwargs: Any) -> np.ndarray:
        """One-step-ahead conditional covariance forecast cov_{T+1|T}.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)
        highs, lows : np.ndarray, shape (T, N), keyword

        Returns
        -------
        cov_next : np.ndarray, shape (N, N)
        """
        if self.params_stage1 is None or self.params_stage2 is None:
            raise RuntimeError("Model has not been fitted yet.")

        T, N = returns.shape
        highs, lows = self._parse_hl_data(kwargs)
        sigma2_P = self.parkinson(highs, lows)
        means = returns.mean(axis=0)
        epsilon = returns - means

        h_all = np.empty((T, N))
        for k in range(N):
            p = self.params_stage1[k]
            h0 = float(np.var(epsilon[:, k]))
            h_all[:, k] = _rgarch11_filter_nb(
                np.ascontiguousarray(sigma2_P[:, k]), h0, p[0], p[1], p[2]
            )

        Z = epsilon / np.sqrt(h_all)

        # One-step-ahead h_{T+1}
        h_next = np.array(
            [
                self.params_stage1[k][0]
                + self.params_stage1[k][1] * sigma2_P[-1, k]
                + self.params_stage1[k][2] * h_all[-1, k]
                for k in range(N)
            ]
        )

        # One-step-ahead Q_{T+1|T}
        zeta1, theta1 = self.params_stage2
        outer_prods = np.einsum("ti,tj->tij", Z, Z)
        Q, _ = self.engle_dcc_filter(Z, self.S, zeta1, theta1, outer_prods)

        z_last = Z[-1]
        Q_next = (
            (1.0 - zeta1 - theta1) * self.S
            + zeta1 * np.outer(z_last, z_last)
            + theta1 * Q[-1]
        )
        Q_next = (Q_next + Q_next.T) * 0.5
        q_diag = np.maximum(np.diag(Q_next), 1e-12)
        inv_sqrt = 1.0 / np.sqrt(q_diag)
        cor_next = inv_sqrt[:, None] * Q_next * inv_sqrt[None, :]
        cor_next = (cor_next + cor_next.T) * 0.5
        np.fill_diagonal(cor_next, 1.0)

        D_next = np.diag(np.sqrt(h_next))
        cov_next = D_next @ cor_next @ D_next
        return (cov_next + cov_next.T) * 0.5
