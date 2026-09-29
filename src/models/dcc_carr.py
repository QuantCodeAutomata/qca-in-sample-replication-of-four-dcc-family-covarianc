"""DCC-CARR model: CARR(1,1) stage-1 + Engle DCC stage-2.

Two-stage QML estimation using daily price ranges as the volatility proxy.

Stage 1 – CARR(1,1) per asset (Chou 2005):
    R_kt      = 100 * ln(H_kt / L_kt)           daily range (%)
    lambda_kt = alpha_k0 + alpha_k1*R_{k,t-1} + beta_k1*lambda_{k,t-1}
    u_kt      = R_kt / lambda_kt  ~ Exp(1)  (unit-mean exponential)

    Scaling to return volatility:
    adj_k          = std(eps_k) / mean_t(lambda_kt)
    lambda_star_kt = adj_k * lambda_kt
    z_CARR_kt      = eps_kt / lambda_star_kt

Stage 2 – Engle (2002) DCC:
    Q_t   = (1-a-b)*S + a*(z_{t-1}*z_{t-1}') + b*Q_{t-1}
    cor_t = diag(Q_t)^{-1/2} @ Q_t @ diag(Q_t)^{-1/2}

References
----------
Chou, R.Y. (2005) – Forecasting Financial Volatilities with Extreme Values:
The Conditional Autoregressive Range (CARR) Model. Journal of Money, Credit
and Banking 37(3).
Engle, R.F. (2002) – Dynamic Conditional Correlation. JBES 20(3).
"""

import numpy as np
import logging
from typing import Any, Dict, List, Optional, Tuple

from numba import njit
from scipy.optimize import minimize

from .base import DCCBase

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Numba-accelerated CARR(1,1) filter
# ---------------------------------------------------------------------------

@njit(cache=True)
def _carr11_filter_nb(
    R: np.ndarray,
    lambda0: float,
    alpha0: float,
    alpha1: float,
    beta1: float,
) -> np.ndarray:
    """CARR(1,1) conditional-range filter (numba JIT).

    lambda_t = alpha0 + alpha1*R_{t-1} + beta1*lambda_{t-1},  lambda[0] = lambda0.
    """
    T = len(R)
    lam = np.empty(T)
    lam[0] = lambda0
    for t in range(1, T):
        lam[t] = alpha0 + alpha1 * R[t - 1] + beta1 * lam[t - 1]
        if lam[t] < 1e-8:
            lam[t] = 1e-8
    return lam


# ---------------------------------------------------------------------------
# DCC-CARR class
# ---------------------------------------------------------------------------

class DCCCARR(DCCBase):
    """DCC-CARR model with Engle-style DCC correlation recursion.

    Parameters
    ----------
    n_assets : int
        Number of assets N.
    """

    def __init__(self, n_assets: int) -> None:
        super().__init__(n_assets)

        # Stage-1 state
        self.params_stage1: Optional[List[np.ndarray]] = None  # [(a0,a1,b1), …]
        self.adj: Optional[np.ndarray] = None                   # (N,) adj_k
        self.loglik_stage1: Optional[float] = None

        # Stage-2 state
        self.params_stage2: Optional[np.ndarray] = None  # [zeta1, theta1]
        self.S: Optional[np.ndarray] = None              # unconditional corr
        self.loglik_stage2: Optional[float] = None

        # Stored for forecasting
        self.Z: Optional[np.ndarray] = None
        self.lambda_star: Optional[np.ndarray] = None
        self.Q_last: Optional[np.ndarray] = None
        self.epsilon: Optional[np.ndarray] = None
        self.means: Optional[np.ndarray] = None
        self.R_last: Optional[np.ndarray] = None    # last observed ranges (N,)
        self.lam_last: Optional[np.ndarray] = None  # last lambda_t (N,)

    # ------------------------------------------------------------------
    # Stage-1: CARR(1,1) per asset
    # ------------------------------------------------------------------

    def _carr11_nll(self, params: np.ndarray, R: np.ndarray) -> float:
        """Negative QML log-likelihood for CARR(1,1) on a single asset.

        Exponential likelihood: LL = sum_t [-log(lambda_t) - R_t/lambda_t].
        """
        alpha0, alpha1, beta1 = params
        if alpha0 <= 0 or alpha1 < 0 or beta1 < 0 or alpha1 + beta1 >= 1.0:
            return 1e10
        lambda0 = float(np.mean(R))
        lam = _carr11_filter_nb(R, lambda0, alpha0, alpha1, beta1)
        if np.any(lam <= 0) or not np.all(np.isfinite(lam)):
            return 1e10
        ll = np.sum(-np.log(lam) - R / lam)
        return -ll if np.isfinite(ll) else 1e10

    def fit_stage1(
        self,
        epsilon: np.ndarray,
        ranges: np.ndarray,
    ) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, float]:
        """Fit CARR(1,1) for every asset and compute scaled lambda.

        Parameters
        ----------
        epsilon : np.ndarray, shape (T, N)   demeaned open-to-close returns
        ranges  : np.ndarray, shape (T, N)   R_kt = 100*ln(H_kt/L_kt)

        Returns
        -------
        params_list   : list of ndarray, length N
        lambda_star   : np.ndarray, shape (T, N)   adj-scaled lambda
        Z             : np.ndarray, shape (T, N)   eps / lambda_star
        total_loglik  : float
        """
        T, N = ranges.shape
        params_list: List[np.ndarray] = []
        lambda_all = np.empty((T, N))
        total_ll = 0.0

        for k in range(N):
            R_k = np.ascontiguousarray(ranges[:, k])
            mean_R = float(np.mean(R_k))
            # Initial: (alpha0, alpha1, beta1) s.t. unconditional mean = mean_R
            # E[lambda] = alpha0 / (1 - alpha1 - beta1) = mean_R
            x0 = np.array([mean_R * 0.05, 0.10, 0.85])
            bounds = [(1e-8, None), (1e-8, 0.999), (1e-8, 0.999)]

            result = minimize(
                self._carr11_nll,
                x0,
                args=(R_k,),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
            )
            if not result.success:
                logger.warning(
                    "CARR stage-1 asset %d did not converge: %s", k, result.message
                )

            p = result.x.copy()
            if p[1] + p[2] >= 1.0:
                p[2] = max(0.98 - p[1], 1e-8)

            params_list.append(p)
            lambda0 = float(np.mean(R_k))
            lambda_all[:, k] = _carr11_filter_nb(R_k, lambda0, p[0], p[1], p[2])
            total_ll += -result.fun

        # Scaling: adj_k = std(eps_k) / mean(lambda_k)
        adj = np.std(epsilon, axis=0) / np.mean(lambda_all, axis=0)
        lambda_star = lambda_all * adj[np.newaxis, :]  # (T, N)
        Z = epsilon / lambda_star                       # standardised residuals

        self.params_stage1 = params_list
        self.adj = adj
        self.loglik_stage1 = total_ll
        return params_list, lambda_star, Z, total_ll

    # ------------------------------------------------------------------
    # Stage-2: Engle DCC
    # ------------------------------------------------------------------

    def _stage2_nll(
        self,
        params: np.ndarray,
        Z: np.ndarray,
        S: np.ndarray,
        outer_prods: np.ndarray,
    ) -> float:
        """Negative stage-2 log-likelihood for Engle DCC."""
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
            logger.warning("DCC-CARR stage-2 did not converge: %s", result.message)

        zeta1, theta1 = result.x
        if zeta1 + theta1 >= 1.0:
            theta1 = max(0.98 - zeta1, 1e-6)

        self.params_stage2 = np.array([zeta1, theta1])
        self.loglik_stage2 = -result.fun
        return self.params_stage2, self.loglik_stage2

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def _parse_range_data(
        self,
        kwargs: Dict[str, Any],
    ) -> np.ndarray:
        """Extract or compute daily ranges from kwargs.

        Accepts either ``ranges`` (T×N) or ``highs`` + ``lows`` price arrays.
        """
        if "ranges" in kwargs:
            return np.asarray(kwargs["ranges"], dtype=float)
        if "highs" in kwargs and "lows" in kwargs:
            H = np.asarray(kwargs["highs"], dtype=float)
            L = np.asarray(kwargs["lows"], dtype=float)
            return 100.0 * np.log(H / L)
        raise ValueError(
            "DCC-CARR requires either 'ranges' or ('highs', 'lows') keyword arguments."
        )

    def fit(self, returns: np.ndarray, **kwargs: Any) -> "DCCCARR":
        """Fit the DCC-CARR model by two-stage QML.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)
            Asset open-to-close returns.
        ranges : np.ndarray, shape (T, N), keyword   100*ln(H/L)
            OR
        highs, lows : np.ndarray, shape (T, N), keywords   raw price levels

        Returns
        -------
        self
        """
        T, N = returns.shape
        if N != self.n_assets:
            raise ValueError(f"Expected {self.n_assets} assets, got {N}.")
        self.n_obs = T

        ranges = self._parse_range_data(kwargs)

        # Constant-only mean equation
        means = returns.mean(axis=0)
        epsilon = returns - means

        # ----- Stage 1 -----
        params1, lambda_star, Z, ll1 = self.fit_stage1(epsilon, ranges)

        # Unconditional correlation of standardised residuals
        S = np.corrcoef(Z.T)
        S = (S + S.T) * 0.5
        self.S = S

        # ----- Stage 2 -----
        params2, ll2 = self.fit_stage2(Z, S)
        zeta1, theta1 = self.params_stage2

        # Full-sample filter
        outer_prods = np.einsum("ti,tj->tij", Z, Z)
        Q, cor = self.engle_dcc_filter(Z, S, zeta1, theta1, outer_prods)

        # Covariance: D_t = diag(lambda_star), cov_t = D_t @ cor_t @ D_t
        cov = np.empty((T, N, N))
        for t in range(T):
            D = np.diag(lambda_star[t])
            cov_t = D @ cor[t] @ D
            cov[t] = (cov_t + cov_t.T) * 0.5

        # Store results
        self.h_filtered = lambda_star          # store scaled ranges as proxy
        self.cor_filtered = cor
        self.cov_filtered = cov
        self.Z = Z
        self.lambda_star = lambda_star
        self.Q_last = Q[-1].copy()
        self.epsilon = epsilon
        self.means = means
        self.R_last = ranges[-1].copy()
        self.lam_last = lambda_star[-1] / self.adj  # raw lambda (unscaled)

        # 3 CARR params × N + 2 DCC params + N mean params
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
        params : dict with keys:
            ``'stage1'`` : list of length N, each [alpha0, alpha1, beta1]
            ``'stage2'`` : array [zeta1, theta1]
            ``'means'``  : array (N,)  (optional)
        **kwargs : ranges / (highs, lows)

        Returns
        -------
        lambda_star : (T, N), cor : (T, N, N), cov : (T, N, N)
        """
        T, N = returns.shape
        ranges = self._parse_range_data(kwargs)
        means = params.get("means", returns.mean(axis=0))
        epsilon = returns - means

        stage1 = params["stage1"]
        lambda_all = np.empty((T, N))
        for k in range(N):
            p = stage1[k]
            R_k = np.ascontiguousarray(ranges[:, k])
            lambda_all[:, k] = _carr11_filter_nb(
                R_k, float(np.mean(R_k)), p[0], p[1], p[2]
            )

        adj = np.std(epsilon, axis=0) / np.mean(lambda_all, axis=0)
        lambda_star = lambda_all * adj[np.newaxis, :]
        Z = epsilon / lambda_star

        S = np.corrcoef(Z.T)
        S = (S + S.T) * 0.5

        zeta1, theta1 = params["stage2"]
        outer_prods = np.einsum("ti,tj->tij", Z, Z)
        _, cor = self.engle_dcc_filter(Z, S, zeta1, theta1, outer_prods)

        cov = np.empty((T, N, N))
        for t in range(T):
            D = np.diag(lambda_star[t])
            cov_t = D @ cor[t] @ D
            cov[t] = (cov_t + cov_t.T) * 0.5

        return lambda_star, cor, cov

    def forecast_one_step(self, returns: np.ndarray, **kwargs: Any) -> np.ndarray:
        """One-step-ahead conditional covariance forecast cov_{T+1|T}.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)
        ranges / (highs, lows) : keyword arrays

        Returns
        -------
        cov_next : np.ndarray, shape (N, N)
        """
        if self.params_stage1 is None or self.params_stage2 is None:
            raise RuntimeError("Model has not been fitted yet.")

        T, N = returns.shape
        ranges = self._parse_range_data(kwargs)
        means = returns.mean(axis=0)
        epsilon = returns - means

        # Re-filter lambda
        lambda_all = np.empty((T, N))
        for k in range(N):
            p = self.params_stage1[k]
            R_k = np.ascontiguousarray(ranges[:, k])
            lambda_all[:, k] = _carr11_filter_nb(
                R_k, float(np.mean(R_k)), p[0], p[1], p[2]
            )

        lambda_star = lambda_all * self.adj[np.newaxis, :]
        Z = epsilon / lambda_star

        # One-step-ahead lambda_{T+1}
        lam_next_raw = np.array(
            [
                self.params_stage1[k][0]
                + self.params_stage1[k][1] * ranges[-1, k]
                + self.params_stage1[k][2] * lambda_all[-1, k]
                for k in range(N)
            ]
        )
        lambda_star_next = lam_next_raw * self.adj

        # One-step-ahead Q_{T+1|T}
        zeta1, theta1 = self.params_stage2
        outer_prods = np.einsum("ti,tj->tij", Z, Z)
        Q, cor = self.engle_dcc_filter(Z, self.S, zeta1, theta1, outer_prods)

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

        D_next = np.diag(lambda_star_next)
        cov_next = D_next @ cor_next @ D_next
        return (cov_next + cov_next.T) * 0.5
