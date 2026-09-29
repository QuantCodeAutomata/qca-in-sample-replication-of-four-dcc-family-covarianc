"""DCC-GARCH model: GARCH(1,1) stage-1 + Tse-Tsui direct correlation stage-2.

Two-stage QML estimation following the paper's DCC-GARCH specification:

Stage 1 – GARCH(1,1) per asset:
    h_kt = alpha_k0 + alpha_k1 * eps_{k,t-1}^2 + beta_k1 * h_{k,t-1}
    z_kt  = eps_kt / sqrt(h_kt)

Stage 2 – Tse-Tsui direct correlation recursion (M=30 rolling window):
    cor_t = (1-zeta1-theta1)*cor_bar + zeta1*Xi_{t-1} + theta1*cor_{t-1}
    Xi_{t-1} = rolling sample correlation of z over the M days ending at t-1

References
----------
Tse, Y.K. and Tsui, A.K.C. (2002) – A Multivariate GARCH Model with
Time-Varying Correlations. Journal of Business & Economic Statistics 20(3).
"""

import numpy as np
import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

from numba import njit
from scipy.optimize import minimize

from .base import DCCBase

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Numba-accelerated GARCH(1,1) filter
# ---------------------------------------------------------------------------

@njit(cache=True)
def _garch11_filter_nb(
    epsilon: np.ndarray,
    h0: float,
    alpha0: float,
    alpha1: float,
    beta1: float,
) -> np.ndarray:
    """GARCH(1,1) variance filter (numba JIT).

    h_t = alpha0 + alpha1*eps_{t-1}^2 + beta1*h_{t-1},  h[0] = h0.
    """
    T = len(epsilon)
    h = np.empty(T)
    h[0] = h0
    for t in range(1, T):
        h[t] = alpha0 + alpha1 * epsilon[t - 1] ** 2 + beta1 * h[t - 1]
        if h[t] < 1e-8:
            h[t] = 1e-8
    return h


# ---------------------------------------------------------------------------
# DCC-GARCH class
# ---------------------------------------------------------------------------

class DCCGARCH(DCCBase):
    """DCC-GARCH model with Tse-Tsui-style direct correlation recursion.

    Parameters
    ----------
    n_assets : int
        Number of assets N.
    M : int, default 30
        Rolling window length for the Xi_t shock matrix in the correlation
        recursion.
    """

    def __init__(self, n_assets: int, M: int = 30) -> None:
        super().__init__(n_assets)
        self.M: int = M

        # Stage-1 state
        self.params_stage1: Optional[List[np.ndarray]] = None  # [(a0,a1,b1), …] len N
        self.loglik_stage1: Optional[float] = None

        # Stage-2 state
        self.params_stage2: Optional[np.ndarray] = None  # [zeta1, theta1]
        self.loglik_stage2: Optional[float] = None
        self.cor_bar: Optional[np.ndarray] = None

        # Stored for forecasting
        self.Z: Optional[np.ndarray] = None
        self.epsilon: Optional[np.ndarray] = None
        self.means: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Stage-1: GARCH(1,1) per asset
    # ------------------------------------------------------------------

    def _garch11_nll(self, params: np.ndarray, epsilon: np.ndarray) -> float:
        """Negative QML log-likelihood for GARCH(1,1) on a single asset."""
        alpha0, alpha1, beta1 = params
        if alpha0 <= 0 or alpha1 < 0 or beta1 < 0 or alpha1 + beta1 >= 1.0:
            return 1e10
        h0 = float(np.var(epsilon))
        h = _garch11_filter_nb(epsilon, h0, alpha0, alpha1, beta1)
        if np.any(h <= 0) or not np.all(np.isfinite(h)):
            return 1e10
        ll = -0.5 * np.sum(np.log(h) + epsilon ** 2 / h)
        return -ll if np.isfinite(ll) else 1e10

    def fit_stage1(
        self, epsilon: np.ndarray
    ) -> Tuple[List[np.ndarray], np.ndarray, float]:
        """Fit GARCH(1,1) for every asset by QML.

        Parameters
        ----------
        epsilon : np.ndarray, shape (T, N)   demeaned returns

        Returns
        -------
        params_list : list of np.ndarray, length N  each (alpha0, alpha1, beta1)
        h_all : np.ndarray, shape (T, N)
        total_loglik : float
        """
        T, N = epsilon.shape
        params_list: List[np.ndarray] = []
        h_all = np.empty((T, N))
        total_ll = 0.0

        for k in range(N):
            eps_k = np.ascontiguousarray(epsilon[:, k])
            var_k = float(np.var(eps_k))
            x0 = np.array([var_k * 0.05, 0.10, 0.85])
            bounds = [(1e-8, None), (1e-8, 0.999), (1e-8, 0.999)]

            result = minimize(
                self._garch11_nll,
                x0,
                args=(eps_k,),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
            )
            if not result.success:
                logger.warning(
                    "GARCH stage-1 asset %d did not converge: %s", k, result.message
                )

            p = result.x.copy()
            # Enforce stationarity
            if p[1] + p[2] >= 1.0:
                p[2] = 0.98 - p[1]
                p[2] = max(p[2], 1e-8)

            params_list.append(p)
            h0 = float(np.var(eps_k))
            h_all[:, k] = _garch11_filter_nb(eps_k, h0, p[0], p[1], p[2])
            total_ll += -result.fun

        self.params_stage1 = params_list
        self.loglik_stage1 = total_ll
        return params_list, h_all, total_ll

    # ------------------------------------------------------------------
    # Stage-2: Tse-Tsui direct correlation DCC
    # ------------------------------------------------------------------

    def _precompute_xi(self, Z: np.ndarray) -> np.ndarray:
        """Precompute rolling sample correlation matrices Xi_t for all t.

        Xi[t] is the sample correlation of Z over the window (t-M, t], i.e.
        rows Z[t-M:t].  Returns zero matrix when t < M.

        Parameters
        ----------
        Z : np.ndarray, shape (T, N)

        Returns
        -------
        Xi : np.ndarray, shape (T, N, N)   Xi[t] = Xi_{t-1} at time t in
            the correlation recursion (so cor[t] uses Xi[t]).
        """
        T, N = Z.shape
        Xi = np.zeros((T, N, N))
        for t in range(self.M, T):
            window = Z[t - self.M : t]  # M × N
            corr = np.corrcoef(window.T)
            Xi[t] = (corr + corr.T) * 0.5
        return Xi

    def _dcc_direct_filter(
        self,
        Xi: np.ndarray,
        cor_bar: np.ndarray,
        zeta1: float,
        theta1: float,
    ) -> np.ndarray:
        """Tse-Tsui direct correlation filter.

        cor[t] = (1-zeta1-theta1)*cor_bar + zeta1*Xi[t] + theta1*cor[t-1]

        Parameters
        ----------
        Xi : np.ndarray, shape (T, N, N)   pre-computed rolling correlations
        cor_bar : np.ndarray, shape (N, N)
        zeta1, theta1 : float

        Returns
        -------
        cor : np.ndarray, shape (T, N, N)
        """
        T, N, _ = Xi.shape
        cor = np.empty((T, N, N))
        cor[0] = cor_bar.copy()
        one_minus = 1.0 - zeta1 - theta1

        for t in range(1, T):
            cor_new = one_minus * cor_bar + zeta1 * Xi[t] + theta1 * cor[t - 1]
            cor_new = (cor_new + cor_new.T) * 0.5
            np.fill_diagonal(cor_new, 1.0)
            # Clip off-diagonal to open interval (-1, 1)
            mask = ~np.eye(N, dtype=bool)
            cor_new[mask] = np.clip(cor_new[mask], -0.999, 0.999)
            cor[t] = cor_new

        return cor

    def _stage2_nll(
        self,
        params: np.ndarray,
        Z: np.ndarray,
        cor_bar: np.ndarray,
        Xi: np.ndarray,
    ) -> float:
        """Negative stage-2 log-likelihood for the Tse-Tsui DCC."""
        zeta1, theta1 = params
        if zeta1 < 0 or theta1 < 0 or zeta1 + theta1 >= 1.0:
            return 1e10

        cor = self._dcc_direct_filter(Xi, cor_bar, zeta1, theta1)
        ll = 0.0
        T = Z.shape[0]
        for t in range(T):
            C = cor[t]
            sign, logdet = np.linalg.slogdet(C)
            if sign <= 0:
                return 1e10
            try:
                z = Z[t]
                quad = float(z @ np.linalg.solve(C, z))
                ll += -0.5 * (logdet + quad - float(z @ z))
            except np.linalg.LinAlgError:
                return 1e10

        return -ll if np.isfinite(ll) else 1e10

    def fit_stage2(
        self, Z: np.ndarray, cor_bar: np.ndarray, Xi: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """Fit stage-2 Tse-Tsui DCC correlation parameters (zeta1, theta1).

        Parameters
        ----------
        Z : np.ndarray, shape (T, N)   standardised residuals from stage-1
        cor_bar : np.ndarray, shape (N, N)   unconditional correlation
        Xi : np.ndarray, shape (T, N, N)   pre-computed rolling correlations

        Returns
        -------
        params2 : np.ndarray   [zeta1, theta1]
        loglik2 : float
        """
        x0 = np.array([0.05, 0.90])
        bounds = [(1e-6, 0.999), (1e-6, 0.999)]

        result = minimize(
            self._stage2_nll,
            x0,
            args=(Z, cor_bar, Xi),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if not result.success:
            logger.warning("DCC-GARCH stage-2 did not converge: %s", result.message)

        zeta1, theta1 = result.x
        if zeta1 + theta1 >= 1.0:
            theta1 = max(0.98 - zeta1, 1e-6)

        self.params_stage2 = np.array([zeta1, theta1])
        self.loglik_stage2 = -result.fun
        return self.params_stage2, self.loglik_stage2

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(self, returns: np.ndarray, **kwargs: Any) -> "DCCGARCH":
        """Fit the DCC-GARCH model by two-stage QML.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)
            Asset open-to-close returns.

        Returns
        -------
        self
        """
        T, N = returns.shape
        if N != self.n_assets:
            raise ValueError(f"Expected {self.n_assets} assets, got {N}.")
        self.n_obs = T

        # Constant-only mean equation
        means = returns.mean(axis=0)
        epsilon = returns - means

        # ----- Stage 1 -----
        params1, h_all, ll1 = self.fit_stage1(epsilon)

        # Standardised residuals
        Z = epsilon / np.sqrt(h_all)

        # Unconditional correlation (used as cor_bar and Q_0)
        cor_bar = np.corrcoef(Z.T)
        cor_bar = (cor_bar + cor_bar.T) * 0.5
        self.cor_bar = cor_bar

        # Pre-compute rolling Xi matrices (independent of stage-2 params)
        Xi = self._precompute_xi(Z)

        # ----- Stage 2 -----
        params2, ll2 = self.fit_stage2(Z, cor_bar, Xi)
        zeta1, theta1 = self.params_stage2

        # Full-sample filter
        cor = self._dcc_direct_filter(Xi, cor_bar, zeta1, theta1)

        # Covariance matrices
        sigma = np.sqrt(h_all)  # (T, N)
        cov = np.empty((T, N, N))
        for t in range(T):
            D = np.diag(sigma[t])
            cov_t = D @ cor[t] @ D
            cov[t] = (cov_t + cov_t.T) * 0.5

        # Store results
        self.h_filtered = h_all
        self.cor_filtered = cor
        self.cov_filtered = cov
        self.Z = Z
        self.epsilon = epsilon
        self.means = means

        # 3 GARCH params × N + 2 DCC params + N mean params
        self.n_params = 3 * N + 2 + N
        self.total_loglik = ll1 + ll2

        return self

    def filter_covariances(
        self,
        returns: np.ndarray,
        params: Dict[str, Any],
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the full filtering recursion for an arbitrary parameter set.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)
        params : dict with keys:
            ``'stage1'`` : list of length N, each array [alpha0, alpha1, beta1]
            ``'stage2'`` : array [zeta1, theta1]
            ``'means'``  : array (N,)  (optional; defaults to sample means)

        Returns
        -------
        h   : np.ndarray (T, N)
        cor : np.ndarray (T, N, N)
        cov : np.ndarray (T, N, N)
        """
        T, N = returns.shape
        means = params.get("means", returns.mean(axis=0))
        epsilon = returns - means

        stage1 = params["stage1"]
        h_all = np.empty((T, N))
        for k in range(N):
            p = stage1[k]
            h0 = float(np.var(epsilon[:, k]))
            h_all[:, k] = _garch11_filter_nb(
                np.ascontiguousarray(epsilon[:, k]), h0, p[0], p[1], p[2]
            )

        Z = epsilon / np.sqrt(h_all)
        cor_bar = np.corrcoef(Z.T)
        cor_bar = (cor_bar + cor_bar.T) * 0.5

        zeta1, theta1 = params["stage2"]
        Xi = self._precompute_xi(Z)
        cor = self._dcc_direct_filter(Xi, cor_bar, zeta1, theta1)

        sigma = np.sqrt(h_all)
        cov = np.empty((T, N, N))
        for t in range(T):
            D = np.diag(sigma[t])
            cov_t = D @ cor[t] @ D
            cov[t] = (cov_t + cov_t.T) * 0.5

        return h_all, cor, cov

    def forecast_one_step(self, returns: np.ndarray, **kwargs: Any) -> np.ndarray:
        """One-step-ahead conditional covariance forecast cov_{T+1|T}.

        Uses the fitted parameters and re-filters from the supplied history.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)

        Returns
        -------
        cov_next : np.ndarray, shape (N, N)
        """
        if self.params_stage1 is None or self.params_stage2 is None:
            raise RuntimeError("Model has not been fitted yet.")

        T, N = returns.shape
        means = returns.mean(axis=0)
        epsilon = returns - means

        h_all = np.empty((T, N))
        for k in range(N):
            p = self.params_stage1[k]
            h0 = float(np.var(epsilon[:, k]))
            h_all[:, k] = _garch11_filter_nb(
                np.ascontiguousarray(epsilon[:, k]), h0, p[0], p[1], p[2]
            )

        Z = epsilon / np.sqrt(h_all)

        # One-step-ahead conditional variance
        h_next = np.array(
            [
                self.params_stage1[k][0]
                + self.params_stage1[k][1] * epsilon[-1, k] ** 2
                + self.params_stage1[k][2] * h_all[-1, k]
                for k in range(N)
            ]
        )

        # One-step-ahead correlation
        zeta1, theta1 = self.params_stage2
        Xi = self._precompute_xi(Z)
        cor = self._dcc_direct_filter(Xi, self.cor_bar, zeta1, theta1)

        # cor_next = (1-a-b)*cor_bar + a*Xi_T + b*cor_{T-1}
        Xi_T = Xi[-1]  # rolling window ending at T-1 (last observation)
        cor_next = (
            (1.0 - zeta1 - theta1) * self.cor_bar
            + zeta1 * Xi_T
            + theta1 * cor[-1]
        )
        cor_next = (cor_next + cor_next.T) * 0.5
        np.fill_diagonal(cor_next, 1.0)

        D_next = np.diag(np.sqrt(h_next))
        cov_next = D_next @ cor_next @ D_next
        return (cov_next + cov_next.T) * 0.5
