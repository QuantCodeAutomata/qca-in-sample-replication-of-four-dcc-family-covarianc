"""DCC-OHLC model: RGARCH(1,1) stage-1 + Popov OHLC direct correlation stage-2.

Two-stage QML estimation.  The stage-1 volatility dynamics are identical to
DCC-RGARCH; the stage-2 correlation shock is replaced by the Popov (2012)
OHLC-based pairwise correlation matrix Phi computed from the most recent
no=5 trading days.

Stage 1 – RGARCH(1,1) per asset (identical to DCC-RGARCH):
    sigma2_P_kt = [100*ln(H_kt/L_kt)]^2 / (4*ln2)
    h_kt        = alpha_k0 + alpha_k1*sigma2_P_{k,t-1} + beta_k1*h_{k,t-1}
    z_kt        = eps_kt / sqrt(h_kt)

Stage 2 – Popov direct correlation recursion:
    cor_t  = (1-a-b)*cor_bar + a*Phi_{t-1} + b*cor_{t-1}
    Phi_{t-1} built from pairwise Popov OHLC correlations over the no=5 days
    ending at t-1:

    For pair (i,j):
        C^o = log(C/O),  H^o = log(H/O),  L^o = log(L/O)
        W   = H^o + L^o - C^o
        cov_zero(X,Y) = mean(X*Y)   (zero-mean, not demeaned)

        rho_ij = [cov0(Co_i,Co_j) + cov0(Co_i,W_j)/2
                  + cov0(W_i,Co_j)/2 + cov0(W_i,W_j)/4]
                 / [sqrt(cov0(Co_i,Co_i) + cov0(Co_i,W_i))
                    * sqrt(cov0(Co_j,Co_j) + cov0(Co_j,W_j))]

    Phi clipped element-wise to [-1,1] and symmetrised.

References
----------
Popov, I. (2012) – Multivariate GARCH Models Using OHLC Prices.  Working paper.
Parkinson, M. (1980) – The Extreme Value Method. Journal of Business 53(1).
"""

import numpy as np
import logging
from typing import Any, Dict, List, Optional, Tuple

from numba import njit
from scipy.optimize import minimize

from .base import DCCBase
from .dcc_rgarch import _rgarch11_filter_nb, DCCRGARCH   # reuse filter + Parkinson

logger = logging.getLogger(__name__)

_4LN2 = 4.0 * np.log(2.0)


# ---------------------------------------------------------------------------
# DCC-OHLC class
# ---------------------------------------------------------------------------

class DCCOHLC(DCCBase):
    """DCC-OHLC model with Popov direct correlation recursion.

    Parameters
    ----------
    n_assets : int
        Number of assets N.
    no : int, default 5
        Rolling window length for the Popov Phi_t shock matrix.
    """

    def __init__(self, n_assets: int, no: int = 5) -> None:
        super().__init__(n_assets)
        self.no: int = no

        # Stage-1 (RGARCH) state – delegated to DCCRGARCH helper
        self.params_stage1: Optional[List[np.ndarray]] = None
        self.loglik_stage1: Optional[float] = None

        # Stage-2 state
        self.params_stage2: Optional[np.ndarray] = None  # [zeta1, theta1]
        self.cor_bar: Optional[np.ndarray] = None
        self.loglik_stage2: Optional[float] = None

        # Stored for forecasting
        self.Z: Optional[np.ndarray] = None
        self.epsilon: Optional[np.ndarray] = None
        self.means: Optional[np.ndarray] = None
        self.sigma2_P_last: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Stage-1: RGARCH(1,1) – identical to DCC-RGARCH
    # ------------------------------------------------------------------

    @staticmethod
    def _parkinson(highs: np.ndarray, lows: np.ndarray) -> np.ndarray:
        return (100.0 * np.log(highs / lows)) ** 2 / _4LN2

    def _rgarch11_nll(
        self, params: np.ndarray, epsilon: np.ndarray, sigma2_P: np.ndarray
    ) -> float:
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
        self, epsilon: np.ndarray, sigma2_P: np.ndarray
    ) -> Tuple[List[np.ndarray], np.ndarray, float]:
        """Fit RGARCH(1,1) for every asset by QML.

        Parameters
        ----------
        epsilon  : np.ndarray, shape (T, N)   demeaned returns
        sigma2_P : np.ndarray, shape (T, N)   Parkinson variance estimates

        Returns
        -------
        params_list  : list of ndarray, length N, each [alpha0, alpha1, beta1]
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
                    "OHLC RGARCH stage-1 asset %d did not converge: %s", k, result.message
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
    # Popov OHLC correlation matrix builder
    # ------------------------------------------------------------------

    def build_popov_matrix(
        self,
        Co: np.ndarray,
        W: np.ndarray,
        t: int,
    ) -> np.ndarray:
        """Compute Phi_{t-1}: the N×N Popov OHLC correlation matrix.

        Uses the no-day window of OHLC intraday returns ending at t-1
        (i.e. rows [t-no, t)).  Returns an N×N zero matrix when t < no.

        Parameters
        ----------
        Co : np.ndarray, shape (T, N)   open-to-close log returns  log(C/O)
        W  : np.ndarray, shape (T, N)   balanced excess  H^o + L^o - C^o
        t  : int   current time index (Phi uses data up to and including t-1)

        Returns
        -------
        Phi : np.ndarray, shape (N, N)   pairwise Popov correlations
        """
        N = Co.shape[1]
        if t < self.no:
            return np.zeros((N, N))

        Co_w = Co[t - self.no : t]   # (no, N)
        W_w  = W[t - self.no : t]    # (no, N)
        n    = self.no

        # Zero-mean moments for each pair
        # cov0(X, Y) = mean(X * Y) = X.T @ Y / n
        # Numerator:  cov0(Co_i, Co_j) + cov0(Co_i,W_j)/2
        #           + cov0(W_i, Co_j)/2 + cov0(W_i, W_j)/4
        # = E[(Co_i + W_i/2)*(Co_j + W_j/2)]
        A = Co_w + 0.5 * W_w   # (no, N);  A_i = Co_i + W_i/2

        # Numerator matrix: (A.T @ A) / n
        numer = (A.T @ A) / n  # (N, N)

        # Denominator for asset k: E[Co_k * Co_k] + E[Co_k * W_k]
        #                        = E[Co_k * (Co_k + W_k)]
        CoCoW = Co_w * (Co_w + W_w)    # (no, N)
        denom_var = CoCoW.mean(axis=0) # (N,)  one value per asset

        # Guard against non-positive denominator (can occur with short windows)
        denom_var = np.maximum(denom_var, 1e-16)
        denom_std = np.sqrt(denom_var)  # (N,)

        # Correlation: Phi_ij = numer_ij / (denom_std_i * denom_std_j)
        Phi = numer / np.outer(denom_std, denom_std)

        # Clip, symmetrise, set diagonal to 1
        Phi = np.clip(Phi, -1.0, 1.0)
        Phi = (Phi + Phi.T) * 0.5
        np.fill_diagonal(Phi, 1.0)

        return Phi

    def _precompute_phi(
        self, Co: np.ndarray, W: np.ndarray
    ) -> np.ndarray:
        """Precompute all Phi matrices.  Phi[t] = Phi_{t-1} at step t.

        Parameters
        ----------
        Co : np.ndarray, shape (T, N)
        W  : np.ndarray, shape (T, N)

        Returns
        -------
        Phi : np.ndarray, shape (T, N, N)
        """
        T, N = Co.shape
        Phi = np.zeros((T, N, N))
        for t in range(self.no, T):
            Phi[t] = self.build_popov_matrix(Co, W, t)
        return Phi

    # ------------------------------------------------------------------
    # Stage-2: direct correlation recursion with Popov shock
    # ------------------------------------------------------------------

    def _ohlc_direct_filter(
        self,
        Phi: np.ndarray,
        cor_bar: np.ndarray,
        zeta1: float,
        theta1: float,
    ) -> np.ndarray:
        """Popov DCC direct correlation filter.

        cor[t] = (1-a-b)*cor_bar + a*Phi[t] + b*cor[t-1]

        Phi[t] is the pre-computed Popov matrix that acts as the shock at step t
        (it uses OHLC data from the no-day window ending at t-1).

        Parameters
        ----------
        Phi : np.ndarray, shape (T, N, N)
        cor_bar : np.ndarray, shape (N, N)
        zeta1, theta1 : float

        Returns
        -------
        cor : np.ndarray, shape (T, N, N)
        """
        T, N, _ = Phi.shape
        cor = np.empty((T, N, N))
        cor[0] = cor_bar.copy()
        one_minus = 1.0 - zeta1 - theta1
        off_diag = ~np.eye(N, dtype=bool)

        for t in range(1, T):
            cor_new = one_minus * cor_bar + zeta1 * Phi[t] + theta1 * cor[t - 1]
            cor_new = (cor_new + cor_new.T) * 0.5
            np.fill_diagonal(cor_new, 1.0)
            cor_new[off_diag] = np.clip(cor_new[off_diag], -0.999, 0.999)
            cor[t] = cor_new

        return cor

    def _stage2_nll(
        self,
        params: np.ndarray,
        Z: np.ndarray,
        cor_bar: np.ndarray,
        Phi: np.ndarray,
    ) -> float:
        """Negative stage-2 log-likelihood for the Popov DCC."""
        zeta1, theta1 = params
        if zeta1 < 0 or theta1 < 0 or zeta1 + theta1 >= 1.0:
            return 1e10

        cor = self._ohlc_direct_filter(Phi, cor_bar, zeta1, theta1)
        T = Z.shape[0]
        ll = 0.0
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
        self,
        Z: np.ndarray,
        cor_bar: np.ndarray,
        Phi: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Fit Popov DCC parameters (zeta1, theta1).

        Parameters
        ----------
        Z       : np.ndarray, shape (T, N)   standardised residuals
        cor_bar : np.ndarray, shape (N, N)   unconditional correlation
        Phi     : np.ndarray, shape (T, N, N) pre-computed Popov shocks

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
            args=(Z, cor_bar, Phi),
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-12},
        )
        if not result.success:
            logger.warning("DCC-OHLC stage-2 did not converge: %s", result.message)

        zeta1, theta1 = result.x
        if zeta1 + theta1 >= 1.0:
            theta1 = max(0.98 - zeta1, 1e-6)

        self.params_stage2 = np.array([zeta1, theta1])
        self.loglik_stage2 = -result.fun
        return self.params_stage2, self.loglik_stage2

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def _parse_ohlc_data(
        self, kwargs: Dict[str, Any]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract opens, highs, lows, closes from kwargs."""
        required = ("opens", "highs", "lows", "closes")
        missing = [k for k in required if k not in kwargs]
        if missing:
            raise ValueError(
                f"DCC-OHLC requires keyword arguments: {required}.  Missing: {missing}"
            )
        return (
            np.asarray(kwargs["opens"],  dtype=float),
            np.asarray(kwargs["highs"],  dtype=float),
            np.asarray(kwargs["lows"],   dtype=float),
            np.asarray(kwargs["closes"], dtype=float),
        )

    def _build_intraday_returns(
        self,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        closes: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute C^o (open-to-close) and W (balanced excess) arrays.

        C^o_kt = log(C_kt / O_kt)
        H^o_kt = log(H_kt / O_kt)
        L^o_kt = log(L_kt / O_kt)
        W_kt   = H^o_kt + L^o_kt - C^o_kt

        Returns
        -------
        Co : np.ndarray, shape (T, N)
        W  : np.ndarray, shape (T, N)
        """
        Co = np.log(closes / opens)
        Ho = np.log(highs  / opens)
        Lo = np.log(lows   / opens)
        W  = Ho + Lo - Co
        return Co, W

    def fit(self, returns: np.ndarray, **kwargs: Any) -> "DCCOHLC":
        """Fit the DCC-OHLC model by two-stage QML.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)   open-to-close returns (in % or log)
        opens   : np.ndarray, shape (T, N)   daily open prices
        highs   : np.ndarray, shape (T, N)   daily high prices
        lows    : np.ndarray, shape (T, N)   daily low prices
        closes  : np.ndarray, shape (T, N)   daily close prices

        Returns
        -------
        self
        """
        T, N = returns.shape
        if N != self.n_assets:
            raise ValueError(f"Expected {self.n_assets} assets, got {N}.")
        self.n_obs = T

        opens, highs, lows, closes = self._parse_ohlc_data(kwargs)

        # Parkinson proxy for stage-1
        sigma2_P = self._parkinson(highs, lows)

        # Constant-only mean equation
        means = returns.mean(axis=0)
        epsilon = returns - means

        # ----- Stage 1: RGARCH(1,1) -----
        params1, h_all, ll1 = self.fit_stage1(epsilon, sigma2_P)
        Z = epsilon / np.sqrt(h_all)

        # Unconditional correlation
        cor_bar = np.corrcoef(Z.T)
        cor_bar = (cor_bar + cor_bar.T) * 0.5
        self.cor_bar = cor_bar

        # ----- Build Popov Phi matrices -----
        Co, W = self._build_intraday_returns(opens, highs, lows, closes)
        Phi = self._precompute_phi(Co, W)

        # ----- Stage 2: Popov direct correlation DCC -----
        params2, ll2 = self.fit_stage2(Z, cor_bar, Phi)
        zeta1, theta1 = self.params_stage2

        # Full-sample filter
        cor = self._ohlc_direct_filter(Phi, cor_bar, zeta1, theta1)

        # Covariance matrices
        sigma = np.sqrt(h_all)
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
        self.sigma2_P_last = sigma2_P[-1].copy()
        # Store last no rows of intraday returns for forecasting
        self._Co_last = Co[-(self.no + 1):]
        self._W_last  = W[-(self.no + 1):]

        # 3 RGARCH × N + 2 DCC + N means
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
        opens, highs, lows, closes : np.ndarray, shape (T, N), keywords

        Returns
        -------
        h : (T, N), cor : (T, N, N), cov : (T, N, N)
        """
        T, N = returns.shape
        opens, highs, lows, closes = self._parse_ohlc_data(kwargs)
        sigma2_P = self._parkinson(highs, lows)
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
        cor_bar = np.corrcoef(Z.T)
        cor_bar = (cor_bar + cor_bar.T) * 0.5

        Co, W = self._build_intraday_returns(opens, highs, lows, closes)
        Phi = self._precompute_phi(Co, W)

        zeta1, theta1 = params["stage2"]
        cor = self._ohlc_direct_filter(Phi, cor_bar, zeta1, theta1)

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
        opens, highs, lows, closes : np.ndarray, shape (T, N), keywords

        Returns
        -------
        cov_next : np.ndarray, shape (N, N)
        """
        if self.params_stage1 is None or self.params_stage2 is None:
            raise RuntimeError("Model has not been fitted yet.")

        T, N = returns.shape
        opens, highs, lows, closes = self._parse_ohlc_data(kwargs)
        sigma2_P = self._parkinson(highs, lows)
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

        # One-step-ahead Phi_{T} – build from data up to T (inclusive)
        Co, W = self._build_intraday_returns(opens, highs, lows, closes)
        # Phi_next uses the no-day window ending at T (index T, using rows T-no:T)
        Phi_next = self.build_popov_matrix(Co, W, T)

        # Phi for all t in [0, T-1] to run historical filter
        Phi = self._precompute_phi(Co, W)
        cor = self._ohlc_direct_filter(Phi, self.cor_bar, *self.params_stage2)

        zeta1, theta1 = self.params_stage2
        cor_next = (
            (1.0 - zeta1 - theta1) * self.cor_bar
            + zeta1 * Phi_next
            + theta1 * cor[-1]
        )
        cor_next = (cor_next + cor_next.T) * 0.5
        np.fill_diagonal(cor_next, 1.0)
        off_diag = ~np.eye(N, dtype=bool)
        cor_next[off_diag] = np.clip(cor_next[off_diag], -0.999, 0.999)

        D_next = np.diag(np.sqrt(h_next))
        cov_next = D_next @ cor_next @ D_next
        return (cov_next + cov_next.T) * 0.5
