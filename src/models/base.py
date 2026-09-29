"""Base class for DCC-family multivariate volatility models.

All concrete subclasses use two-stage Quasi-Maximum Likelihood (QML) estimation:
  Stage 1: univariate volatility/range model per asset
  Stage 2: multivariate correlation dynamics
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)


class DCCBase(ABC):
    """Abstract base class for DCC-family multivariate volatility models.

    Subclasses implement the two-stage QML procedure and provide model-specific
    variance/range dynamics together with a stage-2 correlation recursion.

    Shared state (populated by subclass ``fit`` calls)
    ---------------------------------------------------
    n_assets : int
    n_obs : int
    n_params : int
    total_loglik : float
    h_filtered : np.ndarray, shape (T, N)   conditional variances or range proxies
    cor_filtered : np.ndarray, shape (T, N, N)
    cov_filtered : np.ndarray, shape (T, N, N)
    """

    def __init__(self, n_assets: int) -> None:
        self.n_assets: int = n_assets
        self.n_obs: Optional[int] = None
        self.n_params: Optional[int] = None
        self.total_loglik: Optional[float] = None
        self.h_filtered: Optional[np.ndarray] = None
        self.cor_filtered: Optional[np.ndarray] = None
        self.cov_filtered: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fit(self, returns: np.ndarray, **kwargs) -> "DCCBase":
        """Fit the model to data by two-stage QML.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)
            Asset open-to-close log returns (or percentage log returns).
        **kwargs
            Model-specific extra data (e.g. highs, lows, opens, ranges).

        Returns
        -------
        self
        """

    @abstractmethod
    def filter_covariances(
        self, returns: np.ndarray, params: Dict[str, Any], **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run the full filtering recursion for a given parameter set.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)
        params : dict
            Parameter dictionary with keys understood by the subclass.
        **kwargs
            Extra data arrays (highs, lows, opens, ranges, …).

        Returns
        -------
        h : np.ndarray, shape (T, N)   conditional variances / scaled ranges
        cor : np.ndarray, shape (T, N, N)   correlation matrices
        cov : np.ndarray, shape (T, N, N)   covariance matrices
        """

    @abstractmethod
    def forecast_one_step(self, returns: np.ndarray, **kwargs) -> np.ndarray:
        """Produce the one-step-ahead conditional covariance matrix.

        Parameters
        ----------
        returns : np.ndarray, shape (T, N)
            History of returns (same data used in fit, or longer).
        **kwargs
            Model-specific extra data.

        Returns
        -------
        cov_next : np.ndarray, shape (N, N)   cov_{T+1|T}
        """

    # ------------------------------------------------------------------
    # Information criteria
    # ------------------------------------------------------------------

    @property
    def loglikelihood(self) -> float:
        """Total two-stage quasi log-likelihood at optimum."""
        if self.total_loglik is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self.total_loglik

    @property
    def aic(self) -> float:
        """Akaike Information Criterion: -2*LL + 2*k."""
        return -2.0 * self.loglikelihood + 2.0 * self.n_params

    @property
    def bic(self) -> float:
        """Bayesian Information Criterion: -2*LL + k*log(T)."""
        return -2.0 * self.loglikelihood + self.n_params * np.log(self.n_obs)

    # ------------------------------------------------------------------
    # Matrix utilities
    # ------------------------------------------------------------------

    @staticmethod
    def symmetrize(A: np.ndarray) -> np.ndarray:
        """Return (A + A') / 2."""
        return (A + A.T) * 0.5

    @staticmethod
    def nearPD(A: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
        """Project ``A`` onto the cone of symmetric positive-definite matrices.

        Uses eigenvalue flooring: negative or near-zero eigenvalues are raised
        to ``epsilon``.  This regularisation is applied only when needed.

        Parameters
        ----------
        A : np.ndarray, shape (N, N)
        epsilon : float, minimum allowed eigenvalue.

        Returns
        -------
        np.ndarray, shape (N, N)   nearest PD matrix to A.
        """
        A_sym = (A + A.T) * 0.5
        eigvals, eigvecs = np.linalg.eigh(A_sym)
        if np.all(eigvals >= epsilon):
            return A_sym
        logger.debug("nearPD: clipping %d negative eigenvalue(s)", np.sum(eigvals < epsilon))
        eigvals_clipped = np.maximum(eigvals, epsilon)
        A_pd = eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T
        return (A_pd + A_pd.T) * 0.5

    @staticmethod
    def log_det(A: np.ndarray) -> float:
        """Return log|A|, or -inf if A is not positive definite."""
        sign, logdet = np.linalg.slogdet(A)
        return logdet if sign > 0 else -np.inf

    # ------------------------------------------------------------------
    # Shared Engle-style DCC filter (stage 2 for CARR / RGARCH)
    # ------------------------------------------------------------------

    @staticmethod
    def engle_dcc_filter(
        Z: np.ndarray,
        S: np.ndarray,
        zeta1: float,
        theta1: float,
        outer_prods: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Engle (2002) DCC correlation filter.

        Q_t = (1-a-b)*S + a*(z_{t-1}*z_{t-1}') + b*Q_{t-1}
        cor_t = diag(Q_t)^{-1/2} @ Q_t @ diag(Q_t)^{-1/2}

        Parameters
        ----------
        Z : np.ndarray, shape (T, N)   standardised residuals
        S : np.ndarray, shape (N, N)   unconditional correlation (Q initialisation)
        zeta1, theta1 : float          DCC parameters (a, b)
        outer_prods : np.ndarray, shape (T, N, N), optional
            Pre-computed outer products z_t @ z_t'.  Computed here if None.

        Returns
        -------
        Q : np.ndarray, shape (T, N, N)
        cor : np.ndarray, shape (T, N, N)
        """
        T, N = Z.shape
        one_minus = 1.0 - zeta1 - theta1

        if outer_prods is None:
            outer_prods = np.einsum("ti,tj->tij", Z, Z)

        Q = np.empty((T, N, N))
        cor = np.empty((T, N, N))
        Q[0] = S.copy()

        for t in range(1, T):
            Q[t] = one_minus * S + zeta1 * outer_prods[t - 1] + theta1 * Q[t - 1]
            Q[t] = (Q[t] + Q[t].T) * 0.5

        for t in range(T):
            q_diag = np.diag(Q[t])
            # Guard against non-positive diagonal elements
            q_diag = np.maximum(q_diag, 1e-12)
            inv_sqrt = 1.0 / np.sqrt(q_diag)
            cor[t] = inv_sqrt[:, None] * Q[t] * inv_sqrt[None, :]
            cor[t] = (cor[t] + cor[t].T) * 0.5
            np.fill_diagonal(cor[t], 1.0)

        return Q, cor

    @staticmethod
    def engle_dcc_loglik(
        Z: np.ndarray,
        cor: np.ndarray,
    ) -> float:
        """Compute stage-2 log-likelihood for an Engle DCC model.

        LL_2 = -0.5 * sum_t [log|cor_t| + z_t' cor_t^{-1} z_t - z_t' z_t]

        Parameters
        ----------
        Z : np.ndarray, shape (T, N)
        cor : np.ndarray, shape (T, N, N)

        Returns
        -------
        float  (positive = better)
        """
        T = Z.shape[0]
        ll = 0.0
        for t in range(T):
            C = cor[t]
            sign, logdet = np.linalg.slogdet(C)
            if sign <= 0:
                return -np.inf
            try:
                z = Z[t]
                quad = float(z @ np.linalg.solve(C, z))
                ll += -0.5 * (logdet + quad - float(z @ z))
            except np.linalg.LinAlgError:
                return -np.inf
        return ll if np.isfinite(ll) else -np.inf

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a brief text summary of fitted model statistics."""
        lines = [
            f"{self.__class__.__name__}",
            f"  Observations : {self.n_obs}",
            f"  Assets       : {self.n_assets}",
            f"  Parameters   : {self.n_params}",
            f"  Log-Lik      : {self.total_loglik:.4f}" if self.total_loglik else "  Log-Lik: (not fitted)",
            f"  AIC          : {self.aic:.4f}" if self.total_loglik else "",
            f"  BIC          : {self.bic:.4f}" if self.total_loglik else "",
        ]
        return "\n".join(lines)
