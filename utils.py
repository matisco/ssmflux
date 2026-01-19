from dataclasses import dataclass
import numpy as np


@dataclass
class Prior:
    prior_mean: np.ndarray
    prior_cov: np.ndarray

    def __post_init__(self):
        self._check_initialize()

    def _check_initialize(self):
        x0, P0 = self.prior_mean, self.prior_cov

        if not isinstance(x0, np.ndarray):
            raise ValueError("x0 must be a numpy array")
        if x0.ndim != 1:
            raise ValueError("x0 must be 1D")

        if not isinstance(P0, np.ndarray):
            raise ValueError("P0 must be a numpy array")
        if P0.ndim != 2 or P0.shape[0] != P0.shape[1]:
            raise ValueError("P0 must be square 2D numpy array")
        if x0.shape[0] != P0.shape[0]:
            raise ValueError("dimension mismatch between x0 and P0")


@dataclass
class FilteredResult:
    nll: float
    prior_mean: np.ndarray
    prior_cov: np.ndarray
    pred_state: np.ndarray
    pred_state_cov: np.ndarray
    pred_observation: np.ndarray
    pred_observation_cov: np.ndarray
    pred_observation_inv_std: np.ndarray

