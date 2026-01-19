from functools import cached_property
import numpy as np
from scipy.linalg import solve_discrete_are
from numba import njit

@njit
def steady_state_cov_riccati(observation_map, observation_cov,
                             state_map, state_cov,
                             starter_ss_state_cov=None) -> np.ndarray:
    """
    Args:
        observation_map: design matrix (m * k)
        observation_cov: observation noise matrix (m * m)
        state_map: transition matrix (k * k)
        state_cov: state cov matrix (k * k)
        starter_ss_state_cov: Optional (k * k) warm start matrix

    Returns:
        P: steadystate state covariance matrix

    """

    if starter_ss_state_cov is not None:
        P = starter_ss_state_cov
    else:
        P = state_cov.copy()

    for i in range(10000):
        B = observation_map @ P @ observation_map.T + observation_cov

        FP = state_map @ P
        FPZT = FP @ observation_map.T

        P_new = FP @ state_map.T + state_cov - FPZT @ np.linalg.solve(B, FPZT.T)

        if i % 10 == 0:
            P = (P + P.T) / 2
            P_new = (P_new + P_new.T) / 2
            if np.allclose(P_new, P, atol=1e-6):
                P = P_new
                break
        P = P_new

    return P


def steady_state_cov_lyapunov(observation_map, observation_cov, state_map, state_cov, starter_ss_state_cov=None) -> np.ndarray:
    """

    Args:
        observation_map: design matrix (m * k)
        observation_cov: observation noise matrix (m * m)
        state_map: transition matrix (k * k)
        state_cov: state cov matrix (k * k)
        starter_ss_state_cov: Optional (k * k) warm start matrix

    Returns:
        P_SS: steadystate state covariance matrix

    """

    if starter_ss_state_cov is not None:
        P = starter_ss_state_cov
    else:
        P = state_cov.copy()

    I = np.eye(state_map.shape[0] ** 2)

    for i in range(1000):
        S = observation_map @ P @ observation_map.T + observation_cov
        pred_error_precision = np.linalg.inv(S)
        K = P @ observation_map.T @ pred_error_precision

        A_KC = state_map - K @ observation_map
        vec_rhs = (K @ observation_cov @ K.T + state_cov).reshape(-1, 1)

        # Solve linear system
        vec_P = np.linalg.solve(I - np.kron(A_KC, A_KC), vec_rhs)
        P_new = vec_P.reshape(state_map.shape)

        if i % 10 == 0:
            P = (P + P.T) / 2
            P_new = (P_new + P_new.T) / 2
            if np.allclose(P_new, P, atol=1e-6):
                P = P_new
                break
        P = P_new

    return P



class LTIRepresentation:

    def __init__(self,
                 state_int, state_map, state_cov,
                 observation_int, observation_map, observation_cov):
        self._state_int = state_int
        self._state_map = state_map
        self._state_cov = state_cov
        self._observation_int = observation_int
        self._observation_map = observation_map
        self._observation_cov = observation_cov

    @property
    def state_int(self):
        return self._state_int

    @property
    def state_map(self):
        return self._state_map

    @property
    def state_cov(self):
        return self._state_cov


    # -------- observation --------
    @property
    def observation_int(self):
        return self._observation_int

    @property
    def observation_map(self):
        return self._observation_map

    @property
    def observation_cov(self):
        return self._observation_cov

    @cached_property
    def steady_state_covariance(self) -> np.ndarray:
        return solve_discrete_are(self.state_map.T, self.observation_map.T, self.state_cov, self.observation_cov)

    @property
    def steady_state_observation_covariance(self) -> np.ndarray:
        return self.observation_map @ self.steady_state_covariance @ self.observation_map.T + self.observation_cov

    @cached_property
    def steady_state_observation_precision(self) -> np.ndarray:
        return np.linalg.inv(self.steady_state_observation_covariance)

    @property
    def steady_state_kalman_gain(self) -> np.ndarray:
        return self.steady_state_covariance @ self.observation_map.T @ self.steady_state_observation_precision

    @property
    def posterior_steady_state_covariance(self) -> np.ndarray:
        I_d = np.eye(self.state_map.shape[0])
        updated_P_SS = (I_d - self.steady_state_kalman_gain @ self.observation_map) @ self.steady_state_covariance
        return (updated_P_SS + updated_P_SS.T) / 2


class MutableLTIRepresentation(LTIRepresentation):

    _steady_state_calculation_opts = ("riccati", "lyapunov", "dare")

    @classmethod
    def from_frozen(cls, lti_representation: LTIRepresentation):

        res = cls()
        res.update_representation(state_int=lti_representation.state_int,
                                  state_map=lti_representation.state_map,
                                  state_cov=lti_representation.state_cov,
                                  observation_int=lti_representation.observation_int,
                                  observation_map=lti_representation.observation_map,
                                  observation_cov=lti_representation.observation_cov)

        return res

    def get_frozen(self):
        return LTIRepresentation(self.state_int, self.state_map, self.state_cov,
                                 self.observation_int, self.observation_map, self.observation_cov)

    def __init__(self):
        super().__init__(None, None, None, None, None, None)
        self._steady_state_covariance = None
        self._steady_state_observation_precision = None
        self._steady_state_calculation_method = "dare"

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if hasattr(self, "_steady_state_covariance") and name in {"_state_map", "_state_cov",
                                                                  "_observation_map", "_observation_cov"}:
            self._steady_state_covariance = None
            self._steady_state_observation_precision = None

    def update_representation(self,
                              state_int, state_map, state_cov,
                              observation_int, observation_map, observation_cov):
        self._state_int = state_int
        self._state_map = state_map
        self._state_cov = state_cov
        self._observation_int = observation_int
        self._observation_map = observation_map
        self._observation_cov = observation_cov

        self._steady_state_covariance = None
        self._steady_state_observation_precision = None

    @property
    def steady_state_covariance(self) -> np.ndarray:
        if self._steady_state_covariance is None:
            self._steady_state_covariance = self._calc_steady_state_covariance()
        return self._steady_state_covariance

    def _calc_steady_state_covariance(self):

        Z = self.observation_map
        H = self.observation_cov
        F = self.state_map
        Q = self.state_cov

        method = self._steady_state_calculation_method
        starter_P = self._steady_state_covariance
        if method == 'riccati':
            return steady_state_cov_riccati(Z, H, F, Q, starter_P)

        if method == 'lyapunov':
            return steady_state_cov_lyapunov(Z, H, F, Q, starter_P)

        if method == "dare":
            return solve_discrete_are(self.state_map.T, self.observation_map.T, self.state_cov, self.observation_cov)

        raise ValueError(f"Unknown method {method}")

    @property
    def steady_state_observation_precision(self) -> np.ndarray:
        if self._steady_state_observation_precision is None:
            self._steady_state_observation_precision = np.linalg.inv(self.steady_state_observation_covariance)
        return self._steady_state_observation_precision

    @property
    def steady_state_calculation_method(self):
        return self._steady_state_calculation_method

    @steady_state_calculation_method.setter
    def steady_state_calculation_method(self, value):
        value = value.lower()
        if value not in self._steady_state_calculation_opts:
            raise ValueError(
                f"Invalid steady state calculation option: {value}. Options are {self._steady_state_calculation_opts}")
        self._steady_state_calculation_method = value

    def set_steady_state_calculation(self, value):
        self.steady_state_calculation_method = value
        return self


