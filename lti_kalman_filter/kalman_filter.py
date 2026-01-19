from typing import Callable, Optional

import numpy as np
from scipy.optimize import minimize

from ..utils import FilteredResult, Prior
from ..tools.kf_inference import kf_filter, kf_objective
from .inference import kf_ss_filter, kf_ss_objective




class KFSteadyStateFiltered:

    def __init__(self,
                 filtered: FilteredResult,
                 model: "KFSteadyState"):

        self._model = model
        self._filtered = filtered

    @property
    def model(self):
        return self._model

    @property
    def filtered(self):
        return self._filtered

    def smooth(self):
        """"""


class KFSteadyState:

    def __init__(self,
                 state_int, state_map, state_cov,
                 observation_int, observation_map, observation_cov):

        self._observations: Optional[np.ndarray] = None

        self._prior_mean: Optional[np.ndarray] = None

        self._state_int = state_int
        self._state_map = state_map
        self._state_cov = state_cov
        self._observation_int = observation_int
        self._observation_map = observation_map
        self._observation_cov = observation_cov

        self._function_params: Optional[np.ndarray] = None

    @property
    def state_int(self):
        return  self._state_int

    @property
    def state_map(self):
        return  self._state_map

    @property
    def state_cov(self):
        return  self._state_cov

    @property
    def observation_int(self):
        return  self._observation_int

    @property
    def observation_map(self):
        return  self._observation_map

    @property
    def observation_cov(self):
        return  self._observation_cov

    @property
    def function_params(self):
        return self._function_params

    @function_params.setter
    def function_params(self, function_params: np.ndarray):
        self._function_params = function_params

    @property
    def prior_mean(self):
        return self._prior_mean

    @prior_mean.setter
    def prior_mean(self, prior: np.ndarray):
        self._prior_mean = prior

    @property
    def observations(self):
        return self._observations

    @observations.setter
    def observations(self, observations: np.ndarray):
        self._observations = observations

    @property
    def is_defined(self):
        if (self.prior_mean is not None) and (self.observations is not None):
            return True

        return False


class KFModelResult:

    def __init__(self,
                 observations: np.ndarray,
                 model: "KFModel"):

        self._observations = observations
        self._model = model
        self._filtered = None

    @property
    def filtered(self):
        if self._filtered is None:
            self._filtered = self._model.filter(self._observations)

        return self._filtered


class KFModel:

    def __init__(self, f_model_params, f_representation):
        self._hyperparams: Optional[np.ndarray] = None
        self._params: Optional[np.ndarray] = None

        self._f_model_params = f_model_params

        self._f_representation = f_representation

        self._prior_mean: Optional[np.ndarray] = None

    @property
    def hyperparams(self):
        return self._hyperparams

    @hyperparams.setter
    def hyperparams(self, hyperparams: np.ndarray):
        if not isinstance(hyperparams, np.ndarray):
            raise TypeError('model_hyperparams must be a numpy array')
        self._hyperparams = hyperparams

    @property
    def prior_mean(self):
        return self._prior_mean

    @prior_mean.setter
    def prior_mean(self, prior_mean: np.ndarray):
        self._prior_mean = prior_mean

    @property
    def params(self):
        return self._params

    @params.setter
    def params(self, params: np.ndarray):
        self._params = params

    @property
    def is_defined(self):
        return (self._params is not None) and (self.hyperparams is not None) and (self.prior_mean is not None)


