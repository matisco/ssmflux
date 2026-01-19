from typing import NamedTuple, Callable, Optional
from .utils import Prior

import numpy as np
from scipy.optimize import minimize

from .tools.ukf_inference import (ukf_objective,
                                  ukf_filter,
                                  ukf_nll_new_priors,
                                  ukf_css_new_priors,
                                  ukf_simulate,
                                  )
from .utils import FilteredResult


class UKFHyperParams(NamedTuple):
    alpha: float = np.sqrt(3)
    beta: int = 2
    kappa: int = 1


class UnscentedKFFiltered:

    def __init__(self,
                 filtered: FilteredResult,
                 model: "UnscentedKF"):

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


class UnscentedKF:

    def __init__(self,
                 f_transition_map: Callable,
                 f_transition_cov: Callable,
                 f_observation_map: Callable,
                 f_observation_cov: Callable):

        self._observations: Optional[np.ndarray] = None

        self._hyperparams: Optional[UKFHyperParams] = None
        self._prior: Optional[Prior] = None

        self._f_transition_map = f_transition_map
        self._f_transition_cov = f_transition_cov
        self._f_observation_map = f_observation_map
        self._f_observation_cov = f_observation_cov

        self._function_params: Optional[np.ndarray] = None

    @property
    def f_transition_map(self):
        return  self._f_transition_map

    @property
    def f_transition_cov(self):
        return  self._f_transition_cov

    @property
    def f_observation_map(self):
        return  self._f_observation_map

    @property
    def f_observation_cov(self):
        return  self._f_observation_cov

    @property
    def hyperparams(self):
        return  self._hyperparams

    @hyperparams.setter
    def hyperparams(self, hyperparams: UKFHyperParams):
        self._hyperparams = hyperparams

    @property
    def function_params(self):
        return self._function_params

    @function_params.setter
    def function_params(self, function_params: np.ndarray):
        self._function_params = function_params

    @property
    def prior(self):
        return self._prior

    @prior.setter
    def prior(self, prior: Prior):
        self._prior = prior

    @property
    def observations(self):
        return self._observations

    @observations.setter
    def observations(self, observations: np.ndarray):
        self._observations = observations

    @property
    def is_defined(self):
        if (self.prior is not None) and (self.observations is not None) and (self.hyperparams is not None):
            return True

        return False

    def filter(self):
        if not self.is_defined:
            raise RuntimeError('Must be defined before calling filter()')

        observations = self.observations

        prior_mean, prior_cov = self.prior.prior_mean, self.prior.prior_cov

        f_transition_map, f_transition_cov = self._f_transition_map, self._f_transition_cov
        f_observation_map, f_observation_cov = self._f_observation_map, self._f_observation_cov

        alpha, beta, kappa = self._hyperparams.alpha, self._hyperparams.beta, self._hyperparams.kappa

        params = self._function_params

        (nll, prior_mean, prior_cov, pred_state, pred_state_cov, pred_obs, pred_obs_cov, pred_obs_inv_std) = \
                ukf_filter(observations,
                           prior_mean, prior_cov,
                           f_transition_map, f_transition_cov,
                           f_observation_map, f_observation_cov,
                           params,
                           alpha, beta, kappa)

        filtered = FilteredResult(nll, prior_mean, prior_cov, pred_state, pred_state_cov, pred_obs, pred_obs_cov, pred_obs_inv_std)

        return UnscentedKFFiltered(filtered, self)

    def nll(self):
        if not self.is_defined:
            raise RuntimeError('Must be defined before calling filter()')

        observations = self.observations

        prior_mean, prior_cov = self.prior.prior_mean, self.prior.prior_cov

        f_transition_map, f_transition_cov = self._f_transition_map, self._f_transition_cov
        f_observation_map, f_observation_cov = self._f_observation_map, self._f_observation_cov

        alpha, beta, kappa = self._hyperparams.alpha, self._hyperparams.beta, self._hyperparams.kappa

        params = self._function_params

        new_prior_mean = np.empty_like(prior_mean)
        new_prior_cov = np.empty_like(prior_cov)

        nll = ukf_nll_new_priors(observations,
                                 prior_mean, prior_cov,
                                 new_prior_mean, new_prior_cov,
                                 f_transition_map, f_transition_cov,
                                 f_observation_map, f_observation_cov,
                                 params,
                                 alpha, beta, kappa)

        return nll

    def prediction_error(self):
        if not self.is_defined:
            raise RuntimeError('Must be defined before calling prediction_error()')


        observations = self.observations

        prior_mean, prior_cov = self.prior.prior_mean, self.prior.prior_cov

        f_transition_map, f_transition_cov = self._f_transition_map, self._f_transition_cov
        f_observation_map, f_observation_cov = self._f_observation_map, self._f_observation_cov

        alpha, beta, kappa = self._hyperparams.alpha, self._hyperparams.beta, self._hyperparams.kappa

        params = self._function_params

        (_, _, _, _, _, pred_obs, _, _) = \
            ukf_filter(observations,
                       prior_mean, prior_cov,
                       f_transition_map, f_transition_cov,
                       f_observation_map, f_observation_cov,
                       params,
                       alpha, beta, kappa)

        pred_errors = observations - pred_obs
        return pred_errors

    def css(self):
        if not self.is_defined:
            raise RuntimeError('Must be defined before calling filter()')

        observations = self.observations

        prior_mean, prior_cov = self.prior.prior_mean, self.prior.prior_cov

        f_transition_map, f_transition_cov = self._f_transition_map, self._f_transition_cov
        f_observation_map, f_observation_cov = self._f_observation_map, self._f_observation_cov

        alpha, beta, kappa = self._hyperparams.alpha, self._hyperparams.beta, self._hyperparams.kappa

        params = self._function_params

        new_prior_mean = np.empty_like(prior_mean)
        new_prior_cov = np.empty_like(prior_cov)

        css = ukf_css_new_priors(observations,
                                 prior_mean, prior_cov,
                                 new_prior_mean, new_prior_cov,
                                 f_transition_map, f_transition_cov,
                                 f_observation_map, f_observation_cov,
                                 params,
                                 alpha, beta, kappa)

        return css


class UnscentedKFModelResult:

    def __init__(self,
                 observations: np.ndarray,
                 model: "UnscentedKFModel"):

        self._observations = observations
        self._model = model
        self._filtered = None

    @property
    def filtered(self):
        if self._filtered is None:
            self._filtered = self._model.filter(self._observations)

        return self._filtered


class UnscentedKFModel:

    def __init__(self,
                 observation_dim,
                 f_model_params,
                 f_transition_map,
                 f_transition_cov,
                 f_observation_map,
                 f_observation_cov):
        self._hyperparams: Optional[np.ndarray] = None
        self._params: Optional[np.ndarray] = None

        self._f_model_params = f_model_params

        self._observation_dim = observation_dim

        self._ukf = UnscentedKF(f_transition_map, f_transition_cov, f_observation_map, f_observation_cov)

    @property
    def hyperparams(self):
        return self._hyperparams

    @hyperparams.setter
    def hyperparams(self, hyperparams: np.ndarray):
        if not isinstance(hyperparams, np.ndarray):
            raise TypeError('model_hyperparams must be a numpy array')
        self._hyperparams = hyperparams

    @property
    def ukf_hyperparams(self):
        return self._ukf.hyperparams

    @ukf_hyperparams.setter
    def ukf_hyperparams(self, ukf_hyperparams: UKFHyperParams):
        if not isinstance(ukf_hyperparams, UKFHyperParams):
            raise TypeError('ukf_hyperparams must be a UKFHyperParams object')
        values = (ukf_hyperparams.alpha, ukf_hyperparams.beta, ukf_hyperparams.kappa)
        if not isinstance(ukf_hyperparams.alpha, float):
            raise TypeError('ukf_hyperparams.alpha must be an float')
        if not isinstance(ukf_hyperparams.beta, int):
            raise TypeError('ukf_hyperparams.beta must be an integer')
        if not isinstance(ukf_hyperparams.kappa, int):
            raise TypeError('ukf_hyperparams.kappa must be an integer')
        self._ukf.hyperparams = ukf_hyperparams

    @property
    def prior(self):
        return self._ukf.prior

    @prior.setter
    def prior(self, prior: Prior):
        self._ukf.prior = prior

    @property
    def params(self):
        return self._params

    @params.setter
    def params(self, params: np.ndarray):
        self._params = params

    @property
    def is_defined(self):
        return (self.params is not None) and (self.hyperparams is not None) and self._ukf.is_defined

    def fit(self, series):
        theta0 = self._params

        f_transition_map, f_transition_cov, f_observation_map, f_observation_cov =\
            self._ukf.f_transition_map, self._ukf.f_transition_cov, self._ukf.f_observation_map, self._ukf.f_observation_cov

        f_model_params = self._f_model_params

        prior_mean, prior_cov = self.prior.prior_mean, self.prior.prior_cov

        model_hyperparams = self._hyperparams

        alpha, beta, kappa = self.ukf_hyperparams.alpha, self.ukf_hyperparams.beta, self.ukf_hyperparams.kappa

        new_prior_mean = np.empty(prior_mean.shape)
        new_prior_cov = np.empty(prior_cov.shape)

        def obj(x):
            return ukf_objective(x,
                                 series,
                                 f_model_params,
                                 f_transition_map, f_transition_cov,
                                 f_observation_map, f_observation_cov,
                                 model_hyperparams,
                                 prior_mean, prior_cov,
                                 new_prior_mean, new_prior_cov,
                                 alpha, beta, kappa)

        res = minimize(obj, theta0, method='L-BFGS-B',)

        self.params = res.x
        return UnscentedKFModelResult(observations=series,
                                      model=self)

    def filter(self, series):
        ukf_model_params = self._f_model_params(self.hyperparams, self.params)
        self._ukf.observations = series
        self._ukf.function_params = ukf_model_params

        if not self.is_defined:
            raise ValueError('The model has not been defined')

        res = self._ukf.filter()

        self._ukf.observations = None

        return res

    def get_unscented_kf(self) -> UnscentedKF:
        if self.is_defined:
            self._ukf.function_params = self._f_model_params(self.hyperparams, self.params)

        return self._ukf

    def simulate(self, k: int):

        ukf_model_params = self._f_model_params(self.hyperparams, self.params)

        sim_obs, sim_states = ukf_simulate(k, self._observation_dim,
                                           self.prior.prior_mean, self.prior.prior_cov,
                                           self._ukf.f_transition_map, self._ukf.f_transition_cov,
                                           self._ukf.f_observation_map, self._ukf.f_observation_cov,
                                           ukf_model_params)

        return sim_obs, sim_states


