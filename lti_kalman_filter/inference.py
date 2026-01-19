import numpy as np
from numba import njit
from scipy.linalg import solve_discrete_are


@njit(cache=True)
def kf_ss_predict(prior_mean,
                  intercept, linear_map,
                  out_pred_mean):
    out_pred_mean[:] = intercept + linear_map @ prior_mean


@njit(cache=True)
def kf_ss_update(prior_mean, pred_mean,
                 steady_state_kalman_gain, steady_state_obs_precision,
                 true_value,
                 out_post_mean,
                 return_nll):

    pred_error = true_value - pred_mean

    out_post_mean[:] = prior_mean + steady_state_kalman_gain @ pred_error
    if return_nll:
        quad_form = pred_error.T @ steady_state_obs_precision @ pred_error
        logdet = - np.log(np.linalg.det(steady_state_obs_precision))
        obs_dim = pred_mean.shape[0]
        return (logdet + quad_form + obs_dim * np.log(2 * np.pi)) / 2

    return 0.0


@njit(cache=True)
def kf_ss_step(observation,
               prior_mean,
               state_int, state_map,
               obs_int, obs_map,
               out_pred_state,
               out_pred_obs,
               out_post_mean,
               steady_state_kalman_gain, steady_state_obs_precision,
               return_nll):

    out_pred_state[:] = state_int + state_map @ prior_mean

    out_pred_obs[:] = obs_int + obs_map @ out_pred_state

    pred_error = observation - out_pred_obs

    out_post_mean[:] = prior_mean + steady_state_kalman_gain @ pred_error
    if return_nll:
        quad_form = pred_error.T @ steady_state_obs_precision @ pred_error
        logdet = - np.log(np.linalg.det(steady_state_obs_precision))
        obs_dim = observation.shape[0]
        return (logdet + quad_form + obs_dim * np.log(2 * np.pi)) / 2

    return 0.0


@njit(cache=True)
def kf_ss_filter(observations,
                 prior_mean,
                 state_int, state_map,
                 obs_int, obs_map,
                 steady_state_kalman_gain, steady_state_obs_precision):

    time_length, obs_dim = observations.shape
    state_dim = prior_mean.shape[0]

    out_prior_mean = prior_mean.copy()

    pred_state = np.empty((time_length, state_dim))

    pred_obs = np.empty((time_length, obs_dim))

    tot_nll = 0.0

    do_return_nll = True

    for t in range(time_length):

        nll = kf_ss_step(observations[t],
                         out_prior_mean,
                         state_int, state_map,
                         obs_int, obs_map,
                         pred_state[t],
                         pred_obs[t],
                         out_prior_mean,
                         steady_state_kalman_gain, steady_state_obs_precision,
                         do_return_nll)


        tot_nll += nll

    return tot_nll, out_prior_mean, pred_state, pred_obs


@njit
def kf_ss_nll_new_priors(observations,
                         prior_mean,
                         out_prior_mean,
                         state_int, state_map,
                         obs_int, obs_map,
                         steady_state_kalman_gain, steady_state_obs_precision):

    time_length, obs_dim = observations.shape
    state_dim = prior_mean.shape[0]

    out_prior_mean[:] = prior_mean

    pred_state = np.empty((state_dim,))

    pred_obs = np.empty((obs_dim,))

    tot_nll = 0.0

    do_return_nll = True

    for t in range(time_length):
        nll = kf_ss_step(observations[t],
                         out_prior_mean,
                         state_int, state_map,
                         obs_int, obs_map,
                         pred_state,
                         pred_obs,
                         out_prior_mean,
                         steady_state_kalman_gain, steady_state_obs_precision,
                         do_return_nll)

        tot_nll += nll

    return tot_nll


def kf_ss_objective(theta,
                    observations,
                    f_representation,
                    model_hyperparam,
                    prior_mean,
                    out_prior_mean):

    state_int, state_map, state_cov, obs_int, obs_map, obs_cov \
        = f_representation(model_hyperparam, theta)

    steady_state_covariance = solve_discrete_are(state_map.T, obs_map.T, state_cov, obs_cov)
    steady_state_observation_covariance = obs_map @ steady_state_covariance @ obs_map.T + obs_cov
    steady_state_obs_precision = np.linalg.inv(steady_state_observation_covariance)
    steady_state_kalman_gain =  steady_state_covariance @ obs_map.T @ steady_state_obs_precision

    return kf_ss_nll_new_priors(observations,
                                prior_mean,
                                out_prior_mean,
                                state_int, state_map,
                                obs_int, obs_map,
                                steady_state_kalman_gain, steady_state_obs_precision)

