import numpy as np
from numba import njit, float64, int64, types

from .kf_inference import kf_update, kf_predict, kf_predict_with_cross

@njit(float64[:, :](float64[:], float64[:, :], float64), cache=True)
def generate_sigma_points(mean: np.ndarray,
                          cov: np.ndarray,
                          lambda_: float):
    """
    Generate sigma points and weights for the Unscented Kalman Filter.

    Parameters:
    -----------
    mean : ndarray, shape (n,)
        State mean vector
    cov : ndarray, shape (n, n)
        State covariance matrix
    lambda_ : float

    Returns:
    --------
    sigma_points : ndarray, shape (2n+1, n)
        Generated sigma points
    """
    dim = mean.shape[0]

    sqrt_P = np.linalg.cholesky((dim + lambda_) * cov)

    sigma_points = np.zeros((2 * dim + 1, dim))
    sigma_points[0] = mean
    for i in range(dim):
        sigma_points[i + 1]       = mean + sqrt_P[:, i]
        sigma_points[dim + i + 1] = mean - sqrt_P[:, i]

    return sigma_points


@njit(types.Tuple((float64[:], float64[:]))(int64, float64, float64, float64), cache=True)
def compute_weights(dim, alpha, beta, lambda_):

    # lambda_ = alpha**2 * (dim + kappa) - dim
    factor = 1 / (2 * (dim + lambda_))

    Wm = np.full(2 * dim + 1, factor)
    Wc = np.full(2 * dim + 1, factor)
    Wm[0] = lambda_ / (dim + lambda_)
    Wc[0] = lambda_ / (dim + lambda_) + (1 - alpha ** 2 + beta)
    return Wm, Wc


def ukf_predict_map(prior_mean, prior_cov,
                    f_map, uncertainty_cov,
                    t, params, observation_history,
                    lambda_, weights_mean, weights_cov,
                    out_pred_mean, out_pred_cov,
                    ):

    dim_out = out_pred_mean.shape[0]

    sigma_points = generate_sigma_points(prior_mean, prior_cov, lambda_)

    sigma_points_pred = np.empty((sigma_points.shape[0], dim_out))
    for i, sp in enumerate(sigma_points):
        f_map(sp, t, params, observation_history, sigma_points_pred[i])

    out_pred_mean[:] = np.sum(weights_mean[:, None] * sigma_points_pred, axis=0)
    out_pred_cov[:, :] = uncertainty_cov

    for i in range(sigma_points_pred.shape[0]):
        y = sigma_points_pred[i] - out_pred_mean
        out_pred_cov += weights_cov[i] * np.outer(y, y)


def ukf_predict_map_with_cross(prior_mean, prior_cov,
                               f_map, uncertainty_cov,
                               t, params, observation_history,
                               lambda_, weights_mean, weights_cov,
                               out_pred_mean, out_pred_cov, out_pred_cross,
                               ):

    dim_in = prior_mean.shape[0]
    dim_out = out_pred_mean.shape[0]

    sigma_points = generate_sigma_points(prior_mean, prior_cov, lambda_)

    sigma_points_pred = np.empty((sigma_points.shape[0], dim_out))
    for i, sp in enumerate(sigma_points):
        f_map(sp, t, params, observation_history, sigma_points_pred[i])

    out_pred_mean[:] = np.sum(weights_mean[:, None] * sigma_points_pred, axis=0)
    out_pred_cov[:, :] = uncertainty_cov

    n = sigma_points_pred.shape[0]
    out_pred_cross[:, :] = np.zeros((dim_in, dim_out))

    for i in range(sigma_points_pred.shape[0]):
        y = sigma_points_pred[i] - out_pred_mean
        out_pred_cov += weights_cov[i] * np.outer(y, y)
        out_pred_cross += weights_cov[i] * np.outer(sigma_points[i] - prior_mean, y)

    out_pred_cov[:, :] = 0.5 * (out_pred_cov + out_pred_cov.T)


def ukf_predict_cov(prior_mean, prior_cov,
                     f_uncertainty_cov,
                     t, params, observation_history,
                     lambda_, weights_cov,
                     out_pred_cov,
                     ):
    dim_out = out_pred_cov.shape[0]

    sigma_points = generate_sigma_points(prior_mean, prior_cov, lambda_)

    sigma_points_pred_cov = np.empty((sigma_points.shape[0], dim_out, dim_out))
    for i, sp in enumerate(sigma_points):
        f_uncertainty_cov(sp, t, params, observation_history, sigma_points_pred_cov[i])

    out_pred_cov[:, :] = np.sum(weights_cov[:, None, None] * sigma_points_pred_cov, axis=0)


# @njit(cache=True)
def ukf_predict(prior_mean, prior_cov,
                f_map, f_uncertainty_cov,
                t, params, observation_history,
                lambda_, weights_mean, weights_cov,
                out_pred_mean, out_pred_cov,
                ):

    dim_out = out_pred_mean.shape[0]

    sigma_points = generate_sigma_points(prior_mean, prior_cov, lambda_)

    sigma_points_pred = np.empty((sigma_points.shape[0], dim_out))
    sigma_points_cov = np.empty((sigma_points.shape[0], dim_out, dim_out))
    for i, sp in enumerate(sigma_points):
        f_map(sp, t, params, observation_history, sigma_points_pred[i])
        f_uncertainty_cov(sp, t, params, observation_history, sigma_points_cov[i])

    out_pred_mean[:] = np.sum(weights_mean[:, None] * sigma_points_pred, axis=0)
    out_pred_cov[:, :] = np.sum(weights_mean[:, None, None] * sigma_points_cov, axis=0)

    for i in range(sigma_points_pred.shape[0]):
        y = sigma_points_pred[i] - out_pred_mean
        out_pred_cov += weights_cov[i] * np.outer(y, y)


# @njit(cache=True)
def ukf_predict_with_cross(prior_mean, prior_cov,
                           f_map, f_uncertainty_cov,
                           t, params, observation_history,
                           lambda_, weights_mean, weights_cov,
                           out_pred_mean, out_pred_cov, out_pred_cross):

    dim_in = prior_mean.shape[0]
    dim_out = out_pred_mean.shape[0]

    sigma_points = generate_sigma_points(prior_mean, prior_cov, lambda_)

    sigma_points_pred = np.empty((sigma_points.shape[0], dim_out))
    sigma_points_cov = np.empty((sigma_points.shape[0], dim_out, dim_out))
    for i, sp in enumerate(sigma_points):
        f_map(sp, t, params, observation_history, sigma_points_pred[i])
        f_uncertainty_cov(sp, t, params, observation_history, sigma_points_cov[i])

    out_pred_mean[:] = np.sum(weights_mean[:, None] * sigma_points_pred, axis=0)
    out_pred_cov[:, :] = np.sum(weights_mean[:, None, None] * sigma_points_cov, axis=0)

    out_pred_cross[:, :] = np.zeros((dim_in, dim_out))

    for i in range(sigma_points_pred.shape[0]):
        y = sigma_points_pred[i] - out_pred_mean
        out_pred_cov += weights_cov[i] * np.outer(y, y)
        out_pred_cross += weights_cov[i] * np.outer(sigma_points[i] - prior_mean, y)

    out_pred_cov[:, :] = 0.5 * (out_pred_cov + out_pred_cov.T)


# y_t = f_observation_map(x_t; theta_t) + e_t, e_t ~ N(0, H(x_t; theta_t))
# x_{t+1} = f_state_map(x_t; theta_t) + u_t, u_t ~ N(0, Q(x_t; theta_t))

# theta_t are known at time t:
# theta_t = {t, params, input_history, observation_history, predicted_history, prediction_uncertainty_cov, output_array}

# it can be a linear map, in which case
#
# f_map(x_t; theta_t) = a(theta_t) + B(theta_t) x_t
# and here it is of interest to pass a(theta_t) and B(theta_t)
#
# any function can be state dependent or not.
# H could be H(x_t; theta_t) = H(theta_t)
# depending on which we need to propagate state uncertainty or not

# it can be stochastic or not H and/or Q can be 0

# the state can be treated as deterministic and know or unknown and following a distribution

# i want all this to be possible, in the end the user needs to provide the f_maps and the covariances, and pick the algorithm
# possible?



# f_map(x, t, params, input_history, observation_history, predicted_history, prediction_uncertainty_cov, output_array)


def ukf_predict_dispatcher(prior_mean, prior_cov,
                           f_map, f_uncertainty_cov,
                           t, params, observation_history,
                           lambda_, weights_mean, weights_cov,
                           out_pred_mean, out_pred_cov, out_pred_cross,
                           f_map_is_linear, f_uncertainty_cov_is_state_independant,
                           with_cross):

    if f_map_is_linear and f_uncertainty_cov_is_state_independant:
        if with_cross:
            ukf_predict_with_cross(prior_mean, prior_cov,
                                   f_map, f_uncertainty_cov,
                                   t, params, observation_history,
                                   lambda_, weights_mean, weights_cov,
                                   out_pred_mean, out_pred_cov, out_pred_cross)
        else:
            ukf_predict(prior_mean, prior_cov,
                        f_map, f_uncertainty_cov,
                        t, params, observation_history,
                        lambda_, weights_mean, weights_cov,
                        out_pred_mean, out_pred_cov)

    elif f_map_is_linear:
        shp = prior_cov.shape
        int = np.empty(shp)
        f_map_is_linear(np.zeros(shp), t, params, observation_history, int)

        f_map_is_linear(np.zeros(shp), t, params, observation_history, int)


            # @njit(cache=True)
def ukf_step(observation,
             prior_mean, prior_cov,
             f_transition_map, f_transition_cov,
             f_observation_map, f_observation_cov,
             t, params, observation_history,
             lambda_, weights_mean, weights_cov,
             out_pred_state, out_pred_state_cov,
             out_pred_obs, out_pred_obs_cov, out_pred_obs_inv_std,
             out_post_mean, out_post_cov,
             mem_cross_cov_prior_state_obs,
             return_nll):

    ukf_predict(prior_mean, prior_cov,
                f_transition_map, f_transition_cov,
                t, params, observation_history,
                lambda_, weights_mean, weights_cov,
                out_pred_state, out_pred_state_cov)

    ukf_predict_with_cross(out_pred_state, out_pred_state_cov,
                           f_observation_map, f_observation_cov,
                           t, params, observation_history,
                           lambda_, weights_mean, weights_cov,
                           out_pred_obs, out_pred_obs_cov, mem_cross_cov_prior_state_obs)

    return kf_update(out_pred_state, out_pred_state_cov,
                     out_pred_obs, out_pred_obs_cov, mem_cross_cov_prior_state_obs,
                     observation,
                     out_post_mean, out_post_cov, out_pred_obs_inv_std,
                     return_nll)


# @njit(cache=True)
def ukf_filter(observations,
               prior_mean, prior_cov,
               f_transition_map, f_transition_cov,
               f_observation_map, f_observation_cov,
               params,
               alpha, beta, kappa):

    time_len, obs_dim = observations.shape

    state_dim = prior_mean.shape[0]

    lambda_ = alpha ** 2 * (state_dim + kappa) - state_dim

    weights_mean, weights_cov = compute_weights(state_dim, alpha, beta, lambda_)

    prior_mean = prior_mean.copy()
    prior_cov = prior_cov.copy()

    pred_state = np.empty((time_len, state_dim))
    pred_state_cov = np.empty((time_len, state_dim, state_dim))

    pred_obs = np.empty((time_len, obs_dim))
    pred_obs_cov = np.empty((time_len, obs_dim, obs_dim))
    pred_obs_inv_std = np.empty((time_len, obs_dim, obs_dim))

    cross_cov_prior_state_obs = np.empty((state_dim, obs_dim))

    tot_nll = 0

    do_return_nll = True

    for t in range(time_len):

        ukf_predict(prior_mean, prior_cov,
                    f_transition_map, f_transition_cov,
                    t, params, observations[0:t],
                    lambda_, weights_mean, weights_cov,
                    pred_state[t], pred_state_cov[t])

        ukf_predict_with_cross(pred_state[t], pred_state_cov[t],
                               f_observation_map, f_observation_cov,
                               t, params, observations[0:t],
                               lambda_, weights_mean, weights_cov,
                               pred_obs[t], pred_obs_cov[t], cross_cov_prior_state_obs[:, :])

        tot_nll += kf_update(pred_state[t], pred_state_cov[t],
                             pred_obs[t], pred_obs_cov[t], cross_cov_prior_state_obs[:, :],
                             observations[t],
                             prior_mean[:], prior_cov[:, :], pred_obs_inv_std[t],
                             do_return_nll)


    return (tot_nll, prior_mean, prior_cov,
            pred_state, pred_state_cov, pred_obs, pred_obs_cov, pred_obs_inv_std)


# @njit(cache=True)
def ukf_nll_new_priors(observations,
                       prior_mean, prior_cov,
                       out_prior_mean, out_prior_cov,
                       f_transition_map, f_transition_cov,
                       f_observation_map, f_observation_cov,
                       params,
                       alpha, beta, kappa):

    time_len, obs_dim = observations.shape

    state_dim = prior_mean.shape[0]

    lambda_ = alpha ** 2 * (state_dim + kappa) - state_dim

    weights_mean, weights_cov = compute_weights(state_dim, alpha, beta, lambda_)

    out_prior_mean[:] = prior_mean
    out_prior_cov[:] = prior_cov

    pred_state = np.empty((state_dim, ))
    pred_state_cov = np.empty((state_dim, state_dim))

    pred_obs = np.empty((obs_dim, ))
    pred_obs_cov = np.empty((obs_dim, obs_dim))
    pred_obs_inv_std = np.empty((obs_dim, obs_dim))

    cross_cov_prior_state_obs = np.empty((state_dim, obs_dim))

    tot_nll = 0

    do_return_nll = True

    for t in range(time_len):

        ukf_predict(out_prior_mean, out_prior_cov,
                    f_transition_map, f_transition_cov,
                    t, params, observations[0:t],
                    lambda_, weights_mean, weights_cov,
                    pred_state, pred_state_cov)

        ukf_predict_with_cross(pred_state, pred_state_cov,
                               f_observation_map, f_observation_cov,
                               t, params, observations[0:t],
                               lambda_, weights_mean, weights_cov,
                               pred_obs, pred_obs_cov, cross_cov_prior_state_obs)

        tot_nll += kf_update(pred_state, pred_state_cov,
                             pred_obs, pred_obs_cov, cross_cov_prior_state_obs,
                             observations[t],
                             out_prior_mean, out_prior_cov, pred_obs_inv_std,
                             do_return_nll)


    return tot_nll

# @njit(cache=True)
def ukf_css_new_priors(observations,
                       prior_mean, prior_cov,
                       out_prior_mean, out_prior_cov,
                       f_transition_map, f_transition_cov,
                       f_observation_map, f_observation_cov,
                       params,
                       alpha, beta, kappa):

    time_len, obs_dim = observations.shape

    state_dim = prior_mean.shape[0]

    lambda_ = alpha ** 2 * (state_dim + kappa) - state_dim

    weights_mean, weights_cov = compute_weights(state_dim, alpha, beta, lambda_)

    out_prior_mean[:] = prior_mean
    out_prior_cov[:] = prior_cov

    pred_state = np.empty((state_dim, ))
    pred_state_cov = np.empty((state_dim, state_dim))

    pred_obs = np.empty((obs_dim, ))
    pred_obs_cov = np.empty((obs_dim, obs_dim))
    pred_obs_inv_std = np.empty((obs_dim, obs_dim))

    cross_cov_prior_state_obs = np.empty((state_dim, obs_dim))

    css = 0

    do_return_nll = False

    for t in range(time_len):

        ukf_predict(out_prior_mean, out_prior_cov,
                    f_transition_map, f_transition_cov,
                    t, params, observations[0:t],
                    lambda_, weights_mean, weights_cov,
                    pred_state, pred_state_cov)

        ukf_predict_with_cross(pred_state, pred_state_cov,
                               f_observation_map, f_observation_cov,
                               t, params, observations[0:t],
                               lambda_, weights_mean, weights_cov,
                               pred_obs, pred_obs_cov, cross_cov_prior_state_obs)

        kf_update(pred_state, pred_state_cov,
                  pred_obs, pred_obs_cov, cross_cov_prior_state_obs,
                  observations[t],
                  out_prior_mean, out_prior_cov, pred_obs_inv_std,
                  do_return_nll)

        css += np.sum((observations[t] - pred_obs)**2)

    return css

# @njit
def ukf_objective(theta,
                  observations,
                  f_model_params,
                  f_transition_map, f_transition_cov,
                  f_observation_map, f_observation_cov,
                  model_hyperparam,
                  prior_mean, prior_cov,
                  out_prior_mean, out_prior_cov,
                  alpha, beta, kappa):

    params = f_model_params(model_hyperparam, theta)
    nll = ukf_nll_new_priors(observations,
                              prior_mean, prior_cov,
                              out_prior_mean, out_prior_cov,
                              f_transition_map, f_transition_cov,
                              f_observation_map, f_observation_cov,
                              params,
                              alpha, beta, kappa)

    print(f"params: {params}; nll: {nll}")
    return nll


def ukf_simulate(k, observation_dim,
                 prior_mean, prior_cov,
                 f_transition_map, f_transition_cov,
                 f_observation_map, f_observation_cov,
                 params):

    state_dim = prior_mean.shape[0]

    sim_states = np.empty((k, state_dim))
    sim_obs = np.empty((k, observation_dim))

    state_mean = np.empty((state_dim,))
    state_cov = np.empty((state_dim,state_dim))
    obs_mean = np.empty((observation_dim,))
    obs_cov = np.empty((observation_dim, observation_dim))

    current_state =  np.random.multivariate_normal(prior_mean, prior_cov)

    for t in range(k):

        f_transition_map(current_state, t, params, sim_obs[0:t], state_mean)
        f_transition_cov(current_state, t, params, sim_obs[0:t], state_cov)

        current_state = np.random.multivariate_normal(state_mean, state_cov)
        sim_states[t] = current_state

        f_observation_map(current_state, t, params, sim_obs[0:t], obs_mean)
        f_observation_cov(current_state, t, params, sim_obs[0:t], obs_cov)

        sim_obs[t] = np.random.multivariate_normal(obs_mean, obs_cov)

    return sim_obs, sim_states



