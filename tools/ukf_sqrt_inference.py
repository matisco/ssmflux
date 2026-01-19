import numpy as np
from numba import njit, float64, int64, types

from .ukf_inference import compute_weights, ukf_predict_with_cross
from .kf_inference import kf_sqrt_update

# this is not a real sqrt filter cause doing so in python is pointless
# In reality, i think i avoid 1 cholesky call here. that is all


@njit(float64[:, :](float64[:], float64[:, :], float64), cache=True)
def generate_sigma_points_from_std(mean: np.ndarray,
                                   std: np.ndarray,
                                   lambda_: float):
    """
    Generate sigma points and weights for the Unscented Kalman Filter.

    Parameters:
    -----------
    mean : ndarray, shape (n,)
        State mean vector
    std : ndarray, shape (n, n)
        State std matrix (cholesky of covariance)
    lambda_ : float

    Returns:
    --------
    sigma_points : ndarray, shape (2n+1, n)
        Generated sigma points
    """
    dim = mean.shape[0]

    sqrt_P = np.sqrt((dim + lambda_)) * std

    sigma_points = np.zeros((2 * dim + 1, dim))
    sigma_points[0] = mean
    for i in range(dim):
        sigma_points[i + 1]       = mean + sqrt_P[:, i]
        sigma_points[dim + i + 1] = mean - sqrt_P[:, i]

    return sigma_points


@njit(cache=True)
def ukf_sqrt_predict(prior_mean, prior_std,
                     f_map, f_uncertainty_cov,
                     t, params,
                     lambda_, weights_mean, weights_cov,
                     out_pred_mean, out_pred_std):

    dim_out = out_pred_mean.shape[0]

    sigma_points = generate_sigma_points_from_std(prior_mean, prior_std, lambda_)

    sigma_points_pred = np.empty((sigma_points.shape[0], dim_out))
    sigma_points_cov = np.empty((sigma_points.shape[0], dim_out, dim_out))
    for i, sp in enumerate(sigma_points):
        sigma_points_pred[i] = f_map(sp, t, params)
        sigma_points_cov[i] = f_uncertainty_cov(sp, t, params)

    out_pred_mean[:] = np.sum(weights_mean[:, None] * sigma_points_pred, axis=0)
    out_pred_std[:, :] = np.sum(weights_mean[:, None, None] * sigma_points_cov, axis=0)

    n = sigma_points_pred.shape[0]
    for i in range(n):
        y = sigma_points_pred[i] - out_pred_mean
        out_pred_std += weights_cov[i] * np.outer(y, y)

    out_pred_std[:, :] = 0.5 * (out_pred_std + out_pred_std.T)
    out_pred_std[:, :] = np.linalg.cholesky(out_pred_std)


@njit(cache=True)
def ukf_sqrt_predict_with_cross(prior_mean, prior_std,
                                f_map, f_uncertainty_cov,
                                t, params,
                                lambda_, weights_mean, weights_cov,
                                out_pred_mean, out_pred_std, out_pred_cross):

    dim_in = prior_mean.shape[0]
    dim_out = out_pred_mean.shape[0]

    sigma_points = generate_sigma_points_from_std(prior_mean, prior_std, lambda_)

    sigma_points_pred = np.empty((sigma_points.shape[0], dim_out))
    sigma_points_cov = np.empty((sigma_points.shape[0], dim_out, dim_out))
    for i, sp in enumerate(sigma_points):
        sigma_points_pred[i] = f_map(sp, t, params)
        sigma_points_cov[i] = f_uncertainty_cov(sp, t, params)

    out_pred_mean[:] = np.sum(weights_mean[:, None] * sigma_points_pred, axis=0)
    out_pred_std[:, :] = np.sum(weights_mean[:, None, None] * sigma_points_cov, axis=0)

    n = sigma_points_pred.shape[0]
    out_pred_cross[:, :] = np.zeros((dim_in, dim_out))

    for i in range(n):
        y = sigma_points_pred[i] - out_pred_mean
        out_pred_std += weights_cov[i] * np.outer(y, y)
        out_pred_cross += weights_cov[i] * np.outer(sigma_points[i] - prior_mean, y)
    out_pred_std[:, :] = 0.5 * (out_pred_std + out_pred_std.T)
    out_pred_std[:, :] = np.linalg.cholesky(out_pred_std)


@njit(cache=True)
def ukf_sqrt_filter(observations,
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
    prior_std = np.linalg.cholesky(prior_cov)

    pred_state = np.empty((time_len, state_dim))
    pred_state_std = np.empty((time_len, state_dim, state_dim))

    pred_obs = np.empty((time_len, obs_dim))
    pred_obs_std = np.empty((time_len, obs_dim, obs_dim))
    out_pred_obs_inv_std = np.empty((time_len, obs_dim, obs_dim))

    cross_cov_prior_state_obs = np.empty((state_dim, obs_dim))

    tot_nll = 0

    do_return_nll = True

    for t in range(time_len):

        ukf_sqrt_predict(prior_mean, prior_std,
                    f_transition_map, f_transition_cov,
                    t, params,
                    lambda_, weights_mean, weights_cov,
                    pred_state[t], pred_state_std[t])

        ukf_sqrt_predict_with_cross(pred_state[t], pred_state_std[t],
                               f_observation_map, f_observation_cov,
                               t, params,
                               lambda_, weights_mean, weights_cov,
                               pred_obs[t], pred_obs_std[t], cross_cov_prior_state_obs[:, :])

        tot_nll += kf_sqrt_update(pred_state[t], pred_state_std[t],
                                  pred_obs[t], pred_obs_std[t], cross_cov_prior_state_obs[:, :],
                                  observations[t],
                                  prior_mean, prior_std, out_pred_obs_inv_std[t],
                                  do_return_nll)

    return (tot_nll, prior_mean, prior_std @ prior_std.T,
            pred_state, pred_state_std, pred_obs, pred_obs_std, out_pred_obs_inv_std)

