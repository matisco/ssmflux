import numpy as np
from numba import njit
from .utils import choldowndate_matrix, svd_sqrt


@njit(cache=True)
def kf_predict(prior_mean, prior_cov,
               intercept, linear_map, uncertainty_cov,
               out_pred_mean, out_pred_cov):
    out_pred_mean[:] = intercept + linear_map @ prior_mean
    out_pred_cov[:, :] = linear_map @ prior_cov @ linear_map.T + uncertainty_cov


@njit(cache=True)
def kf_predict_with_cross(prior_mean, prior_cov,
                          intercept, linear_map, uncertainty_cov,
                          out_pred_mean, out_pred_cov, out_pred_cross):
    out_pred_mean[:] = intercept + linear_map @ prior_mean
    out_pred_cov[:, :] = linear_map @ prior_cov @ linear_map.T + uncertainty_cov
    out_pred_cross[:, :] = prior_cov @ linear_map.T


@njit(cache=True)
def kf_update(prior_mean, prior_cov,
              pred_mean, pred_cov, cross_prior_pred,
              true_value,
              out_post_mean, out_post_cov, out_pred_obs_inv_std,
              return_nll):
    # out_prior_prec[:, :] = np.linalg.inv(pred_cov)
    # K = cross_prior_pred @ out_prior_prec
    #
    # pred_error = true_value - pred_mean
    #
    # out_post_mean[:] = prior_mean + K @ pred_error
    # out_post_cov[:, :] = prior_cov - K @ pred_cov @ K.T
    #
    # if return_nll:
    #     quad_form = pred_error.T @ out_prior_prec @ pred_error
    #     logdet = np.log(np.linalg.det(pred_cov))
    #     obs_dim = pred_mean.shape[0]
    #     return (logdet + quad_form + obs_dim * np.log(2 * np.pi)) / 2
    #
    # return 0.0

    obs_dim = true_value.shape[0]

    out_pred_obs_inv_std[:, :] = np.linalg.solve(np.linalg.cholesky(pred_cov), np.eye(obs_dim))
    inv_std_e = out_pred_obs_inv_std @ (true_value - pred_mean)
    inv_std_y = out_pred_obs_inv_std @ cross_prior_pred.T
    yt_inv_cov = inv_std_y.T @  out_pred_obs_inv_std

    out_post_mean[:] = prior_mean + cross_prior_pred @ out_pred_obs_inv_std.T @ inv_std_e
    out_post_cov[:, :] = prior_cov - yt_inv_cov @ pred_cov @ yt_inv_cov.T

    if return_nll:
        quad_form = inv_std_e.T @ inv_std_e
        logdet = - 2.0 * np.sum(np.log(np.diag(out_pred_obs_inv_std)))
        return 0.5 * (logdet + quad_form + obs_dim * np.log(2 * np.pi))

    return 0.0


@njit(cache=True)
def kf_sqrt_update(prior_mean, prior_std,
                   pred_mean, pred_std, cross_prior_pred,
                   true_value,
                   out_post_mean, out_post_std, out_pred_obs_inv_std,
                   return_nll):

    obs_dim = true_value.shape[0]

    out_pred_obs_inv_std[:, :] = np.linalg.solve(pred_std, np.eye(obs_dim))
    inv_std_e = out_pred_obs_inv_std @ (true_value - pred_mean)
    inv_std_y = out_pred_obs_inv_std @ cross_prior_pred.T
    yt_inv_cov = inv_std_y.T @ out_pred_obs_inv_std

    out_post_mean[:] = prior_mean + cross_prior_pred @ out_pred_obs_inv_std.T @ inv_std_e

    # Option 1
    # out_post_std[:, :] = np.linalg.cholesky(prior_std @ prior_std.T
    #                                         - yt_inv_cov @ pred_std @ pred_std.T @ yt_inv_cov.T)

    # Option 2
    # out_post_std[:, :] = svd_sqrt(prior_std @ prior_std.T
    #                               - yt_inv_cov @ pred_std @ pred_std.T @ yt_inv_cov.T)

    # Option 3
    out_post_std[:, :] = prior_std  # choldowndate_matrix works in-place
    out_post_std[:, :] = choldowndate_matrix(out_post_std, yt_inv_cov @ pred_std)

    if return_nll:
        quad_form = inv_std_e.T @ inv_std_e
        logdet = - 2.0 * np.sum(np.log(np.diag(out_pred_obs_inv_std)))
        return 0.5 * (logdet + quad_form + obs_dim * np.log(2 * np.pi))

    return 0.0


@njit(cache=True)
def kf_step(observation,
            prior_mean, prior_cov,
            state_int, state_map, state_cov,
            obs_int, obs_map, obs_cov,
            out_pred_state, out_pred_state_cov,
            out_pred_obs, out_pred_obs_cov, out_pred_obs_inv_std,
            out_post_mean, out_post_cov,
            y, inv_std_y, inv_std_e, yt_inv_cov,
            return_nll):

    out_pred_state[:] = state_int + state_map @ prior_mean
    out_pred_state_cov[:, :] = state_map @ prior_cov @ state_map.T + state_cov

    out_pred_obs[:] = obs_int + obs_map @ out_pred_state
    y[:, :] = out_pred_state_cov @ obs_map.T
    out_pred_obs_cov[:, :] = obs_map @ y + obs_cov

    obs_dim = observation.shape[0]

    out_pred_obs_inv_std[:, :] = np.linalg.solve(np.linalg.cholesky(out_pred_obs_cov), np.eye(obs_dim))
    inv_std_e[:] = out_pred_obs_inv_std @ (observation - out_pred_obs)
    inv_std_y[:, :] = out_pred_obs_inv_std @ y.T
    yt_inv_cov[:, :] = inv_std_y.T @  out_pred_obs_inv_std

    # should i do this, or overwrite the priors?
    out_post_mean[:] = out_pred_state + y @ out_pred_obs_inv_std.T @ inv_std_e
    out_post_cov[:, :] = out_pred_state_cov - yt_inv_cov @ out_pred_obs_cov @ yt_inv_cov.T

    if return_nll:
        quad_form = inv_std_e.T @ inv_std_e
        logdet = - 2.0 * np.sum(np.log(np.diag(out_pred_obs_inv_std)))
        return 0.5 * (logdet + quad_form + obs_dim * np.log(2 * np.pi))

    return 0.0


@njit
def kf_filter(observations,
              prior_mean, prior_cov,
              f_representation,
              params,
              is_time_invariant):

    time_length, obs_dim = observations.shape
    state_dim = prior_mean.shape[0]

    out_prior_mean = prior_mean.copy()
    out_prior_cov = prior_cov.copy()

    pred_state = np.empty((time_length, state_dim))
    pred_state_cov = np.empty((time_length, state_dim, state_dim))

    pred_obs = np.empty((time_length, obs_dim))
    pred_obs_cov = np.empty((time_length, obs_dim, obs_dim))
    pred_obs_inv_std = np.empty((time_length, obs_dim, obs_dim))

    y = np.empty((state_dim, obs_dim))
    inv_std_y = np.empty((obs_dim, state_dim))
    inv_std_e = np.empty((obs_dim, ))
    yt_inv_cov = np.empty((state_dim, obs_dim))

    tot_nll = 0.0

    state_int = np.empty((state_dim,))
    state_map = np.empty((state_dim, state_dim))
    state_cov = np.empty((state_dim, state_dim))

    obs_int = np.empty((obs_dim,))
    obs_map = np.empty((obs_dim, state_dim))
    obs_cov = np.empty((obs_dim, obs_dim))

    f_representation(0, params, state_int, state_map, state_cov, obs_int, obs_map, obs_cov)

    do_return_nll = True

    for t in range(time_length):
        if not is_time_invariant:
            f_representation(t, params, state_int, state_map, state_cov, obs_int, obs_map, obs_cov)

        nll = kf_step(observations[t],
                      out_prior_mean, out_prior_cov,
                      state_int, state_map, state_cov,
                      obs_int, obs_map, obs_cov,
                      pred_state[t], pred_state_cov[t],
                      pred_obs[t], pred_obs_cov[t], pred_obs_inv_std[t],
                      out_prior_mean, out_prior_cov,
                      y, inv_std_y, inv_std_e, yt_inv_cov,
                      do_return_nll)

        tot_nll += nll

    return (tot_nll, out_prior_mean, out_prior_cov,
            pred_state, pred_state_cov, pred_obs, pred_obs_cov, pred_obs_inv_std)


@njit
def kf_nll_new_priors(observations,
                      prior_mean, prior_cov,
                      out_prior_mean, out_prior_cov,
                      f_representation,
                      params,
                      is_time_invariant):
    """
    Compute the negative log-likelihood (NLL) for a sequence of observations
    using a Kalman filter.

    This version updates the priors in-place into `out_prior_mean` and `out_prior_cov`
    for memory efficiency, making it suitable for optimization loops.

    Parameters
    ----------
    observations : array_like
        Observed data sequence.
    prior_mean : array_like
        Initial state mean.
    prior_cov : array_like
        Initial state covariance.
    out_prior_mean : array_like
        Pre-allocated array to store updated priors.
    out_prior_cov : array_like
        Pre-allocated array to store updated priors.
    f_representation : callable
        Function returning system matrices.
    params : array_like
        Model parameters.
    is_time_invariant : bool
        Whether the system matrices are time-invariant.

    Returns
    -------
    tot_nll : float
        Total negative log-likelihood of the observations.
    """

    time_length, obs_dim = observations.shape
    state_dim = prior_mean.shape[0]

    out_prior_mean[:] = prior_mean
    out_prior_cov[:] = prior_cov

    pred_state = np.empty((state_dim,))
    pred_state_cov = np.empty((state_dim, state_dim))

    pred_obs = np.empty((obs_dim,))
    pred_obs_cov = np.empty((obs_dim, obs_dim))
    pred_obs_inv_std = np.empty((obs_dim, obs_dim))

    y = np.empty((state_dim, obs_dim))
    inv_std_y = np.empty((obs_dim, state_dim))
    inv_std_e = np.empty((obs_dim, ))
    yt_inv_cov = np.empty((state_dim, obs_dim))

    tot_nll = 0.0

    state_int = np.empty((state_dim,))
    state_map = np.empty((state_dim, state_dim))
    state_cov = np.empty((state_dim, state_dim))

    obs_int = np.empty((obs_dim,))
    obs_map = np.empty((obs_dim, state_dim))
    obs_cov = np.empty((obs_dim, obs_dim))

    f_representation(0, params, state_int, state_map, state_cov, obs_int, obs_map, obs_cov)

    do_return_nll = True

    for t in range(time_length):
        if not is_time_invariant:
            f_representation(t, params, state_int, state_map, state_cov, obs_int, obs_map, obs_cov)

        nll = kf_step(observations[t],
                      out_prior_mean, out_prior_cov,
                      state_int, state_map, state_cov,
                      obs_int, obs_map, obs_cov,
                      pred_state, pred_state_cov,
                      pred_obs, pred_obs_cov, pred_obs_inv_std,
                      out_prior_mean, out_prior_cov,  # in place prior updating
                      y, inv_std_y, inv_std_e, yt_inv_cov,
                      do_return_nll)

        tot_nll += nll

    return tot_nll


@njit
def _kf_smoother(pred_state, pred_state_cov,
                pred_error, pred_obs_inv_std,
                observation_map, state_map,
                carry_r, carry_n,
                out_smoothed_mean, out_smoothed_cov,
                ):
    """
    Kalman smoother for a linear Gaussian state-space model.

    """
    inv_std_Z = pred_obs_inv_std @ observation_map
    inv_std_Z_squared = inv_std_Z.T @ inv_std_Z

    L_t = state_map @ (np.eye(pred_state.shape[0]) - pred_state_cov @ inv_std_Z_squared)

    carry_r[:] = inv_std_Z.T @ pred_obs_inv_std @ pred_error + L_t.T @ carry_r
    carry_n[:, :] = inv_std_Z_squared + L_t.T @ carry_n @ L_t

    out_smoothed_mean[:] = pred_state + pred_state_cov @ carry_r
    out_smoothed_cov[:, :] = pred_state_cov - pred_state_cov @ carry_n @ pred_state_cov


@njit
def kf_objective(theta,
                 observations,
                 f_model_params,
                 f_representation,
                 model_hyperparam,
                 prior_mean, prior_cov,
                 out_prior_mean, out_prior_cov,
                 is_time_invariant):

    params = f_model_params(model_hyperparam, theta)
    return kf_nll_new_priors(observations,
                             prior_mean, prior_cov,
                             out_prior_mean, out_prior_cov,
                             f_representation,
                             params,
                             is_time_invariant)



