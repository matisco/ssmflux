import numpy as np
from numba import njit, float64


@njit(cache=True)
def svd_sqrt(cov):
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals_clipped = np.maximum(eigvals, 0.0)
    sqrt_diag = np.sqrt(eigvals_clipped)
    return eigvecs @ np.diag(sqrt_diag)


@njit(cache=True)
def cholupdate_matrix(L, X):
    for j in range(X.shape[1]):
        L = cholupdate(L, X[:, j])
    return L


@njit(cache=True)
def cholupdate(L, x):
    n = x.shape[0]
    for k in range(n):
        r = np.sqrt(L[k, k] ** 2 + x[k] ** 2)
        c = r / L[k, k]
        s = x[k] / L[k, k]
        L[k, k] = r
        if k < n - 1:
            L[k+1:n, k] = (L[k+1:n, k] + s * x[k+1:n]) / c
            x[k+1:n] = c * x[k+1:n] - s * L[k+1:n, k]
    return L


@njit(cache=True)
def choldowndate_matrix(L, X):
    for j in range(X.shape[1]):
        L = chol_downdate(L, X[:, j])
    return L


@njit(cache=True)
def chol_downdate(L, x):
    n = x.shape[0]
    for k in range(n):
        r = np.sqrt(L[k, k]**2 - x[k]**2)
        l = L[k, k]
        xk = x[k]

        L[k, k] = r
        if k < n - 1:
            L[k+1:n, k] = (L[k+1:n, k] * l - x[k+1:n] * xk) / r
            x[k+1:n] = (x[k+1:n] * r - L[k+1:n, k] * xk) / l
    return L


@njit(float64(float64[:], float64[:, :], float64[:]), cache=True)
def calc_nll(mean, cov, value):
    L = np.linalg.cholesky(cov)

    pred_error = value - mean
    y = np.linalg.solve(L, pred_error)
    quad_form = np.dot(y, y)

    logdet = 2 * np.sum(np.log(np.diag(L)))

    N = mean.shape[0]
    return (logdet + quad_form + N * np.log(2 * np.pi)) / 2


@njit((float64[:, :], float64[:], float64[:]), cache=True)
def symmetric_psd_inv_vector_solve(A, b, x_out):
    """
    Solve for Ax = b => x = inv(A) b  using cholesky decomposition
    """
    L = np.linalg.cholesky(A)
    x_out[:] = np.linalg.solve(L.T, np.linalg.solve(L, b))


@njit((float64[:, :], float64[:, :], float64[:, :]), cache=True)
def symmetric_psd_inv_matrix_solve(A, B, X_out):
    """
    Solve for AX = B => X = inv(A) B using cholesky decomposition
    """
    L = np.linalg.cholesky(A)
    X_out[:, :] = np.linalg.solve(L.T, np.linalg.solve(L, B))


@njit((float64[:, :], float64[:], float64[:]), cache=True)
def symmetric_psd_vector_inv_solve(A, b, X_out):
    """
    Solve for xA = b => x = b inv(A)  using cholesky decomposition
    """
    L = np.linalg.cholesky(A)
    X_out[:] = np.linalg.solve(L.T, np.linalg.solve(L, b.T)).T


@njit((float64[:, :], float64[:, :], float64[:, :]), cache=True)
def symmetric_psd_matrix_inv_solve(A, B, X_out):
    """
        Solve for XA = B => X = B inv(A) using cholesky decomposition
        """
    L = np.linalg.cholesky(A)
    X_out[:, :] = np.linalg.solve(L.T, np.linalg.solve(L, B.T)).T


