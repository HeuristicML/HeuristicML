from __future__ import annotations

import numpy as np


class LinearCCA:
    """Linear Canonical Correlation Analysis via closed-form SVD.

    This implementation uses only linear algebra (eigendecomposition and SVD)
    and optional ridge regularisation. No gradient descent or neural networks
    are involved.
    """

    def __init__(
        self,
        n_components: int = 64,
        reg_x: float = 1e-3,
        reg_y: float = 1e-3,
        scale_by_corr: bool = True,
        l2_normalize: bool = True,
    ) -> None:
        self.n_components = n_components
        self.reg_x = reg_x
        self.reg_y = reg_y
        self.scale_by_corr = scale_by_corr
        self.l2_normalize = l2_normalize

        self.mean_x: np.ndarray | None = None
        self.mean_y: np.ndarray | None = None
        self.A: np.ndarray | None = None  # projection for X (d_x x k)
        self.B: np.ndarray | None = None  # projection for Y (d_y x k)
        self.corrs: np.ndarray | None = None  # canonical correlations

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "LinearCCA":
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        if X.shape[0] != Y.shape[0]:
            raise ValueError("X and Y must have the same number of samples")
        n, d_x = X.shape
        _, d_y = Y.shape
        if n < 2:
            raise ValueError("At least two samples are required for CCA")

        # Centre data
        mean_x = X.mean(axis=0)
        mean_y = Y.mean(axis=0)
        Xc = X - mean_x
        Yc = Y - mean_y

        # Covariance and cross-covariance
        scale = 1.0 / (n - 1)
        Cxx = Xc.T @ Xc * scale
        Cyy = Yc.T @ Yc * scale
        Cxy = Xc.T @ Yc * scale

        # Ridge regularisation on the diagonals for numerical stability
        Cxx.flat[:: d_x + 1] += self.reg_x
        Cyy.flat[:: d_y + 1] += self.reg_y

        # Whitening transforms via eigendecomposition
        eig_x, Vx = np.linalg.eigh(Cxx)
        eig_y, Vy = np.linalg.eigh(Cyy)
        eig_x = np.maximum(eig_x, 1e-12)
        eig_y = np.maximum(eig_y, 1e-12)

        Dxm12 = np.diag(1.0 / np.sqrt(eig_x))
        Dym12 = np.diag(1.0 / np.sqrt(eig_y))
        Wx = Vx @ Dxm12 @ Vx.T  # Cxx^{-1/2}
        Wy = Vy @ Dym12 @ Vy.T  # Cyy^{-1/2}

        # Whitened cross-covariance and SVD
        T = Wx @ Cxy @ Wy
        U, s, Vt = np.linalg.svd(T, full_matrices=False)

        r = U.shape[1]
        k = min(self.n_components, r)
        U_k = U[:, :k]
        V_k = Vt[:k, :].T
        s_k = s[:k]

        if self.scale_by_corr:
            # Incorporate sqrt of canonical correlations into projections so that
            # a plain dot product in latent space emphasises strongly correlated
            # components.
            s_sqrt = np.sqrt(np.maximum(s_k, 0.0))
            A = Wx @ (U_k * s_sqrt)
            B = Wy @ (V_k * s_sqrt)
        else:
            A = Wx @ U_k
            B = Wy @ V_k

        self.mean_x = mean_x.astype(np.float32)
        self.mean_y = mean_y.astype(np.float32)
        self.A = A.astype(np.float32)
        self.B = B.astype(np.float32)
        self.corrs = s_k.astype(np.float32)
        self.n_components = k
        return self

    def _transform(self, X: np.ndarray, mean: np.ndarray, P: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        Xc = X - mean
        Z = Xc @ P
        if self.l2_normalize:
            norms = np.linalg.norm(Z, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            Z = Z / norms
        return Z.astype(np.float32)

    def transform_x(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_x is not None and self.A is not None
        return self._transform(X, self.mean_x, self.A)

    def transform_y(self, Y: np.ndarray) -> np.ndarray:
        assert self.mean_y is not None and self.B is not None
        return self._transform(Y, self.mean_y, self.B)
