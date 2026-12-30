import numpy as np
from sklearn.mixture import GaussianMixture


class PCAWhitener:
    """Exact PCA via eigendecomposition of covariance (zero gradient descent)."""
    def __init__(self, n_components: int, whiten: bool = False):
        self.n_components = n_components
        self.whiten = whiten
        self.mean_ = None
        self.proj_ = None

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0, keepdims=True)
        Xc = X - self.mean_
        cov = (Xc.T @ Xc) / max(len(X) - 1, 1)
        evals, evecs = np.linalg.eigh(cov)
        idx = np.argsort(evals)[::-1][: self.n_components]
        ev = np.maximum(evals[idx], 1e-8)
        V = evecs[:, idx]
        if self.whiten:
            self.proj_ = (V / np.sqrt(ev)).astype(np.float32)
        else:
            self.proj_ = V.astype(np.float32)
        self.mean_ = self.mean_.astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) @ self.proj_).astype(np.float32)


class DiagGMMFisher:
    """Exact Diagonal-Covariance GMM (closed-form EM) Fisher Vector encoder.

    Computes GMM posterior-weighted first- and second-order standardized moments
    with signed square-root power normalization and component-wise intra-normalization.
    """
    def __init__(self, n_components: int = 128, max_iter: int = 60, seed: int = 42, reg_covar: float = 1e-4):
        self.n_components = n_components
        self.max_iter = max_iter
        self.seed = seed
        self.reg_covar = reg_covar
        self.weights_ = None
        self.means_ = None
        self.vars_ = None
        self.inv_std_ = None
        self.inv_var_ = None
        self.const_ = None
        self.sqrt_w_ = None
        self.sqrt_2w_ = None

    def fit(self, X: np.ndarray):
        gmm = GaussianMixture(
            n_components=self.n_components,
            covariance_type="diag",
            reg_covar=self.reg_covar,
            max_iter=self.max_iter,
            n_init=1,
            init_params="kmeans",
            random_state=self.seed,
            tol=1e-3,
        )
        gmm.fit(np.asarray(X, dtype=np.float32))
        self.weights_ = np.maximum(gmm.weights_.astype(np.float32), 1e-6)
        self.weights_ /= self.weights_.sum()
        self.means_ = gmm.means_.astype(np.float32)
        self.vars_ = np.maximum(gmm.covariances_.astype(np.float32), 1e-5)
        self._precompute()
        return self

    def _precompute(self):
        self.inv_std_ = (1.0 / np.sqrt(self.vars_)).astype(np.float32)
        self.inv_var_ = (1.0 / self.vars_).astype(np.float32)
        log_det = np.sum(np.log(self.vars_), axis=1)
        self.const_ = (np.log(self.weights_) - 0.5 * log_det).astype(np.float32)
        self.sqrt_w_ = np.sqrt(self.weights_).astype(np.float32)[:, None]
        self.sqrt_2w_ = np.sqrt(2.0 * self.weights_).astype(np.float32)[:, None]

    def posteriors(self, X: np.ndarray) -> np.ndarray:
        """Exact Gaussian log-posterior softmax for (n, d) descriptors -> (n, K)."""
        # log p(x|k) = -0.5 * sum((x - mu_k)^2 / var_k) + const_k
        # Expand: -0.5 * ( (x^2) @ (1/var)^T - 2 * x @ (mu/var)^T + sum(mu^2/var) ) + const
        mu_iv = self.means_ * self.inv_var_
        mu2_iv = np.sum(self.means_ * mu_iv, axis=1)
        lp = -0.5 * ((X * X) @ self.inv_var_.T - 2.0 * (X @ mu_iv.T) + mu2_iv) + self.const_
        lp -= lp.max(axis=1, keepdims=True)
        np.exp(lp, out=lp)
        lp /= (lp.sum(axis=1, keepdims=True) + 1e-12)
        return lp.astype(np.float32)

    @staticmethod
    def _normalize_fv(g1: np.ndarray, g2: np.ndarray, intra_norm: bool = True) -> np.ndarray:
        # g1, g2: (K, D)
        if intra_norm:
            # Per-Gaussian L2 intra-normalization reduces texture burstiness
            g1 = g1 / (np.linalg.norm(g1, axis=1, keepdims=True) + 1e-8)
            g2 = g2 / (np.linalg.norm(g2, axis=1, keepdims=True) + 1e-8)
        v = np.concatenate([g1.ravel(), g2.ravel()])
        # Signed square-root power normalization
        v = np.sign(v) * np.sqrt(np.abs(v) + 1e-12)
        v /= (np.linalg.norm(v) + 1e-8)
        return v.astype(np.float32)

    def encode_weighted_multi(self, X: np.ndarray, Q: np.ndarray, weight_list: list, intra_norm: bool = True):
        """Encode multiple spatial/saliency weight vectors in one pass.

        Returns list of normalized (2*K*D,) float32 Fisher vectors.
        """
        # Standardize once: Z = X * inv_std, note (x - mu)/sigma = Z - mu*inv_std
        # Q^T ((x - mu)/sigma) = (Q^T X) * inv_std - q_sum[:, None] * (mu * inv_std)
        # Q^T (((x - mu)/sigma)^2 - 1) = (Q^T X^2) * inv_var - 2*(Q^T X)*(mu*inv_var) + q_sum*(mu^2*inv_var - 1)
        mu_is = self.means_ * self.inv_std_
        mu_iv = self.means_ * self.inv_var_
        mu2_iv_m1 = (self.means_ * mu_iv) - 1.0
        X2 = X * X
        outs = []
        for w in weight_list:
            ws = float(w.sum())
            if ws < 1e-6:
                outs.append(np.zeros(2 * self.n_components * X.shape[1], dtype=np.float32))
                continue
            Qw = Q * (w[:, None] / ws)
            q_sum = Qw.sum(axis=0)[:, None]
            qx = Qw.T @ X
            qx2 = Qw.T @ X2
            g1 = (qx * self.inv_std_ - q_sum * mu_is) / self.sqrt_w_
            g2 = (qx2 * self.inv_var_ - 2.0 * qx * mu_iv + q_sum * mu2_iv_m1) / self.sqrt_2w_
            outs.append(self._normalize_fv(g1, g2, intra_norm=intra_norm))
        return outs
