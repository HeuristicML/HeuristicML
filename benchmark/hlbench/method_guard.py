"""Mounted as sitecustomize only in participant containers. No host or judge hooks.

Intercept the implementation chosen by the pinned libraries, including defaults
and fallbacks. Imports and estimator construction are allowed. Notices help
cooperative authors. Reviewers still assess the actual computation.
"""
import os
import sys
from functools import reduce, wraps
from importlib.machinery import PathFinder, SourceFileLoader

# A bounded set of notices survives redirection, caught errors and child processes.
# Read only presence in the container's disposable tmpfs, never guest-provided text.
_HINTS = {
    "neural": "Rule 1 blocks neural networks. Try a statistical model on explicit features.",
    "lbfgs": "Rule 2 blocks L-BFGS. For logistic regression choose solver='newton-cg'.",
    "bfgs": "Rule 2 blocks BFGS. Try derivative-free search such as Powell.",
    "cg": "Rule 2 blocks nonlinear conjugate-gradient descent. A linear system solve is allowed.",
    "sgd": "Rule 2 blocks gradient updates. Try Ridge(solver='svd') on dense data.",
    "coordinate": "Rule 2 blocks coordinate-gradient fits. Try a joint solve or orthogonal matching pursuit.",
    "svm": "Rule 2 blocks SMO and coordinate updates. Try LinearSVC(dual=False) with L2 and squared hinge.",
    "boost": "Rule 2 blocks gradient boosting. Try impurity-based bagged trees.",
    "nmf": "Rule 2 blocks coordinate and multiplicative NMF updates. Try a direct decomposition.",
}
_PREFIX = "/tmp/.hl-method-"


def notices(root=""):
    return [message for key, message in _HINTS.items() if os.path.lexists(str(root) + _PREFIX + key)]


def _block(key):
    try:
        os.mkdir(_PREFIX + key, 0o700)
    except OSError:
        pass  # Even a full tmpfs must not permit the solver to start.
    raise RuntimeError("ML Classics stopped this call before execution. " + _HINTS[key])


def _guard(function, key):
    @wraps(function)
    def checked(*args, **kwargs):
        # scikit-learn resolves dual='auto' before train_wrap. These are the
        # joint primal L2 solvers for logistic, squared hinge and squared SVR.
        if key == "liblinear":
            solver = args[3] if len(args) > 3 else kwargs["solver_type"]
            if solver in (0, 2, 11):
                return function(*args, **kwargs)
            return _block("svm")
        return _block(key)

    return checked


# Patch at module load, before callers take aliases. Keep the startup cost of
# unrelated commands independent of the scientific stack.
_TARGETS = {
    "scipy.optimize._lbfgsb_py": {"_minimize_lbfgsb": "lbfgs"},
    "scipy.optimize._optimize": {"_minimize_bfgs": "bfgs", "_minimize_cg": "cg"},
    "cv2": {
        "ml.ANN_MLP.train": "neural",
        "ml.ANN_MLP.predict": "neural",
        "dnn.Net.forward": "neural",
        "dnn.Net.forwardAsync": "neural",
        "dnn.Net.forwardAndRetrieve": "neural",
        "ml.SVM.train": "svm",
        "ml.SVM.trainAuto": "svm",
        "ml.SVMSGD.train": "sgd",
        "ml.LogisticRegression.train": "sgd",
    },
    "sklearn.linear_model._sag": {"sag_solver": "sgd"},
    "sklearn.linear_model._coordinate_descent": {
        "cd_fast.enet_coordinate_descent": "coordinate",
        "cd_fast.sparse_enet_coordinate_descent": "coordinate",
        "cd_fast.enet_coordinate_descent_gram": "coordinate",
        "cd_fast.enet_coordinate_descent_multi_task": "coordinate",
    },
    "sklearn.linear_model._stochastic_gradient": {"_plain_sgd32": "sgd", "_plain_sgd64": "sgd"},
    "sklearn.svm._base": {"BaseLibSVM.fit": "svm", "liblinear.train_wrap": "liblinear"},
    "sklearn.ensemble._gb": {"BaseGradientBoosting.fit": "boost"},
    "sklearn.ensemble._hist_gradient_boosting.gradient_boosting": {"BaseHistGradientBoosting.fit": "boost"},
    "sklearn.decomposition._nmf": {
        "_update_coordinate_descent": "nmf",
        "_multiplicative_update_w": "nmf",
        "_multiplicative_update_h": "nmf",
    },
    "sklearn.neural_network._multilayer_perceptron": {
        "BaseMultilayerPerceptron._fit": "neural",
        "BaseMultilayerPerceptron._forward_pass": "neural",
        "BaseMultilayerPerceptron._forward_pass_fast": "neural",
    },
    "sklearn.neural_network._rbm": {
        "BernoulliRBM._fit": "neural",
        "BernoulliRBM._mean_hiddens": "neural",
        "BernoulliRBM._sample_visibles": "neural",
        "BernoulliRBM._free_energy": "neural",
    },
}


class _Guard:
    @staticmethod
    def find_spec(fullname, path, target=None):
        if fullname not in _TARGETS:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        # OpenCV also imports its native extension as "cv2" during bootstrap.
        if spec is None or not isinstance(spec.loader, SourceFileLoader):
            return None
        load = spec.loader.exec_module

        def install(module):
            load(module)
            for name, key in _TARGETS[fullname].items():
                *owner, attr = name.split(".")
                obj = reduce(getattr, owner, module)
                setattr(obj, attr, _guard(getattr(obj, attr), key))

        spec.loader.exec_module = install
        return spec


if __name__ == "sitecustomize":
    sys.meta_path.insert(0, _Guard)
