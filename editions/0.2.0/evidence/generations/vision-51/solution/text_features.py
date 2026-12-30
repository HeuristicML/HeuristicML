from typing import List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


class TextVectorizerLSA:
    """TF–IDF + truncated SVD (a.k.a. LSA) text representation.

    This is entirely linear-algebra based (no neural nets, no gradient descent).
    """

    def __init__(
        self,
        max_features: int = 20000,
        n_components: int = 1024,
        random_state: int = 0,
    ) -> None:
        self.max_features = max_features
        self.n_components = n_components
        self.random_state = random_state

        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        # Randomized SVD – based on linear algebra, not gradient descent
        self.svd = TruncatedSVD(
            n_components=n_components,
            n_iter=7,
            random_state=random_state,
        )
        self._fitted = False

    def fit(self, corpus: List[str]) -> "TextVectorizerLSA":
        tfidf = self.vectorizer.fit_transform(corpus)
        self.svd.fit(tfidf)
        self._fitted = True
        return self

    def transform(self, corpus: List[str]) -> np.ndarray:
        assert self._fitted, "TextVectorizerLSA must be fitted before calling transform()."
        tfidf = self.vectorizer.transform(corpus)
        emb = self.svd.transform(tfidf)
        return emb.astype(np.float32)

    def fit_transform(self, corpus: List[str]) -> np.ndarray:
        tfidf = self.vectorizer.fit_transform(corpus)
        emb = self.svd.fit_transform(tfidf)
        self._fitted = True
        return emb.astype(np.float32)
