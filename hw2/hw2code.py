from math import ceil
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def _split_scores(feature_vector, positive):
    order = np.argsort(feature_vector)
    values = np.asarray(feature_vector[order], dtype=float)
    boundaries = np.flatnonzero(values[1:] != values[:-1])
    if not boundaries.size:
        empty = np.array([], dtype=float)
        return empty, empty.copy(), boundaries

    lower, upper = values[boundaries], values[boundaries + 1]
    thresholds = lower / 2 + upper / 2
    thresholds = np.where(thresholds > lower, thresholds, upper)

    left_size = boundaries + 1
    right_size = len(values) - left_size
    cumulative = np.cumsum(positive[order], dtype=np.int64)
    left_positive = cumulative[boundaries]
    right_positive = cumulative[-1] - left_positive
    left_impurity = left_positive * (left_size - left_positive) / left_size
    right_impurity = right_positive * (right_size - right_positive) / right_size
    ginis = (-2 / len(values)) * (left_impurity + right_impurity)
    return thresholds, ginis, left_size


def _best_index(ginis):
    return np.flatnonzero(np.isclose(ginis, ginis.max(), rtol=0, atol=1e-15))[0]


def find_best_split(feature_vector, target_vector):
    feature_vector = np.asarray(feature_vector, dtype=float)
    target_vector = np.asarray(target_vector)
    positive = target_vector == target_vector[0] if target_vector.size else target_vector
    thresholds, ginis, _ = _split_scores(feature_vector, positive)
    if not thresholds.size:
        return thresholds, ginis, None, None

    best = _best_index(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if any(feature_type not in ("real", "categorical") for feature_type in feature_types):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def _sample_limit(value, minimum, size):
        if value is None:
            return minimum
        if isinstance(value, Integral) and value >= minimum:
            return value
        if isinstance(value, Real) and not isinstance(value, Integral) and 0 < value <= 1:
            return max(minimum, ceil(value * size))
        raise ValueError("Sample limits must be valid counts or fractions")

    def _fit_node(self, sub_X, sub_y, node, depth):
        self.depth_ = max(self.depth_, depth)
        n_samples = len(sub_y)
        n_positive = np.count_nonzero(sub_y)
        majority = self.classes_[int(2 * n_positive > n_samples)]
        if (
            n_positive in (0, n_samples)
            or (self.max_depth is not None and depth >= self.max_depth)
            or n_samples < self._split_limit
            or n_samples < 2 * self._leaf_limit
        ):
            node["type"] = "terminal"
            node["class"] = majority
            return

        best_gini = -np.inf
        for feature, feature_type in enumerate(self.feature_types):
            column = sub_X[:, feature]
            if feature_type == "real":
                values = np.asarray(column, dtype=float)
            else:
                categories, codes, counts = np.unique(column, return_inverse=True, return_counts=True)
                rates = np.bincount(codes, weights=sub_y, minlength=len(categories)) / counts
                order = np.argsort(rates, kind="stable")
                ranks = np.empty_like(order)
                ranks[order] = np.arange(len(order))
                values = ranks[codes]

            thresholds, ginis, left_sizes = _split_scores(values, sub_y)
            valid = (left_sizes >= self._leaf_limit) & (n_samples - left_sizes >= self._leaf_limit)
            if not np.any(valid):
                continue

            thresholds, ginis = thresholds[valid], ginis[valid]
            best = _best_index(ginis)
            if ginis[best] <= best_gini:
                continue

            best_gini = ginis[best]
            threshold = thresholds[best]
            split = values < threshold
            feature_best = feature
            if feature_type == "real":
                rule = {"threshold": threshold}
            else:
                rule = {"categories_split": set(categories[ranks < threshold])}

        if best_gini == -np.inf:
            node["type"] = "terminal"
            node["class"] = majority
            return

        node.update(type="nonterminal", feature_split=feature_best, **rule)
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self.feature_types[feature] == "real":
                go_left = float(x[feature]) < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y):
            raise ValueError("X and y must contain the same nonzero number of samples")
        if X.shape[1] != len(self.feature_types):
            raise ValueError("feature_types must match the number of columns in X")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, Integral) or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")

        classes, target = np.unique(y, return_inverse=True)
        if len(classes) > 2:
            raise ValueError("DecisionTree supports binary classification")
        self._split_limit = self._sample_limit(self.min_samples_split, 2, len(y))
        self._leaf_limit = self._sample_limit(self.min_samples_leaf, 1, len(y))
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self.depth_ = 0
        self._tree = {}
        self._fit_node(X, target, self._tree, 0)
        return self

    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("X must have the same number of columns as during fit")
        return np.array([self._predict_node(x, self._tree) for x in X], dtype=self.classes_.dtype)
