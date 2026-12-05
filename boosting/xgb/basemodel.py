from sklearn.base import BaseEstimator, ClassifierMixin
from abc import ABC, abstractmethod
from tree import Tree
from typing import List


class XGB(BaseEstimator, ABC):
    def __init__(
        self, n_estimators=100, max_depth=6, learning_rate=0.3, reg_lambda=1, gamma=0
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.gamma = gamma

    def fit(self, X, y):
        self.base_prediction = self.get_base_predicitons(y)
        self.estimators: List[Tree] = []

        for i in range(self.n_estimators):
            out = self.get_output_values(X)
            grad = self.calc_gradients(X)
            hessian = self.calc_hessian(X)

            tree = Tree()
            self.estimators[i] = tree.build(
                X, 0, self.max_depth, grad, hessian, self.reg_lambda, self.gamma
            )

        return self

    def get_output_values():

    @abstractmethod
    def get_base_predicitons(self, y):
        pass

    @abstractmethod
    def calc_gradients(self, X):
        pass

    @abstractmethod
    def calc_hessian(self, X):
        pass

    @abstractmethod
    def predict(self, X):
        pass
