from sklearn.base import BaseEstimator 
from abc import ABC, abstractmethod
from tree import Tree
from typing import List
import numpy as np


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
        self.base_prediction = self.get_base_predictions(y)
        self.estimators: List[Tree] = []

        for i in range(self.n_estimators):
            out = self.get_output_values(X)
            grad = self.calc_gradients(y, out)
            hessian = self.calc_hessians(y, out)

            tree = Tree()
            tree.build(
                X, 0, self.max_depth, grad, hessian, self.reg_lambda, self.gamma
            ) 
            self.estimators.append(tree)
        return self

    def get_output_values(self, X):
        output = np.full(X.shape[0], self.base_prediction,dtype=float)
        for i in range(len(X)):
            output[i] += self.learning_rate * sum(
                estimator.predict(X[i]) for estimator in self.estimators
            )
        return output

    @abstractmethod
    def get_base_predictions(self, y):
        pass

    @abstractmethod
    def calc_gradients(self, y,out):
        pass

    @abstractmethod
    def calc_hessians(self, y,out):
        pass

    @abstractmethod
    def predict(self, X):
        pass
