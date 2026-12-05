import numpy as np
from basemodel import XGB


class XGBClassifier(XGB):

    def __init__(
        self, n_estimators=100, max_depth=6, learning_rate=0.3, reg_lambda=1, gamma=0
    ):
        super().__init__(
            n_estimators,
            max_depth,
            learning_rate,
            reg_lambda,
            gamma,
        )

    def get_base_predicitons(self, y):
        true_count = np.sum((y == 1))
        return np.log(true_count / (len(y) - true_count))

    def calc_gradients(self, X):


