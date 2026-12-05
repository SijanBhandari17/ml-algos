from __future__ import annotations
import numpy as np


class Node:
    def __init__(self):
        self.is_leaf: bool = False
        self.left: Node | None = None
        self.right: Node | None = None

    def build_tree(self, X, curr_depth, max_depth, grad, hessian, reg_lambda, gamma):

        # max_height reached
        # one sample at node

        if curr_depth >= max_depth or len(X) == 1:
            self.is_leaf = True
            self.weight = self.calc_weight(grad, hessian, reg_lambda)

        best_gain, best_split = self.find_best_split(X, grad, hessian, reg_lambda)

        # no gain in splitting
        if best_gain < gamma:
            self.is_leaf = True
            self.weight = self.calc_weight(
                grad,
                hessian,
                reg_lambda,
            )

        else:
            feature_idx, threshold, left_idx, right_idx = best_split

            self.feature_idx = feature_idx
            self.threshold = threshold

            self.left_child = Node()
            self.left_child = self.build_tree(
                X[left_idx],
                curr_depth + 1,
                max_depth,
                grad[left_idx],
                hessian[left_idx],
                reg_lambda,
                gamma,
            )

            self.right_child = Node()
            self.right_child = self.build_tree(
                X[right_idx],
                curr_depth + 1,
                max_depth,
                grad[right_idx],
                hessian[right_idx],
                reg_lambda,
                gamma,
            )

    def calc_weight(self, grad, hessian, reg_lambda):
        return -np.sum(grad) / (np.sum(hessian) + reg_lambda)

    def find_best_split(self, X, grad, hessian, reg_lambda):
        best_gain = 0
        best_split = None

        for j in range(X.shape[1]):
            Gleft, Hleft = 0, 0
            sorted_idx = np.argsort(X[:, j])

            G = np.sum(grad)
            H = np.sum(hessian)
            for i in range(X.shape[0] - 1):

                gi = grad[sorted_idx[i]]
                hi = hessian[sorted_idx[i]]

                Gleft += gi
                Hleft += hi
                Gright = G - Gleft
                Hright = H - Hleft
                split_gain = self.calc_split_gain(
                    Gleft, Gright, Hleft, Hright, G, H, reg_lambda
                )
                if split_gain > best_gain:
                    best_gain = split_gain
                    feature_idx = j
                    threshold = X[sorted_idx[i]][j]
                    left_idx = sorted_idx[: i + 1]
                    right_idx = sorted_idx[i + 1 :]
                    best_split = (feature_idx, threshold, left_idx, right_idx)

        return best_gain, best_split

    def calc_split_gain(self, Gleft, Gright, Hleft, Hright, G, H, reg_lambda):
        lterm = Gleft**2 / (Hleft + reg_lambda)
        rterm = Gright**2 / (Hright + reg_lambda)
        term = G**2 / (H + reg_lambda)
        return lterm + rterm - term

    def predict(self, x):
        if self.is_leaf:
            return self.weight
        else:
            if x[self.split_feature_idx] <= self.split_threshold:
                return self.left_child.predict(x)
            else:
                return self.right_child.predict(x)
        return 0
