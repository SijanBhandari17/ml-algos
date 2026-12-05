from node import Node


class Tree:

    def __init__(self):
        self.root: Node | None = None

    def build(self, X, curr_depth, max_depth, grad, hessian, reg_lambda, gamma):
        self.root = Node()
        self.root.build_tree(X, 0, max_depth, grad, hessian, reg_lambda, gamma)

    def predict(self, x):
        return self.root.predict(x)
