---
tags: [machine-learning, boosting, xgboost, gradient-boosting]
---

# Gradient Boosting vs XGBoost

## 1. Core Idea: Boosting

Both methods build an ensemble of weak learners (decision trees) **sequentially**.
Each new tree corrects the errors left by all previous trees combined.

Final prediction:

$$\Large \hat{y}_i = \sum_{k=1}^{K} f_k(x_i)$$

- $K$ = number of trees (rounds), not features
- Each $f_k$ is one full CART (Classification and Regression Tree)
- Trees are **added**, not averaged (unlike random forests / bagging)

A tree is formally split into two parts:

$$\Large f(x) = w_{q(x)}$$

- $q : \mathbb{R}^m \rightarrow \{1,...,T\}$ — the tree structure (splits) that route input $x$ to a leaf index
- $w \in \mathbb{R}^T$ — the vector of leaf weights (scores)

Only leaves carry values; internal nodes are pure routing logic.

## 2. AdaBoost vs Gradient Boosting — How They Differ

Both are **boosting** algorithms: build weak learners sequentially, each one focused on the previous ensemble's mistakes, then combine additively. They differ in *how* "focusing on mistakes" is defined.

| | AdaBoost | Gradient Boosting |
|---|---|---|
| How it targets errors | **Re-weights training examples** — misclassified examples get higher weight, correct ones get lower weight, next learner trains on this reweighted set | **Fits directly to the error itself** — computes the gradient (≈ residual) of the loss for every example, next tree is trained to predict that gradient |
| What changes each round | Example weights | The target values (gradients) each tree fits to |
| Final combination | Weighted vote/sum, where each learner gets an importance weight $\alpha$ based on its accuracy | Sum of raw tree outputs, each usually scaled by a fixed learning rate $\eta$ |
| Loss function | Tied to exponential loss (classically) | Works with **any differentiable loss function** — squared error, log loss, custom losses |
| Typical base learner | Very simple — often decision stumps (one split) | Usually deeper trees |
| One-line intuition | "You got these examples wrong — pay more attention to them next time." | "Here's exactly how wrong you are on every example — go build something that predicts that error." |

**Historical connection:** Friedman showed that AdaBoost can be reinterpreted as a special case of *forward stagewise additive modeling* using exponential loss — meaning gradient boosting generalizes the same underlying idea AdaBoost already used, extending it to arbitrary loss functions via gradients.

## 3. How XGBoost Differs From "Vanilla" Gradient Boosting

| Aspect | Gradient Boosting (classic) | XGBoost |
|---|---|---|
| Info used per step | First-order gradient only (≈ residual) | First-order gradient **and** second-order Hessian |
| Regularization | Indirect (learning rate, tree depth, subsampling) | Explicit term in the objective |
| Leaf values | Fit iteratively / heuristically | Closed-form optimal value per leaf |
| Split evaluation | Variance reduction / heuristic | Closed-form **Gain** formula derived from the objective |
| Missing values | Needs imputation | Native handling (learns default split direction) |
| Scalability | Single-machine, in-memory | Column block structure, cache-aware access, out-of-core computation, distributed/approximate split-finding |
| Split-finding on big data | N/A | Approximate algorithm using weighted quantile sketch (percentile-based candidate splits) |

## 4. The Math, in Order

**Objective (regularized):**

$$\Large \mathcal{L}(\phi) = \sum_i l(\hat{y}_i, y_i) + \sum_k \Omega(f_k)$$

$$\Large \Omega(f) = \gamma T + \frac{1}{2}\lambda \|w\|^2$$

- $l$ = training loss (fit to data)
- $\Omega$ = penalty on tree complexity (number of leaves $T$, size of leaf weights $w$)
- $\gamma, \lambda$ = regularization hyperparameters

**Additive training at round $t$:**

$$\Large \hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + f_t(x_i)$$

Only $f_t$ is being solved for; everything from previous rounds is already fixed.

**Second-order Taylor approximation of the loss:**

$$\Large g_i = \partial_{\hat{y}^{(t-1)}} \, l(y_i, \hat{y}^{(t-1)}), \qquad h_i = \partial^2_{\hat{y}^{(t-1)}} \, l(y_i, \hat{y}^{(t-1)})$$

$$\Large \tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{n} \Big[g_i f_t(x_i) + \frac{1}{2} h_i f_t(x_i)^2\Big] + \Omega(f_t)$$

(Constant terms not involving $f_t$ are dropped — they don't affect what minimizes the expression.)

**Grouping by leaf** ($I_j$ = examples that land in leaf $j$):

$$\Large \tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^{T} \Big[\big(\sum_{i\in I_j} g_i\big)w_j + \frac{1}{2}\big(\sum_{i\in I_j} h_i + \lambda\big)w_j^2\Big] + \gamma T$$

**Optimal leaf weight** (closed form, set derivative = 0):

$$\Large w_j^{*} = -\frac{\sum_{i\in I_j} g_i}{\sum_{i\in I_j} h_i + \lambda}$$

**Resulting best-possible score for a fixed tree structure $q$:**

$$\Large \tilde{\mathcal{L}}^{(t)}(q) = -\frac{1}{2}\sum_{j=1}^{T} \frac{\big(\sum_{i\in I_j} g_i\big)^2}{\sum_{i\in I_j} h_i + \lambda} + \gamma T$$

**Split gain** — decide if a split is worth it:

$$\Large \mathcal{L}_{split} = \frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{G^2}{H+\lambda}\right] - \gamma$$

- $G_L, H_L$ — sum of $g_i, h_i$ for left child; $G_R, H_R$ — for right child; $G, H$ — for the parent (undivided) node
- If $\mathcal{L}_{split} > 0$ → split; else → stop (built-in pruning rule, not a separate heuristic)

## 5. Splitting of Nodes

Growing a tree is a **recursive, greedy** process — you never look ahead or try to plan the whole tree at once. At each node:

1. **Start from a single leaf** (the root, containing all training examples currently routed to this node).
2. **Try every feature.** For each feature, sort the examples in this node by that feature's value.
3. **Try every possible threshold** along the sorted values (a candidate split is "feature < threshold"). For each candidate:
   - Compute $G_L, H_L$ (sums of $g_i, h_i$ for examples that would go left) and $G_R, H_R$ (for examples going right), using a running/accumulating sum as the threshold slides — no need to recompute from scratch each time.
   - Plug into the **Gain formula** above.
4. **Pick the single (feature, threshold) pair with the highest gain**, across all features checked.
5. **Decide whether to actually split:**
   - If the best gain found is $> 0$ (or above a minimum threshold, e.g. `min_split_loss`/`gamma`): make the split, creating two new child nodes.
   - If not: stop here, this node becomes a **leaf**, and its final value is computed with $w_j^{*}$.
6. **Recurse** — repeat steps 1–5 independently on the new left and right child nodes, until a stopping condition is hit (max depth reached, minimum examples per node, or no split improves the gain enough).

This is the **Exact Greedy Algorithm**: check literally every possible threshold for every feature. It's precise but expensive — it needs every feature sorted, and the data resident in memory.

For large or distributed datasets, XGBoost uses the **Approximate Algorithm** instead:
- Rather than testing every possible threshold, it proposes a small set of **candidate split points** based on percentiles of the feature's distribution (a *weighted quantile sketch*, where the weighting comes from each example's $h_i$, since $h_i$ reflects how much that example matters to the loss).
- Only those candidate thresholds are scored with the Gain formula.
- **Global variant**: candidates proposed once, before the tree is built, reused at every node.
- **Local variant**: candidates re-proposed after every split, tailored to each node's own subset of examples (more accurate, more compute).

Either way, the underlying decision rule at every node is identical — same Gain formula, same $g_i/h_i$ statistics — only *how many and which* candidate thresholds get evaluated changes.

## 6. Where a Prediction Comes From Before Round 1

$g_i$ and $h_i$ require a current prediction $\hat{y}^{(t-1)}$, so before any splits can be searched:
- **Round 1**: $\hat{y}^{(0)}$ is a fixed constant starting guess (e.g. mean of $y$ for regression; log-odds of base rate for classification) — XGBoost's `base_score` parameter.
- **Round $t>1$**: $\hat{y}^{(t-1)}$ is the cached running sum of all previous trees' (learning-rate-scaled) outputs.

Order per round: compute $g_i, h_i$ for every example → use them to search for splits → tree structure is now fixed → compute optimal $w_j^{*}$ per leaf → update $\hat{y}$.

## 7. Python Implementation

```bash
pip install xgboost scikit-learn pandas
```

```python
import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. Load data
data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Define the model
model = xgb.XGBClassifier(
    n_estimators=100,       # K: number of boosting rounds/trees
    max_depth=3,            # max tree depth
    learning_rate=0.1,      # shrinkage (eta) applied to each tree's output
    reg_lambda=1.0,         # L2 regularization on leaf weights (lambda)
    gamma=0.0,               # min gain required to make a split (gamma)
    eval_metric="logloss",
    random_state=42
)

# 3. Train
model.fit(X_train, y_train)

# 4. Predict and evaluate
preds = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, preds))

# 5. Feature importance
xgb.plot_importance(model, max_num_features=10)
```

### Using the native `xgb.train` API (closer to the paper's formulation)

```python
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

params = {
    "objective": "binary:logistic",
    "max_depth": 3,
    "eta": 0.1,       # learning rate
    "lambda": 1.0,    # L2 reg on leaf weights
    "gamma": 0.0,     # min split gain
    "eval_metric": "logloss"
}

booster = xgb.train(params, dtrain, num_boost_round=100)
preds = booster.predict(dtest)
```

## 8. Comparing to Plain Gradient Boosting in scikit-learn

```python
from sklearn.ensemble import GradientBoostingClassifier

gb_model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42
)
gb_model.fit(X_train, y_train)
print("GB Accuracy:", accuracy_score(y_test, gb_model.predict(X_test)))
```

Same overall loop (sequential trees, fit to residual/gradient), but no explicit $\lambda$/$\gamma$ regularization term, no Hessian-based leaf optimization, and no approximate/sparsity-aware split-finding for scale.

## 9. References

- Chen, T. & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD '16. https://arxiv.org/abs/1603.02754
- Friedman, J. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*. Annals of Statistics.
