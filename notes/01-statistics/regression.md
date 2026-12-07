# Linear Regression

Linear regression fits a straight-line (hyperplane) relationship between features and a target. It is the simplest predictive model in quant finance and ML, and the baseline every deeper model (MLP, LSTM...) has to beat on the same data. This note is the theory behind [`src/models/linear.py`](../../src/models/linear.py).

*Educational material, not investment advice.*

---

## 1. The linear model

$$
\hat{y}_i = \mathbf{x}_i^\top \mathbf{w} + b = w_1 x_{i1} + w_2 x_{i2} + \dots + w_p x_{ip} + b
\qquad\Longleftrightarrow\qquad
\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b
$$

**In plain English:** the prediction is a weighted sum of the features plus a constant. Each weight says "how much does the prediction move when this feature goes up by one unit, holding the others fixed". The bias $b$ is the prediction when every feature is zero. "Linear" refers to the *parameters* $\mathbf{w}, b$, not to the features (you can feed in $x^2$ or $\ln x$ as features and it is still a linear model).

| Symbol | Meaning |
|---|---|
| $\mathbf{X}$ | feature matrix, shape $(n, p)$: $n$ rows (e.g. days), $p$ features |
| $\mathbf{x}_i$ | the $i$-th row of $\mathbf{X}$ (features of one day) |
| $\mathbf{w}$ | weights (coefficients), shape $(p,)$ |
| $b$ | bias (intercept), a single number |
| $\hat{y}_i$ | predicted target for row $i$ |

**Example:** with $\mathbf{w} = (0.5,\,-2)$, $b = 0.1$ and one row $\mathbf{x} = (2,\,0.3)$:
$\hat{y} = 0.5\cdot 2 + (-2)\cdot 0.3 + 0.1 = 1 - 0.6 + 0.1 = 0.5$.

```python
import numpy as np
import torch
from torch import nn

w, b = np.array([0.5, -2.0]), 0.1
x = np.array([2.0, 0.3])
y_hat = x @ w + b  # 0.5

# The same thing in PyTorch: nn.Linear holds w and b
layer = nn.Linear(in_features=2, out_features=1)
out = layer(torch.randn(10, 2))  # shape (10, 1)
out = out.squeeze(-1)  # shape (10,)  <- what BaseLinearModel.forward returns
```

**Finance use:** predicting next-day return from a few lagged features (momentum, volatility, volume), or explaining a stock's return with factor returns. Because it has so few parameters, it is the honest baseline: if an LSTM cannot beat it out of sample, the LSTM is not adding value.

> **Gotcha:** shapes. `nn.Linear(p, 1)` outputs `(n, 1)`. If `y` has shape `(n,)` and you forget `.squeeze(-1)`, `nn.MSELoss` broadcasts the two to `(n, n)` and silently computes the wrong loss (PyTorch only emits a warning). Keep both prediction and target as `(n,)`.

**Caveat:** a linear model can only capture linear signal. Financial relationships are often weak, noisy and regime-dependent, so the fitted weights are unstable from one sample to the next.

---

## 2. Residuals and mean squared error (MSE)

$$
e_i = y_i - \hat{y}_i, \qquad
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)^2, \qquad
\text{RMSE} = \sqrt{\text{MSE}}
$$

**In plain English:** a residual $e_i$ is the miss on one observation. We square the misses so that over- and under-predictions do not cancel, and so that one big miss hurts much more than several small ones. Averaging gives a loss that does not depend on how many rows there are. RMSE brings the number back to the units of $y$ (e.g. "typically off by 0.7%"). Minimizing MSE is also exactly maximum likelihood when the errors are Gaussian.

| Symbol | Meaning |
|---|---|
| $y_i$ | true target for row $i$ |
| $\hat{y}_i$ | model prediction for row $i$ |
| $e_i$ | residual (error) of row $i$ |
| $n$ | number of observations |

**Example:** $y = (1, 2, 3)$, $\hat{y} = (1.5, 1.5, 4)$. Residuals: $-0.5,\ 0.5,\ -1$. Squares: $0.25,\ 0.25,\ 1$. $\text{MSE} = 1.5/3 = 0.5$, $\text{RMSE} \approx 0.707$.

```python
import numpy as np

y = np.array([1.0, 2.0, 3.0])
y_hat = np.array([1.5, 1.5, 4.0])

mse = np.mean((y - y_hat) ** 2)  # 0.5
rmse = np.sqrt(mse)  # 0.7071
# PyTorch: nn.MSELoss() uses reduction="mean" by default, the same formula
```

**Finance use:** the standard training loss for return forecasting and for fitting factor models. Compare it to the MSE of a trivial forecast (predict the mean, or predict zero) to see whether the model has any skill at all (see section 6).

> **Gotcha:** MSE of daily returns is tiny (about $10^{-4}$) because returns are tiny. Do not judge a model by the raw number; judge it relative to a baseline.

**Caveat:** squaring makes MSE dominated by outliers. Returns have fat tails, so a few crash days can control the fit. Robust alternatives are MAE or Huber loss.

---

## 3. Ordinary least squares: the closed-form solution

$$
\hat{\boldsymbol{\beta}} = \left(\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}}\right)^{-1}\tilde{\mathbf{X}}^\top \mathbf{y}
\qquad\text{where } \tilde{\mathbf{X}} = [\,\mathbf{X}\ \ \mathbf{1}\,],\ \ \hat{\boldsymbol{\beta}} = (\hat{\mathbf{w}}, \hat{b})
$$

For a single feature this reduces to

$$
\hat{w} = \frac{\text{Cov}(x, y)}{\text{Var}(x)}, \qquad \hat{b} = \bar{y} - \hat{w}\,\bar{x}
$$

**In plain English:** setting the derivative of the MSE to zero gives the **normal equations** $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}\,\boldsymbol{\beta} = \tilde{\mathbf{X}}^\top\mathbf{y}$, which have an exact answer: no iterations needed. A column of ones is appended to $\mathbf{X}$ so the intercept is estimated together with the weights. In the one-feature case the slope is "how much $x$ and $y$ move together (covariance), relative to how much $x$ moves on its own (variance)". The line always passes through the point $(\bar{x}, \bar{y})$.

| Symbol | Meaning |
|---|---|
| $\tilde{\mathbf{X}}$ | $\mathbf{X}$ with an extra column of ones, shape $(n, p+1)$ |
| $\hat{\boldsymbol{\beta}}$ | stacked estimates $(\hat{w}_1,\dots,\hat{w}_p,\hat{b})$ |
| $\text{Cov}(x,y)$, $\text{Var}(x)$ | sample covariance and variance (see [descriptive statistics](descriptive-statistics.md)) |
| $\bar{x},\ \bar{y}$ | sample means |

**Example:** $x = (1,2,3,4)$, $y = (2,4,5,9)$. Means: $\bar{x} = 2.5$, $\bar{y} = 5$. $\sum(x-\bar{x})(y-\bar{y}) = 4.5 + 0.5 + 0 + 6 = 11$ and $\sum(x-\bar{x})^2 = 5$, so $\hat{w} = 11/5 = 2.2$ and $\hat{b} = 5 - 2.2\cdot 2.5 = -0.5$.

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([2.0, 4.0, 5.0, 9.0])

X = np.column_stack([x, np.ones_like(x)])  # append the intercept column
beta, *_ = np.linalg.lstsq(X, y, rcond=None)  # [ 2.2, -0.5 ]  (w, b)

# Same slope from covariance / variance. Use the same ddof in both (np.cov is ddof=1):
w = np.cov(x, y)[0, 1] / np.var(x, ddof=1)  # 2.2
```

**Finance use:** a fast, exact reference. Fit OLS on the training slice and check that your gradient-trained PyTorch model lands on (almost) the same $\hat{\mathbf{w}}, \hat{b}$. If it does not, the training loop has a bug. This is also the engine behind most factor and beta estimates (section 7).

> **Gotcha:** do not compute `np.linalg.inv(X.T @ X) @ X.T @ y` in real code. It is numerically fragile. Use `np.linalg.lstsq` (or `sklearn.linear_model.LinearRegression`). Also, `np.var` defaults to `ddof=0` while `np.cov` uses `ddof=1`; mixing them gives a slope that is off by a factor $n/(n-1)$.

**Caveat:** if features are highly correlated (multicollinearity, e.g. 5-day and 10-day momentum), $\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$ is nearly singular and the weights become huge, unstable and opposite-signed even though predictions look fine. Remedies: drop redundant features or add a penalty (ridge: $+\lambda\lVert\mathbf{w}\rVert^2$, lasso: $+\lambda\lVert\mathbf{w}\rVert_1$).

---

## 4. Gradient descent and Adam

$$
\nabla_{\mathbf{w}}\,\text{MSE} = -\frac{2}{n}\,\mathbf{X}^\top(\mathbf{y}-\hat{\mathbf{y}}), \qquad
\nabla_{b}\,\text{MSE} = -\frac{2}{n}\sum_i (y_i-\hat{y}_i)
$$

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\,\nabla_{\mathbf{w}}\,\text{MSE}, \qquad
b \leftarrow b - \eta\,\nabla_{b}\,\text{MSE}
$$

**In plain English:** instead of solving the equations exactly, start with any weights and repeatedly nudge them downhill on the loss surface. The gradient points in the direction where the loss increases fastest, so we step the opposite way, scaled by the learning rate $\eta$. **Adam** is a refined version: it keeps a running average of gradients (momentum) and a running average of squared gradients, and divides one by the other, so each parameter gets its own step size. Its very first step is roughly $\pm\eta$ per parameter, whatever the gradient's size.

The four lines of the loop in `train()` are exactly this algorithm:

| Code | What it does |
|---|---|
| `optimizer.zero_grad()` | clear the gradients left over from the previous step |
| `loss = loss_fn(model(X_t), y_t)` | forward pass: predictions, then MSE |
| `loss.backward()` | compute $\nabla_{\mathbf{w}}$ and $\nabla_b$ (autograd) |
| `optimizer.step()` | update $\mathbf{w}, b$ |

| Symbol | Meaning |
|---|---|
| $\eta$ | learning rate (`lr=0.05` in `train()`) |
| $\nabla_{\mathbf{w}}\,\text{MSE}$ | gradient of the loss with respect to the weights |
| epoch | one full pass over the training data (here the whole set is one batch) |

**Example:** one data point $x = 2$, $y = 5$, start at $w = 0$, $b = 0$ (so $\hat{y} = 0$) with $\eta = 0.01$. Gradients: $\nabla_w = -2\cdot 2\cdot 5 = -20$, $\nabla_b = -2\cdot 5 = -10$. Plain gradient descent gives $w = 0 + 0.01\cdot 20 = 0.2$, $b = 0.1$, and the new prediction $0.2\cdot 2 + 0.1 = 0.5$ is closer to $5$. (Adam would instead move each of $w$ and $b$ by about $\eta$ in the first step.)

```python
import numpy as np
import torch
from torch import nn

x = np.array([1.0, 2.0, 3.0, 4.0])
y = np.array([2.0, 4.0, 5.0, 9.0])
X_t = torch.tensor(x[:, None], dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.float32)

model = nn.Linear(1, 1)
opt = torch.optim.Adam(model.parameters(), lr=0.05)
for _ in range(3_000):
    opt.zero_grad()
    loss = nn.MSELoss()(model(X_t).squeeze(-1), y_t)
    loss.backward()
    opt.step()

print(model.weight.item(), model.bias.item())  # about 2.2, -0.5  = the OLS answer
```

**Finance use:** for linear regression this is overkill (OLS is exact), but the *same loop* trains every deeper model: swap `nn.Linear` for an MLP or LSTM and nothing else changes. Training the linear model this way first validates the whole pipeline (data, loop, loss) against a known answer.

> **Gotcha:** forgetting `optimizer.zero_grad()` makes PyTorch **accumulate** gradients across steps, so updates get larger and larger. A learning rate that is too high makes the loss oscillate or explode; too low makes training crawl. Always plot the returned loss curve.

**Caveat:** MSE for a linear model is convex (one global minimum), so gradient descent will find the OLS solution given enough epochs. That guarantee disappears for neural networks, where results depend on initialization and learning rate. A low *training* loss says nothing about future performance (see section 6).

---

## 5. Feature scaling (standardization)

$$
z_{ij} = \frac{x_{ij} - \mu_j^{\text{train}}}{\sigma_j^{\text{train}}}
$$

**In plain English:** put every feature on the same scale (mean 0, standard deviation 1) before training. This is the [z-score](distributions.md) applied column by column. If one feature is in dollars (around 100) and another is a return (around 0.01), the loss surface becomes a long narrow valley and gradient descent zigzags or needs a tiny learning rate. After scaling, one learning rate suits all features, and the fitted weights become comparable: a larger $|w_j|$ now means feature $j$ matters more per one standard deviation.

| Symbol | Meaning |
|---|---|
| $x_{ij}$ | raw value of feature $j$ on row $i$ |
| $\mu_j^{\text{train}}$ | mean of feature $j$ computed on the **training** rows only |
| $\sigma_j^{\text{train}}$ | standard deviation of feature $j$ on the **training** rows only |

**Example:** the training values of a feature are $(2,4,4,4,5,5,7,9)$: mean $5$, standard deviation $2$. A training value of $9$ becomes $z = (9-5)/2 = 2$, and a *new* test value of $11$ becomes $z = (11-5)/2 = 3$, using the training mean and std, not the test set's own.

```python
import numpy as np

X_train = np.array([2, 4, 4, 4, 5, 5, 7, 9.0])[:, None]
X_test = np.array([11.0])[:, None]

mu = X_train.mean(axis=0)  # 5.0
sigma = X_train.std(axis=0)  # 2.0   (ddof=0, same as sklearn's StandardScaler)

X_train_s = (X_train - mu) / sigma
X_test_s = (X_test - mu) / sigma  # 3.0  <- reuse train statistics
```

**Finance use:** essential when mixing features of different units (prices, volumes, returns, ratios). For time series, a common refinement is a rolling or expanding mean/std computed only from past data.

> **Gotcha:** fitting the scaler on the **whole** dataset (train + test) is data leakage: the test set's mean and variance leak into training. Compute $\mu,\sigma$ on the training slice, then apply them unchanged to validation and test data. Scaling does not change what OLS predicts, only how easily gradient descent finds it and how readable the weights are.

**Caveat:** the mean and variance of financial features drift over time (non-stationarity), so statistics from an old training window can be stale for new data. Prefer stationary inputs (returns rather than prices).

---

## 6. Out-of-sample evaluation and $R^2$

$$
R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2},
\qquad
R^2_{\text{OOS}} = 1 - \frac{\sum_{i\in\text{test}} (y_i - \hat{y}_i)^2}{\sum_{i\in\text{test}} (y_i - \bar{y}_{\text{train}})^2}
$$

**In plain English:** $R^2$ compares your model's squared error to that of the dumbest forecast, "always predict the average". $R^2 = 1$ is perfect, $0$ is no better than the average, and it can be **negative** when the model is worse than the average. The out-of-sample version evaluates on data the model never saw, against the mean known at training time. For this to be honest the split must be **chronological**: train on the past, test on the future, never shuffle (the docstring of `train()` says "split by date before calling this").

| Symbol | Meaning |
|---|---|
| $y_i,\ \hat{y}_i$ | true and predicted target |
| $\bar{y}$ | mean of $y$ over the sample used |
| $\bar{y}_{\text{train}}$ | mean of $y$ over the training slice (the naive forecast) |
| test | the later slice of the timeline held out from training |

**Example (in-sample):** $y = (1,2,3,4)$, $\hat{y} = (1.1,1.9,3.2,3.8)$. Squared errors sum to $0.01+0.01+0.04+0.04 = 0.10$; $\sum(y-\bar{y})^2 = 5$. So $R^2 = 1 - 0.10/5 = 0.98$.

**Example (out-of-sample):** test returns $y = (0.01,-0.02,0,0.03)$, predictions $\hat{y} = (0.02,0.01,-0.01,0)$, training mean $0.001$. Model error: $0.002$. Naive error: $0.001364$. $R^2_{\text{OOS}} = 1 - 0.002/0.001364 \approx -0.47$: worse than predicting the mean.

```python
import numpy as np


def r2_oos(y_test, y_pred, y_train_mean):
    sse = np.sum((y_test - y_pred) ** 2)
    sst = np.sum((y_test - y_train_mean) ** 2)
    return 1 - sse / sst


# Chronological split: first 80% of rows (by date) train, last 20% test
split = int(len(X) * 0.8)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
# ... scale with train stats, fit on train, predict on test, then:
# r2_oos(y_test, y_pred, y_train.mean())
```

**Finance use:** the decisive question for any return-predicting model: does it beat the naive forecast out of sample? On daily returns, an $R^2_{\text{OOS}}$ of even 0.5-1% is considered meaningful; values like 30% almost always signal a bug or leakage, not a discovery.

> **Gotcha:** in-sample $R^2$ can only go up when you add features, even useless ones, so it rewards overfitting. A shuffled train/test split (`train_test_split(shuffle=True)`, plain K-fold) on time series lets the model train on days *after* the days it is tested on, which gives optimistic and meaningless scores.

**Caveat:** a single test window is one sample of one market regime; a good $R^2_{\text{OOS}}$ may be luck. Evaluate on several walk-forward windows, and remember that trying many feature sets and keeping the best is data snooping (see [distributions](distributions.md), t-statistic).

---

## 7. Beta: regression in finance

$$
r_{i,t} - r_{f,t} = \alpha + \beta\,(r_{m,t} - r_{f,t}) + \varepsilon_t,
\qquad
\hat{\beta} = \frac{\text{Cov}(r_i, r_m)}{\text{Var}(r_m)}
$$

**In plain English:** regress an asset's excess returns on the market's excess returns. The slope $\beta$ measures how strongly the asset moves with the market ($\beta = 1.5$: when the market moves $1\%$, the asset tends to move $1.5\%$). The intercept $\alpha$ is the average return *not* explained by the market, and $\varepsilon_t$ is the asset-specific noise. It is the one-feature OLS of section 3 applied to returns (see [returns](../02-markets/returns.md)).

| Symbol | Meaning |
|---|---|
| $r_{i,t}$ | return of asset $i$ in period $t$ |
| $r_{m,t}$ | market return (e.g. an index) in period $t$ |
| $r_{f,t}$ | risk-free rate in period $t$ |
| $\alpha$ | intercept: average return unexplained by the market |
| $\beta$ | slope: sensitivity to the market |
| $\varepsilon_t$ | residual: asset-specific noise |

**Example:** market excess returns (%): $(1,-1,2,-2)$, asset excess returns (%): $(2,-1,3,-4)$. Both have mean $0$. $\sum m\,s = 2+1+6+8 = 17$ and $\sum m^2 = 10$, so $\hat{\beta} = 1.7$ and $\hat{\alpha} = 0$. The asset amplifies market moves by about 70%.

```python
import numpy as np

mkt = np.array([1.0, -1.0, 2.0, -2.0])  # market excess returns, %
asset = np.array([2.0, -1.0, 3.0, -4.0])  # asset excess returns, %

beta, alpha = np.polyfit(mkt, asset, deg=1)  # 1.7, ~0   (polyfit returns slope first)
# same as np.cov(mkt, asset)[0, 1] / np.var(mkt, ddof=1)
```

**Finance use:** measuring market exposure, hedging (short $\beta$ units of the index per unit of the asset), and separating "market" return from "skill" return ($\alpha$) in performance analysis. Multi-factor models just add more columns to $\mathbf{X}$.

> **Gotcha:** regress **returns** (ideally excess returns, i.e. minus the risk-free rate), never prices. Two trending price series give a high $R^2$ even when they are unrelated (spurious regression); returns are roughly stationary and avoid this (see [returns](../02-markets/returns.md)).

**Caveat:** $\beta$ and $\alpha$ are estimates with standard errors, and they change over time (calm vs crisis markets). Residuals in real data are often autocorrelated and have time-varying volatility (heteroskedasticity), so textbook standard errors are too optimistic; use robust (e.g. Newey-West) errors before trusting an $\alpha$.

---

Previous: [distributions](distributions.md) · Next: [returns](../02-markets/returns.md)
