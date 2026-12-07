# Cheatsheet

One-page lookup of the core formulas. Click the section link for the full explanation.

Notation: $x_1,\dots,x_n$ observations, $P_t$ price at time $t$, $N$ periods per year (252 for daily equities).

---

## Statistics ([details](01-statistics/descriptive-statistics.md))

| Name | Formula | In one line |
|---|---|---|
| Mean | $\bar{x} = \frac{1}{n}\sum_i x_i$ | the average |
| Sample variance | $s^2 = \frac{1}{n-1}\sum_i (x_i-\bar{x})^2$ | average squared distance from the mean ($n-1$ removes bias) |
| Std. deviation | $s = \sqrt{s^2}$ | typical distance from the mean, in original units |
| Covariance | $\frac{1}{n-1}\sum_i (x_i-\bar{x})(y_i-\bar{y})$ | do $X$ and $Y$ move together? |
| Correlation | $\rho = \frac{\text{Cov}(X,Y)}{\sigma_X\sigma_Y}$ | covariance scaled to $[-1,1]$ |
| Skewness | $\frac{1}{n}\sum_i\left(\frac{x_i-\bar{x}}{s}\right)^3$ | asymmetry; negative means long left tail |
| Excess kurtosis | $\frac{1}{n}\sum_i\left(\frac{x_i-\bar{x}}{s}\right)^4-3$ | tail heaviness; $>0$ means fat tails |

## Distributions and inference ([details](01-statistics/distributions.md))

| Name | Formula | In one line |
|---|---|---|
| Z-score | $z = \frac{x-\mu}{\sigma}$ | distance from the mean in std. deviations |
| Standard error | $\text{SE} = s/\sqrt{n}$ | uncertainty of the sample mean |
| t-statistic | $t = \frac{\bar{x}-\mu_0}{s/\sqrt{n}}$ | mean's distance from $\mu_0$ in standard errors |
| CLT | $\bar{X}_n \approx \mathcal{N}(\mu,\sigma^2/n)$ | averages look normal for large $n$ |

## Regression ([details](01-statistics/regression.md))

| Name | Formula | In one line |
|---|---|---|
| Linear model | $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w} + b$ | weighted sum of features plus a constant |
| MSE / RMSE | $\frac{1}{n}\sum_i (y_i-\hat{y}_i)^2$, $\sqrt{\text{MSE}}$ | average squared miss; RMSE is in the units of $y$ |
| OLS (normal equations) | $\hat{\boldsymbol{\beta}} = (\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}})^{-1}\tilde{\mathbf{X}}^\top\mathbf{y}$ | exact least-squares fit ($\tilde{\mathbf{X}}$ has a ones column) |
| Simple slope | $\hat{w} = \text{Cov}(x,y)/\text{Var}(x)$ | one-feature OLS |
| MSE gradient | $-\frac{2}{n}\mathbf{X}^\top(\mathbf{y}-\hat{\mathbf{y}})$ | direction gradient descent / Adam steps against |
| Standardization | $z = (x-\mu_{\text{train}})/\sigma_{\text{train}}$ | scale features using train statistics only |
| $R^2$ | $1-\frac{\sum(y-\hat{y})^2}{\sum(y-\bar{y})^2}$ | skill versus predicting the mean |
| Out-of-sample $R^2$ | $1-\frac{\sum_{\text{test}}(y-\hat{y})^2}{\sum_{\text{test}}(y-\bar{y}_{\text{train}})^2}$ | can be negative; the honest score |
| Beta | $\beta = \text{Cov}(r_i,r_m)/\text{Var}(r_m)$ | sensitivity of an asset to the market |

## Returns ([details](02-markets/returns.md))

| Name | Formula | In one line |
|---|---|---|
| Simple return | $R_t = \frac{P_t}{P_{t-1}}-1$ | percentage price change |
| Log return | $r_t = \ln\frac{P_t}{P_{t-1}}$ | additive across time |
| Conversion | $r = \ln(1+R)$, $R = e^{r}-1$ | switch between the two |
| Multi-period | $\sum_j r_{t+j} = \ln\frac{P_{t+k}}{P_t}$ | log returns add, simple returns multiply |
| Wealth curve | $\prod_t(1+R_t) = e^{\sum_t r_t}$ | growth of 1 invested |
| Volatility drag | $\bar{R}_{\text{geo}} \approx \bar{R}-\sigma^2/2$ | volatility reduces compound growth |
| Annualized mean | $\mu_{\text{ann}} = N\mu$ | scales linearly |
| Annualized vol | $\sigma_{\text{ann}} = \sqrt{N}\sigma$ | scales with the square root of time |
| Excess return | $R - R_f$ | return above the risk-free rate |

## Evaluation ([details](04-evaluation/risk-adjusted-metrics.md))

| Name | Formula | In one line |
|---|---|---|
| Sharpe | $\frac{\bar{R}-R_f}{\sigma}$, annualized $\times\sqrt{N}$ | excess return per unit of total risk |
| Sortino | $\frac{\bar{R}-R_f}{\sigma_{\text{down}}}$ | excess return per unit of downside risk |
| Drawdown | $\text{DD}_t = \frac{W_t}{\max_{s\le t}W_s}-1$ | distance below the previous peak |
| Max drawdown | $\min_t \text{DD}_t$ | worst peak-to-trough loss |
| Calmar | $\frac{\text{ann. return}}{\lvert\text{MaxDD}\rvert}$ | return per unit of worst loss |
| Recovery gain | $\frac{1}{1-L}-1$ | gain needed to recover a loss of $L$ |

---

## Python snippets

```python
import numpy as np

r_simple = prices.pct_change()
r_log = np.log(prices).diff()

vol_ann = r_log.std(ddof=1) * np.sqrt(252)
sharpe = np.sqrt(252) * (r_simple - rf_daily).mean() / (r_simple - rf_daily).std(ddof=1)

equity = (1 + r_simple).cumprod()
max_dd = (equity / equity.cummax() - 1).min()
```

## Common pitfalls
- `np.var` / `np.std` default to `ddof=0`; use `ddof=1` for samples.
- Do not average simple returns across time; use the geometric mean or log returns.
- The $\sqrt{N}$ annualization assumes uncorrelated returns.
- A great backtest Sharpe from many tried strategies is often just luck (data snooping).
- Split time series chronologically (never shuffle) and fit scalers on the training slice only.
- In-sample $R^2$ always rewards extra features; judge models by out-of-sample $R^2$ against a naive baseline.
- Keep `y` and predictions both shaped `(n,)` in PyTorch, or `MSELoss` silently broadcasts to `(n, n)`.
