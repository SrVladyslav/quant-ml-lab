# Returns

Prices are not what we model; **returns** are. Prices trend and grow without bound (non-stationary), while returns are much closer to a stable, comparable quantity across assets and time.

Notation: $P_t$ is the price at time $t$ (adjusted for splits and dividends).

---

## 1. Simple (arithmetic) return

$$
R_t = \frac{P_t - P_{t-1}}{P_{t-1}} = \frac{P_t}{P_{t-1}} - 1
$$

**In plain English:** the percentage change in price over one period.

**Example:** price goes from $100$ to $102$, so $R = 102/100 - 1 = 2\%$.

**Good for:** combining assets in a portfolio. The return of a portfolio is the weighted sum of its assets' simple returns:

$$
R_{p,t} = \sum_i w_i R_{i,t}
$$

```python
r = prices.pct_change()
```

---

## 2. Log return (continuously compounded return)

$$
r_t = \ln\!\left(\frac{P_t}{P_{t-1}}\right) = \ln P_t - \ln P_{t-1}
$$

**In plain English:** the natural log of the price ratio. For small moves it is almost the same as the simple return, but it has nicer math.

**Relationship between the two:**

$$
r_t = \ln(1 + R_t) \qquad\Longleftrightarrow\qquad R_t = e^{r_t} - 1
$$

For small $R_t$, $\ln(1+R_t) \approx R_t - \tfrac{R_t^2}{2}$, so $r_t \approx R_t$. The approximation breaks down for big moves:

| Simple return $R$ | Log return $r = \ln(1+R)$ |
|---|---|
| $+1\%$ | $+0.995\%$ |
| $+10\%$ | $+9.53\%$ |
| $-10\%$ | $-10.54\%$ |
| $+100\%$ | $+69.3\%$ |
| $-50\%$ | $-69.3\%$ |

```python
import numpy as np
r = np.log(prices / prices.shift(1))     # or np.log(prices).diff()
```

---

## 3. Why log returns add up over time

Over $k$ periods, simple returns **compound (multiply)**:

$$
1 + R_{t\to t+k} = (1+R_{t+1})(1+R_{t+2})\cdots(1+R_{t+k})
$$

Log returns **add**:

$$
r_{t\to t+k} = \ln\frac{P_{t+k}}{P_t} = \sum_{j=1}^{k} r_{t+j}
$$

*Why:* the logarithm turns products into sums, $\ln(ab) = \ln a + \ln b$, so the intermediate prices cancel in a telescoping sum:

$$
\ln\frac{P_1}{P_0} + \ln\frac{P_2}{P_1} + \dots + \ln\frac{P_k}{P_{k-1}} = \ln\frac{P_k}{P_0}
$$

**Why that matters:**
- Statistical tools (mean, variance, the CLT) work with **sums**, so multi-period log returns are easy to model.
- Log returns are symmetric: $+x$ then $-x$ in log terms returns you to the start. In simple terms, $+10\%$ then $-10\%$ leaves you at $0.99$ of where you began.
- If prices cannot go below zero, log returns can range over $(-\infty, +\infty)$, which fits distributional assumptions better.

**Trade-off:** log returns do **not** aggregate across assets (the log of a weighted sum is not the weighted sum of logs). For a cross-section at a single point in time, use simple returns; for aggregation through time, use log returns.

---

## 4. Compounding and cumulative return

Growth of $1$ invested over $T$ periods:

$$
\text{Wealth}_T = \prod_{t=1}^{T}(1+R_t) = \exp\!\Big(\sum_{t=1}^{T} r_t\Big)
$$

```python
equity = (1 + r_simple).cumprod()
equity = np.exp(r_log.cumsum())
```

**Arithmetic vs. geometric mean.** The average simple return $\bar{R}$ overstates what you actually earned per period. The geometric (compound) average is:

$$
\bar{R}_{\text{geo}} = \left(\prod_{t=1}^{T}(1+R_t)\right)^{1/T} - 1 \;\approx\; \bar{R} - \frac{\sigma^2}{2}
$$

The gap, $\sigma^2/2$, is the **volatility drag**: the more volatile the path, the more it costs your compound growth. Example: $+50\%$ then $-50\%$ has an arithmetic mean of $0\%$, but leaves you with $1.5 \times 0.5 = 0.75$, a $25\%$ loss.

---

## 5. Annualization

Convention: **252** trading days per year (12 months, 52 weeks).

**Mean return** scales linearly with time (for log returns, exactly):

$$
\mu_{\text{annual}} = 252\,\mu_{\text{daily}}
$$

**Volatility** scales with the **square root** of time:

$$
\sigma_{\text{annual}} = \sqrt{252}\;\sigma_{\text{daily}}
$$

*Why the square root:* if daily returns are independent with variance $\sigma^2$, the variance of a sum of $T$ of them is $T\sigma^2$ (variances of independent variables add), so the standard deviation is $\sigma\sqrt{T}$.

**Example:** daily vol of $1\%$ means annual vol $\approx 1\% \times \sqrt{252} \approx 15.9\%$.

**Caveat:** the $\sqrt{T}$ rule assumes no autocorrelation. Trending or mean-reverting series break it.

| Frequency | Periods per year |
|---|---|
| Daily (equities) | 252 |
| Weekly | 52 |
| Monthly | 12 |
| Crypto (24/7) daily | 365 |

---

## 6. Excess return

$$
R^{\text{excess}}_t = R_t - R_{f,t}
$$

**In plain English:** the return above what a risk-free asset (e.g. Treasury bills) would have paid. It is the "reward for taking risk", and the numerator of the [Sharpe ratio](../04-evaluation/risk-adjusted-metrics.md).

---

## 7. Realized volatility from returns

$$
\hat\sigma = \sqrt{\frac{1}{n-1}\sum_{t=1}^{n}\left(r_t - \bar{r}\right)^2}
$$

This is the sample standard deviation from [descriptive statistics](../01-statistics/descriptive-statistics.md), applied to log returns, then annualized with $\sqrt{252}$.

```python
vol_annual = r.std(ddof=1) * np.sqrt(252)
```

---

Previous: [distributions](../01-statistics/distributions.md) · Next: [risk-adjusted metrics](../04-evaluation/risk-adjusted-metrics.md)
