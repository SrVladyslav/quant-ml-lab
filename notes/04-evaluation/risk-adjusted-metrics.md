# Risk-Adjusted Performance Metrics

A strategy that earns 20% a year is not automatically better than one earning 10%. What matters is how much **risk** you took to get that return. These metrics compare return per unit of risk.

All of them take a series of per-period returns $R_1, \dots, R_T$. See [returns](../02-markets/returns.md) for how to compute them and for annualization.

---

## 1. Sharpe ratio

$$
\text{Sharpe} = \frac{\bar{R} - R_f}{\sigma}
$$

**In plain English:** average excess return (return above the risk-free rate) divided by the volatility of returns. "How much extra return did I earn for each unit of risk?"

| Symbol | Meaning |
|---|---|
| $\bar{R}$ | average return per period |
| $R_f$ | risk-free rate **per period** |
| $\sigma$ | standard deviation of returns, same period |

### Annualized Sharpe

Mean scales with $N$ and volatility with $\sqrt{N}$, so Sharpe scales with $\sqrt{N}$ (with $N = 252$ for daily data):

$$
\text{Sharpe}_{\text{annual}} = \sqrt{N}\;\frac{\bar{R} - R_f}{\sigma}
$$

**Example:** daily mean excess return $0.05\%$, daily vol $1\%$, so daily Sharpe $= 0.05$ and annual Sharpe $= 0.05\times\sqrt{252} \approx 0.79$.

**Rough guide (live, after costs):** below 0.5 is weak, around 1 is decent, above 2 is excellent and should make you suspicious of a backtest.

```python
import numpy as np

excess = r - rf_daily
sharpe = np.sqrt(252) * excess.mean() / excess.std(ddof=1)
```

**Limitations:**
- Treats upside and downside volatility as equally "bad".
- Ignores skew and fat tails; a strategy that sells tail risk can show a great Sharpe until it blows up.
- Is itself a noisy estimate. With few years of data, the standard error is large. Picking the best of many backtests inflates it (see [t-statistic](../01-statistics/distributions.md)).

---

## 2. Sortino ratio

$$
\text{Sortino} = \frac{\bar{R} - R_f}{\sigma_{\text{down}}}, \qquad
\sigma_{\text{down}} = \sqrt{\frac{1}{T}\sum_{t=1}^{T}\min(R_t - R_f,\,0)^2}
$$

**In plain English:** like Sharpe, but the denominator only counts **downside** deviations (returns below the target). Upside volatility is not punished, which matches how investors actually feel about risk.

```python
downside = np.minimum(excess, 0)
sortino = np.sqrt(252) * excess.mean() / np.sqrt((downside**2).mean())
```

---

## 3. Drawdown and maximum drawdown

Let $W_t$ be the cumulative wealth (equity curve) and $M_t = \max_{s\le t} W_s$ its running peak.

$$
\text{DD}_t = \frac{W_t}{M_t} - 1 \;\;(\le 0), \qquad
\text{MaxDD} = \min_t \text{DD}_t
$$

**In plain English:** the drawdown is how far you are below your previous all-time high; the **maximum drawdown** is the worst peak-to-trough loss over the whole history. It answers: "what is the most painful loss I would have lived through?"

**Why it matters:** recovering from a loss needs a bigger gain than the loss itself:

$$
\text{required gain} = \frac{1}{1-L} - 1
$$

A $50\%$ loss needs a $+100\%$ gain to get back to even.

```python
equity = (1 + r).cumprod()
drawdown = equity / equity.cummax() - 1
max_dd = drawdown.min()
```

---

## 4. Calmar ratio

$$
\text{Calmar} = \frac{\text{annualized return}}{\lvert \text{MaxDD} \rvert}
$$

**In plain English:** return per unit of worst-case pain. A Calmar of $1$ means that the yearly return equals the worst drawdown.

**Caveat:** max drawdown is a single historical event, so Calmar is very noisy and tends to worsen the longer the sample.

---

## 5. Volatility (annualized)

$$
\sigma_{\text{annual}} = \sqrt{N}\,\sigma_{\text{period}}
$$

The baseline risk measure; see [returns, annualization](../02-markets/returns.md).

---

## Quick comparison

| Metric | Risk measured | Weakness |
|---|---|---|
| Sharpe | total volatility | penalizes upside; ignores tails |
| Sortino | downside volatility only | needs a chosen target; fewer data points in the denominator |
| Max drawdown | worst peak-to-trough loss | one single event, very noisy |
| Calmar | max drawdown | same as max drawdown |

Previous: [returns](../02-markets/returns.md)
