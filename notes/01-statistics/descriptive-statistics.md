# Descriptive Statistics

Descriptive statistics summarize a set of numbers (for us: usually returns) with a few figures: where the data is centered, how spread out it is, and what shape it has.

Throughout, we have $n$ observations $x_1, x_2, \dots, x_n$.

---

## 1. Mean (average)

$$
\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i
$$

**In plain English:** add everything up and divide by how many numbers you have. It is the "balance point" of the data.

**Finance use:** the average return per period. Beware: a few extreme days can drag the mean a lot.

| Symbol | Meaning |
|---|---|
| $x_i$ | the $i$-th observation (e.g. the return on day $i$) |
| $n$ | number of observations |
| $\bar{x}$ | sample mean ("x-bar") |

**Example:** returns $1\%, -2\%, 3\%$ give $\bar{x} = (1 - 2 + 3)/3 \approx 0.67\%$.

```python
import numpy as np

np.mean(x)
```

---

## 2. Median

$$
\text{median}(x) = \text{the middle value of the sorted data}
$$

If $n$ is even, it is the average of the two middle values.

**In plain English:** half of the observations are below it, half above. Unlike the mean, it is barely affected by outliers, so comparing mean vs. median is a quick check for skew or extreme values.

```python
np.median(x)
```

---

## 3. Variance

Variance measures how far the data typically is from its mean, **in squared units**.

### Population variance (you have *all* the data)

$$
\sigma^2 = \frac{1}{n}\sum_{i=1}^{n}\left(x_i - \mu\right)^2
$$

### Sample variance (you have a *sample* and want to estimate the true variance)

$$
s^2 = \frac{1}{n-1}\sum_{i=1}^{n}\left(x_i - \bar{x}\right)^2
$$

**In plain English:** for each observation, measure its distance from the mean, square it (so negatives and positives do not cancel, and big misses count more), then average those squares.

**Why $n-1$ (Bessel's correction)?** The sample mean $\bar{x}$ is computed from the same data, so the points sit slightly closer to $\bar{x}$ than to the true mean $\mu$. Dividing by $n$ would therefore systematically *underestimate* the variance. Dividing by $n-1$ fixes that bias. In finance we almost always work with samples, so **use $n-1$**.

| Symbol | Meaning |
|---|---|
| $\mu$ | true (population) mean |
| $\sigma^2$ | population variance |
| $s^2$ | sample variance |

```python
np.var(x, ddof=1)  # ddof=1 -> divide by n-1 (numpy default is ddof=0!)
```

> **Gotcha:** `numpy.var` defaults to `ddof=0` (population). `pandas.Series.var()` defaults to `ddof=1` (sample).

---

## 4. Standard deviation

$$
s = \sqrt{s^2}
$$

**In plain English:** the square root of the variance, which brings the measure back to the **original units** (e.g. percent). Roughly: "a typical distance from the mean".

**Finance use:** the standard deviation of returns is called **volatility** and is the most common measure of risk.

```python
np.std(x, ddof=1)
```

---

## 5. Covariance

$$
\text{Cov}(X, Y) = \frac{1}{n-1}\sum_{i=1}^{n}\left(x_i - \bar{x}\right)\left(y_i - \bar{y}\right)
$$

**In plain English:** do two variables move together?
- Positive: when $X$ is above its mean, $Y$ tends to be above its mean too.
- Negative: they tend to move in opposite directions.
- Near zero: no linear relationship.

The number depends on the units of $X$ and $Y$, so its size is hard to interpret on its own. Note $\text{Cov}(X, X) = \text{Var}(X)$.

**Finance use:** portfolio risk. For two assets with weights $w_1, w_2$:

$$
\sigma_p^2 = w_1^2\sigma_1^2 + w_2^2\sigma_2^2 + 2\,w_1 w_2\,\text{Cov}(R_1, R_2)
$$

This is why diversification works: assets with low or negative covariance reduce total portfolio variance.

```python
np.cov(x, y)[0, 1]
```

---

## 6. Correlation (Pearson)

$$
\rho_{X,Y} = \frac{\text{Cov}(X, Y)}{\sigma_X \,\sigma_Y}
$$

**In plain English:** covariance rescaled to always lie between $-1$ and $+1$, so it is comparable across any pair of variables.

| Value | Interpretation |
|---|---|
| $+1$ | perfect positive linear relationship |
| $0$ | no *linear* relationship (there may still be a non-linear one) |
| $-1$ | perfect negative linear relationship |

**Finance warning:** correlations are unstable and tend to jump toward $+1$ in crashes, exactly when you need diversification most. Correlation is also not causation.

```python
np.corrcoef(x, y)[0, 1]
```

---

## 7. Skewness

$$
\text{Skew} = \frac{1}{n}\sum_{i=1}^{n}\left(\frac{x_i - \bar{x}}{s}\right)^3
$$

**In plain English:** measures the **asymmetry** of the distribution.
- $\text{Skew} = 0$: symmetric (like the normal distribution).
- $\text{Skew} < 0$: long left tail, occasional large losses. Typical of equity returns and "selling insurance" strategies.
- $\text{Skew} > 0$: long right tail, occasional large gains.

Each deviation is divided by $s$ so the result has no units; cubing keeps the sign, so tail direction matters.

```python
from scipy.stats import skew

skew(x)
```

---

## 8. Kurtosis (excess)

$$
\text{Kurt}_{\text{excess}} = \frac{1}{n}\sum_{i=1}^{n}\left(\frac{x_i - \bar{x}}{s}\right)^4 - 3
$$

**In plain English:** measures how **heavy the tails** are, i.e. how often extreme values occur compared to a normal distribution. The $-3$ makes the normal distribution score exactly $0$.
- $\text{Kurt}_{\text{excess}} > 0$ ("fat tails" / leptokurtic): extreme moves are more common than a normal distribution predicts.
- $\text{Kurt}_{\text{excess}} < 0$: thinner tails than normal.

**Finance use:** daily returns have strongly positive excess kurtosis. A "5-sigma day" that a normal model says happens once in millions of years shows up much more often in real markets. Any risk model that assumes normality underestimates tail risk.

```python
from scipy.stats import kurtosis

kurtosis(x)  # excess kurtosis by default (Fisher definition)
```

---

## Quick summary

| Quantity | Question it answers |
|---|---|
| Mean | Where is the center? |
| Median | Where is the center, ignoring outliers? |
| Variance / Std. dev. | How spread out is it? |
| Covariance / Correlation | Do two things move together? |
| Skewness | Is it lopsided? Which tail is longer? |
| Excess kurtosis | How fat are the tails? |

Next: [distributions](distributions.md) · Applied to prices: [returns](../02-markets/returns.md)
