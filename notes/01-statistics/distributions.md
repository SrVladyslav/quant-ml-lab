# Distributions and Inference Basics

A short reference for the probability ideas that show up everywhere in quant finance and ML.

---

## 1. Normal distribution

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right), \qquad X \sim \mathcal{N}(\mu, \sigma^2)
$$

**In plain English:** the bell curve. It is fully described by two numbers: the mean $\mu$ (center) and the standard deviation $\sigma$ (width).

Rule of thumb ("68-95-99.7"): about 68% of values fall within $\pm 1\sigma$ of the mean, 95% within $\pm 2\sigma$, and 99.7% within $\pm 3\sigma$.

**Finance caveat:** real returns are **not** normal. They have fatter tails and negative skew (see [descriptive statistics](descriptive-statistics.md)). The normal is a convenient first approximation, not the truth.

---

## 2. Z-score

$$
z = \frac{x - \mu}{\sigma}
$$

**In plain English:** how many standard deviations a value is away from the mean. It converts any variable to a common, unit-free scale.

**Example:** with $\mu = 0.05\%$ and $\sigma = 1\%$ daily, a $-3\%$ day has $z = (-3 - 0.05)/1 \approx -3.05$, which is a very unusual day under a normal model.

**Use:** outlier detection, standardizing features before ML (`StandardScaler` does exactly this), and mean-reversion signals.

---

## 3. Standard error of the mean

$$
\text{SE} = \frac{s}{\sqrt{n}}
$$

**In plain English:** how much the *sample mean* itself would wobble if you repeated the experiment. It shrinks with $\sqrt{n}$: to halve the uncertainty you need **four times** the data.

**Finance use:** estimating expected returns is notoriously hard. With daily vol of 1% and 1 year of data ($n \approx 252$), $\text{SE} \approx 1\%/\sqrt{252} \approx 0.063\%$ per day, which is often as large as the average return you are trying to measure.

---

## 4. t-statistic

$$
t = \frac{\bar{x} - \mu_0}{s/\sqrt{n}}
$$

**In plain English:** the sample mean's distance from a hypothesized value $\mu_0$ (usually $0$), measured in standard errors. A large $|t|$ (rule of thumb $> 2$) suggests the mean is unlikely to be $\mu_0$ by chance alone.

**Finance use:** "Is this strategy's average return really different from zero?" Be careful: testing many strategies and keeping the best one inflates $t$ by luck (multiple testing / data snooping).

---

## 5. Central Limit Theorem (CLT)

$$
\bar{X}_n \;\approx\; \mathcal{N}\!\left(\mu,\ \frac{\sigma^2}{n}\right) \quad \text{for large } n
$$

**In plain English:** averages of many independent observations look normal, *even if the individual observations are not*. This is why means, and things built from means, can be analyzed with normal-based tools.

**Caveats:** it needs finite variance and roughly independent data. Heavy-tailed or strongly autocorrelated financial data converge slowly, so "large $n$" may need to be very large.

---

## 6. Law of large numbers

$$
\bar{X}_n \xrightarrow{\;n\to\infty\;} \mu
$$

**In plain English:** with more data, the sample average gets closer to the true mean. The CLT describes *how fast and in what shape* it gets there.

---

Previous: [descriptive statistics](descriptive-statistics.md) · Next: [returns](../02-markets/returns.md)
