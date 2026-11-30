---
title: "How Many Should We Stock?"
subtitle: "Daily retail stock planning — Machine Learning course project, Topic 3"
author:
  - "Manne Rohith Sai - BT2024144"
  - "Sunnapu Suhith Reddy - BT2024066"
  - "Repalle Dhanush - BT2024155"
  - "Lingutla Neelesh - BT2024152"
  - "Muliki Bala Samba Siva Brijesh - BT2024263"
date: |
  Team007 — Problem ID 3 (Retail Stock Planning)\
  November 2026\
  GitHub repository: <https://github.com/Rohithmanne13/ML_Project>\
  Dataset: <https://huggingface.co/datasets/autogluon/fev_datasets> (configuration `rohlik_sales_1D`)
abstract: |
  A retailer must decide every day how many units of each product to stock at each location. Using the sales data
  of the retailer Rohlik (seven warehouses), for every product at every warehouse and for every day $t$ of a 140-day test window,
  the task is to forecast the units sold ($\hat y$) and to decide how many units to stock ($q$), using only information
  available at the end of day $t-14$. 117 features (input variables) that provably respect this 14-day rule are
  engineered; eleven models (two baselines, least squares, Ridge, LASSO, PCA regression, Decision Tree, Random Forest,
  AdaBoost, Gradient Boosting, XGBoost) are compared; and the forecast is turned into a stocking decision by
  minimising a stocking cost. The best models, XGBoost and Gradient Boosting, reach a test WAPE (weighted absolute
  percentage error: total absolute error divided by total sales) of about 20%, a third lower than a seasonal baseline
  (30%); stocking 13% above the forecast lowers the stocking cost by a further 7%. Three additional analyses explain
  where the accuracy comes from (feature ablation, i.e. removing groups of features), what it costs to compute
  (efficiency) and where the models still fail (error analysis).
---

# Problem, metrics and approach

**Task.** For every *series* (one product at one warehouse) and every test day $t$, two numbers are produced: the
forecast $\hat y_t$ ("y-hat", the predicted units sold) and the number of units $q_t$ to stock. The decision for day
$t$ is made at the **end of day $t-14$**, because ordering needs a *lead time* (the time between placing an order and
receiving the goods). A prediction for day $t$ may therefore use only (i) *outcomes* (values that are only known
after a day is over: sales, orders, availability) up to day $t-14$; (ii) information *known in advance* for day $t$
itself, such as the planned price, planned promotions and the holiday calendar; and (iii) *static* attributes that
never change (product, category, warehouse).

**Metrics.** The problem statement fixes the two metrics.

* **Primary metric: WAPE** (Weighted Absolute Percentage Error; it measures forecast accuracy, lower is better),
  pooled over all *evaluated rows* (the test rows that are scored, defined in Section 2):
  $$\text{WAPE}=\frac{\sum_i |y_i-\hat y_i|}{\sum_i y_i}.$$
  Here $y_i$ is the actual and $\hat y_i$ the predicted sales of row $i$. WAPE is *scale-free* (a percentage, so
  products of any size can be pooled) and weights every error by sales volume. It does not explode on days with tiny
  sales, unlike a per-row percentage error (MAPE, where 1 unit wrong on a 1-unit day is already 100%), and it is not
  dominated by a few huge series, unlike RMSE (root mean squared error, which squares errors and so magnifies the
  largest ones). WAPE = 20% means the forecasts are off by 20 units for every 100 units sold.
* **Decision metric: Normalised Stocking Cost (NSC).** The problem statement names NSC but gives no formula, so it is
  defined here as the stocking cost divided by total sales, exactly like WAPE:
  $$\text{NSC}=\frac{\sum_i \big[c_u\,(y_i-q_i)^+ + c_o\,(q_i-y_i)^+\big]}{\sum_i y_i},$$
  where $(x)^+=\max(x,0)$, so $(y-q)^+$ is the number of units short (lost sales) and $(q-y)^+$ the number of units
  left over. $c_u$ is the cost of one unit of lost sale ("under") and $c_o$ the cost of one unsold unit ("over").
  With $c_u=c_o=1$ and $q=\hat y$, NSC equals WAPE (an automated test in `tests/test_metrics.py` checks this). The
  main setting is $c_u=2$, $c_o=1$: a lost sale costs the profit margin plus customer goodwill, while most surplus
  groceries can still be sold the next day. Because this ratio is an assumption, the ratios 1:1, 3:1, 4:1 and 1:2 are
  reported as well. NSC is a plain number (cost per unit of demand), not a percentage. As required, the *policy* (the
  rule that turns $\hat y$ into $q$) $q=\hat y$ is always reported next to the improved policy.

**Approach.** The project is a sequence of experiments, each answering one question:

| # | Question |
|----|------------------------------------------------------------|
| 1 | Do the features really obey the 14-day rule? |
| 2 | Which target (the quantity the model learns to predict) and which loss (the error the model minimises while learning) should the models use? |
| 3 | Which model forecasts best, and why? |
| 4 | How should a forecast be turned into a stock quantity? |
| 5 | Which information drives the accuracy, and what does the 14-day rule cost? (Analysis A) |
| 6 | What does each model cost to train and run? (Analysis C) |
| 7 | Where do the models still fail? (Analysis E) |

Every choice (features, target, loss, *hyper-parameters* — settings that are chosen rather than learned by the model,
such as tree depth —, the number of boosting stages, safety margins) was made on a *validation window* (a 140-day
period just before the test window, used only for making choices). The test window was used **exactly once**, for
the final numbers, so the test results are an honest estimate of performance on unseen days.

# Data and hold-out protocol

**Dataset.** Hugging Face (a public dataset repository) `autogluon/fev_datasets`, configuration `rohlik_sales_1D`
(the daily version, as required). It has 5,390 product–warehouse series over 1,402 days, i.e. 4.96 million
*series-days* (one row = one series on one day), with sales, planned price, seven discount types, holiday /
shop-closure / school-holiday calendars, total orders and availability.

**Project subset.** Training eleven models on all 4.96 million rows does not fit within about 8 GB of RAM and a
reasonable time, especially for the three boosting algorithms that are *single-core* (they can use only one CPU core
per model). The project therefore uses a **stratified random sample of whole series**: *stratified* means the sample
is drawn separately inside each warehouse, so every warehouse keeps its share of the data. In every warehouse, series
were drawn at random (*seed* 42, a fixed random-number starting point, so the same sample is drawn every time) until
that warehouse's share of the rows was reached. This gives **436 series (411 products, all 7 warehouses, all 3
top-level categories — Bakery, Fruit and vegetables, Meat and fish) and 403,490 series-days**; the warehouse mix
differs from the full data by at most 0.2 percentage points. *Whole series* were sampled, not individual days,
because every kept series must keep its complete history: the protocol ($D$, $n_{test}$) and the *yearly lags* (sales
364 days earlier) stay exactly as the problem statement defines them. All results in this report refer to this
subset.

**Protocol (problem statement, §4).** $D$ is the number of days in the timeline and $n_{test}$ the length of the test
window: $D=1{,}402$, so $n_{test}=\text{round}(0.10\times1402)=140$ days. The validation window has the same length
and lies just before the test window; everything before it is training. *Valid rows* are series-days where the
product was listed, so its sales are known.

| Window | Dates | Valid rows | Role |
|------------|------------------------------------|--------------|----------------------|
| Training | 2020-08-01 to 2023-08-27 | 248,439 | fit the models |
| Validation | 2023-08-28 to 2024-01-14 (140 days) | 40,842 | every choice |
| **Test** | **2024-01-15 to 2024-06-02** (140 days) | 40,539 | final numbers, once |

Training and validation together form the *development* data.

![Total daily sales of the subset and the number of listed series per day, with the validation and test windows. The number of listed products grows over time, and Christmas closures show as sharp dips.](../results/figures/eda/eda_01_timeline_splits.png){width=82%}

The split is by time only. *K-fold cross-validation* (cutting the data into K parts and holding out each part once)
and *LOOCV* (leave-one-out cross-validation: holding out every single row once) are deliberately *not* used: they
mix days, so the model would be trained on the future and evaluated on the past. That *leaks* information (lets the
model see what it should not know), because neighbouring days are strongly related: the *lag-1 autocorrelation* (the
correlation between a day's sales and the previous day's sales) is 0.60. **Evaluated rows** are the valid test rows
of series that have at least one valid development row: **39,940 rows of 338 series**. **9 series are excluded**
(first listed inside the test window, so there is nothing to learn from); 89 series have no test rows (they were
*delisted*, i.e. removed from sale, earlier). 18.3% of series-days have no sales value because the product was not
listed that day; these rows are not *imputed* (filled with a guessed value) but kept in the *daily grid* (one row for
every day, so that shifting a series by 14 rows means exactly 14 days) and left out of training and scoring.

**Cleaning.** Every series was checked to lie on a regular daily grid (one row per day, no gaps, no duplicates),
because lags are computed by shifting rows. 32 negative discount values (data errors) were clipped to 0 and
discounts were capped below 100% (no row needed it); there are no negative sales and no non-positive prices; 1.2% of
the listed days have zero sales.

**Column audit (problem statement, §5).** Each input column was classified before any feature was built.
*Outcome-like* columns are only known after the day is over and may only be used *lagged* (taken from an earlier
day); *known-in-advance* columns are planned beforehand and may be used for day $t$ itself.

| Column(s) | Type | Use for day $t$ | Justification |
|----------------------|--------------------|--------------------|------------------------------------------|
| `sales` (target) | outcome-like | lagged $\geq$ 14 days | units sold on day $t$, known only after the day |
| `availability` | outcome-like | lagged $\geq$ 14 days | share of day $t$ the product was in stock, observed only once the day is over |
| `total_orders` | ambiguous, treated as outcome-like | lagged $\geq$ 14 days | realised orders on day $t$, not a plan; differs between products of the same warehouse-day |
| `sell_price_main` | known in advance | value for day $t$ | the retailer sets its selling price ahead of time |
| 7 discount types | known in advance | value for day $t$ | promotions are planned by the retailer before the day |
| `holiday`, `shops_closed` | known in advance | day $t$ and next days | public-holiday and shop-closure calendars are published in advance |
| the 2 school-holiday columns | known in advance | value for day $t$ | school-holiday calendars are published in advance |
| `timestamp` (date) | known in advance | calendar fields of day $t$ | weekday, month, day of year are fixed functions of the date |
| `product_unique_id`, `name` | static | integer codes | product identity and name do not change |
| 4 category levels | static | integer codes | a product's category hierarchy is fixed |
| `warehouse` | static | integer code | the location of a series is fixed |
| `id` | identifier | groups rows into series | one product at one warehouse; not a feature |

`total_orders` is labelled "known" by the benchmark, but it is the *realised* number of orders on day $t$ (what
actually happened, not a plan), and it differs between products of the same warehouse on the same day, so it is not
a planned figure. Following the problem statement's rule for ambiguous columns, it is treated as outcome-like.

# Exploratory analysis: what the data shows

The exploratory data analysis (EDA) had one purpose: every finding below led to a design decision.

* **Sales are extremely skewed** (most days are small, a few are very large). Per series-day: mean 112 units, median
  42, *99th percentile* 1,374 (99% of values are below it), maximum 5,584; *skewness* 6.4 (a measure of asymmetry: 0
  is symmetric, large positive values mean a long tail of very large values). 97.5% of the values are non-integer
  (goods sold by weight). *Decision:* WAPE as the error measure, and a target scaled by each series' usual level
  (Experiment 2), because one model must serve products selling 2 and 2,000 units a day.
* **Strong weekly and yearly patterns.** Sales peak on Thursday–Friday and dip at the weekend (the weekly shape
  differs by warehouse); January–May is about 10% above average and August 15% below. The *autocorrelation at lag k*
  (correlation between sales on a day and sales $k$ days earlier) is 0.60 at lag 1, but still 0.34 at lag 14 and 0.32
  at lag 21, with peaks every 7 days (figure below). *Decision:* the 14-day rule removes the freshest information,
  but same-weekday *lags* (sales 14, 21, 28 … days earlier) and *rolling levels* (averages over recent weeks) keep most
  of the signal. The single feature most correlated with log-sales is the mean of the same weekday over five weeks
  (*Pearson correlation* $r=0.91$; $r$ measures linear relationship, from $-1$ to 1).
* **Promotions and calendar events move sales.** The *lift* (sales divided by the product's usual level) is
  1.8$\times$ for discounts of 20–30%, 2.2$\times$ for 30–50% and 2.9$\times$ above 50% (16% of rows carry a discount);
  shop-closure days sell 14% less and the day before a holiday 7% more (figure below). *Decision:* planned price,
  discounts and the calendar are used for day $t$ itself, as allowed.
* **Stock-outs censor demand.** On 25% of rows the product was not available for the whole day (a *stock-out*). Sales
  are then *censored*: only what was sold from the limited stock is observed, not the true *demand* (what customers
  wanted to buy), so observed sales understate demand. *Decision:* availability is treated as an outcome (lagged
  only), and stock-out days are studied in the error analysis.
* **Features are highly redundant** (many carry the same information). For the linear models the 117 features become
  194 inputs (integer category codes dropped; missing-value indicators and one-hot columns for warehouse and top-level
  category added — a one-hot column is 1 for one category and 0 otherwise). Only 48 *principal components* (new uncorrelated directions found by PCA) are needed to explain 90% of
  their *variance* (total spread). *Decision:* models that cope with *multicollinearity* (inputs that are strongly
  correlated with each other, which makes least-squares weights unstable) — Ridge, LASSO, PCA regression — are part of
  the benchmark.

![Mean autocorrelation of daily sales at each lag. Lags 1–13 (shaded) are forbidden by the 14-day rule; the weekly peaks (orange) remain at lags 14, 21, 28 and beyond.](../results/figures/eda/eda_09_autocorrelation.png){width=78%}

![Sales relative to a product's usual level (1 = usual) by calendar event, discount depth and availability.](../results/figures/eda/eda_07_events_promotions_availability.png){width=100%}

# Experiment 1: features that obey the 14-day rule

**Why.** Breaking the 14-day rule silently would make every later number meaningless (too optimistic), so the rule
has to be enforced in code *and proven*.

**Method.** Every outcome-like column is first *shifted* by 14 days (the value for day $t$ becomes the value of day
$t-14$); only then are lags, rolling statistics and aggregates computed on the shifted series. For example, the
28-day *rolling mean* (average over a moving window) for day $t$ covers days $t-41,\dots,t-14$. This gives
**117 features in 8 groups**:

| Group | # | Examples |
|--------------------|-----|---------------------------------------------------------------------------|
| lags | 28 | sales 14–21, 28, 35 … 56 and 364 days earlier, raw and divided by the series' scale |
| rolling | 27 | 7- to 364-day means and standard deviations, same-weekday mean of 5 weeks, trends (recent vs older level), days since the last sale |
| price & promotion | 17 | planned price, log price, 7 discounts, maximum discount, price vs 14 days before |
| events | 14 | holiday, shop closure, school holidays, next/previous-day flags, days to the next holiday |
| outcome-like, lagged | 10 | availability and orders, lagged $\geq$ 14 days |
| calendar | 7 | day of week, month, day of year, weekend |
| static | 7 | integer codes of warehouse, 4 category levels, product type, product |
| hierarchy | 7 | average sales of the product's category in its warehouse, of the same product in all warehouses, of the whole warehouse (all lagged $\geq$ 14 days) |

The **scale** of a series is its usual daily sales level *known at decision time*: the 28-day mean of sales up to
day $t-14$ (if that is missing, the 112-day or 364-day mean, then the product's or category's level), plus 1 so it is
never zero. It is used for the relative features (sales divided by the scale) and for the scaled target of
Experiment 2.

**Preprocessing for the models.** Features that cannot be computed (for example the 364-day lag of a product listed
for a few months) stay missing. Decision Tree, Random Forest and XGBoost handle missing values natively; AdaBoost and
Gradient Boosting receive the constant $-1$. For the linear models the inputs are prepared further: a log transform
of heavy-tailed non-negative columns, median imputation plus a missing-value indicator, one-hot columns for warehouse
and top-level category (the other integer codes are dropped) and standardisation. Every imputation value, scaler and
code list is fitted on training (or development) rows only, never on the test window.

**The proof (leakage test).** For two *cutoff* dates, *every* outcome value after the cutoff is replaced with random
noise and all features are rebuilt. A feature for a day up to cutoff + 14 may only use outcomes up to the cutoff, so
it must not change; if it changed, it would be using information it is not allowed to have.

**Result.** **0 of 118 feature columns** (the 117 features plus the scale) **change** on any day up to cutoff + 14
(510,760 rows compared bit for bit), while features after that date do change, so the test is *sensitive* (able to
notice changes). As a *negative control* (a deliberately broken version, to show the test really catches leaks), a
build with a 13-day lag is caught: 54–56 features change.

**Conclusion.** The features are leakage-free by construction and by test. During development, the test caught two
subtle bugs (a fallback value computed as a median over *all* dates, including future ones, and a cumulative sum that
ran across all series, so that floating-point rounding made one series' features depend on other series' values),
which shows why an explicit test is necessary.

*Code: `src/features.py` (features), `tests/test_leakage.py` (proof), `src/audit.py` (column audit).*

# Experiment 2: which target and which loss?

**Why.** The *loss* is the error a model minimises while it learns. Two standard choices are the *squared loss*
$(y-\hat y)^2$ (it is what maximum likelihood gives when the noise is Gaussian, i.e. normally distributed) and the
*absolute (L1) loss* $|y-\hat y|$. The *target* is the quantity the model is trained to predict. Sales are heavily
skewed and span three *orders of magnitude* (factors of 10: from about 1 to about 1,000 units), so it was not obvious
which loss and which form of the target a model should learn.

**Method.** XGBoost (same features; *early stopping*, i.e. stop adding trees when validation WAPE, measured in units,
stops improving) was trained on three targets, each under the squared and the absolute loss:

* **raw units** $y$: the sales themselves;
* $\log(1+y)$: the logarithm compresses large values (the $+1$ allows zero sales); predictions are converted back
  with $e^{x}-1$;
* **scaled target** $z = y/\text{scale}$: sales relative to the product's usual level (scale, Experiment 1). $z=1$ is
  a normal day, $z=1.3$ is 30% above normal, $z=0.5$ is half of normal. The model predicts $\hat z$, and the forecast
  in units is $\hat y=\hat z\times\text{scale}$. In $z$, products of very different sizes look alike (a promotion that
  doubles sales gives $z\approx2$ for a small and for a big product), so one model learns one pattern for all.
  Each row gets *sample weight* = scale (rows with larger weight count more in the loss), because an error of 0.1 in
  $z$ is 0.2 units for a product with scale 2 but 200 units for a product with scale 2,000; the weight makes the
  model care about errors in units, which is what WAPE measures.

*Bias* (last column) is the forecast's systematic error: $(\sum\hat y-\sum y)/\sum y$; negative means the model
predicts too little on average (under-forecasts).

| Target | Loss | Validation WAPE | Bias |
|---|---|---|---|
| raw units | squared | 24.9% | $-1.3$% |
| raw units | absolute | 23.8% | $-7.1$% |
| $\log(1+y)$ | squared | 24.4% | $-9.8$% |
| scaled $z$ | squared | 25.8% | $-0.5$% |
| **scaled $z$** | **absolute** | **23.6%** | $-7.0$% |

**Findings.**

* **The absolute loss fits WAPE better than the squared loss**, for both targets: WAPE is itself an absolute error,
  while the squared loss gives huge weight to large errors, so a few very large sales days (promotions, big
  warehouses) pull the trees towards them.
* **A log target under-forecasts** after converting back ($-9.8$% bias): averaging on the log scale predicts
  something closer to a *median* (the middle value) than a *mean* (the average); for skewed sales the median is
  below the mean, which is harmful when lost sales are expensive.
* The absolute loss under-forecasts too ($-7$%), for the same reason (the absolute loss is minimised by the median).
  This is not a problem for stocking, because the safety margin of Experiment 4 corrects it, and the effect is
  measured there.
* The target was still tuned per model in Experiment 3; for linear models the scaled target turns out to be decisive.

*Code: `src/target_experiment.py`; result in `results/target_experiment.json`.*

# Experiment 3: model benchmark

**Why.** The benchmark covers PCA, a Decision Tree, a Random Forest and all main types of boosting, as required.
The goal is to understand *why* some model families work better on this problem, so the models form a ladder of
increasing flexibility, from no learning at all to boosted tree *ensembles* (models made of many trees), all with the
same features, rows and metrics.

**The models and why each is included.**

* **Naive lag-14** (sales on the same weekday two weeks earlier) and **seasonal mean** (mean of the same weekday 2–6
  weeks earlier): *baselines* — simple rules without learning that every model must beat.
* **Least squares** (linear regression): $\hat y = Xw$, a weighted sum of the inputs, with weights $w$ that minimise
  the squared error; they solve the *normal equations* $X^\top X w = X^\top y$. The simplest learned model.
* **Ridge** and **LASSO**: *regularised* least squares, i.e. a penalty on large weights is added to the squared
  error, which keeps the weights stable when inputs are strongly correlated. Ridge adds $\alpha\lVert w\rVert_2^2$
  (the *L2 penalty*, sum of squared weights: shrinks all weights); LASSO adds $\alpha\lVert w\rVert_1$ (the *L1
  penalty*, sum of absolute weights: sets many weights exactly to zero, so it also selects features). $\alpha$
  controls the strength of the penalty.
* **PCA + least squares**: *standardise* the inputs (subtract the mean, divide by the standard deviation), find the
  *principal components* (the directions in which the data varies most: eigenvectors of the covariance matrix,
  computed with the SVD, the singular value decomposition), keep the first $k$, and fit least squares on the
  coordinates of the data along them. PCA never sees the target; it only compresses the inputs.
* **Decision Tree**: splits the data again and again by questions such as "discount > 20%?", each split chosen to
  minimise the squared error in the two resulting groups; the prediction is the average target in the final group
  (*leaf*). It can represent *interactions* (effects that depend on combinations, e.g. promotion $\times$ weekday
  $\times$ product size) that a linear model cannot.
* **Random Forest**: *bagging* (bootstrap aggregating): 200 trees, each trained on a *bootstrap sample* (rows drawn at
  random with replacement) and allowed to choose each split from a random subset of features; their predictions are
  averaged, which reduces *variance* (how much a model changes when the training data changes).
* **AdaBoost, Gradient Boosting, XGBoost**: *boosting*: small trees are fitted one after another, each correcting the
  previous ones. *AdaBoost* (AdaBoost.R2) gives more weight to the rows the previous trees predicted worst and
  combines the trees by a weighted median. *Gradient Boosting* fits each new tree to the *pseudo-residuals* (the
  negative gradient of the loss; for the squared loss simply the residuals $y-\hat y$, what is still wrong) and adds
  it multiplied by a *learning rate* (a small factor such as 0.1, so each tree corrects only a little). *XGBoost* is
  gradient boosting with an L2 penalty on the leaf values and a fast *histogram* split search (feature values are
  grouped into bins and only bin edges are tried as split points).

**Tuning.** Each model was tuned on the validation window over a small *grid* (a list of candidate settings; 48
configurations in total) of standard hyper-parameters: $\alpha$ for Ridge and LASSO; the number of components $k$;
`max_depth` (maximum number of questions from root to leaf) and `min_samples_split` (a group is only split if it has
at least this many rows) for trees; `max_samples` (share of rows in each bootstrap sample) and `max_features` (share
of features tried at each split) for the forest; depth and learning rate for boosting; and the target (raw or scaled).
The number of *boosting stages* (trees added one after another) was chosen by **early stopping on the validation
error** (figure below): Gradient Boosting and XGBoost improve quickly and then flatten, so more stages would only add
cost and the risk of *overfitting* (learning noise in the training data that does not repeat on new data);
AdaBoost's validation curve is noisy and only about 0.2 points wide, a first sign that it suits this target less. All models
were trained on the same 248,439 training rows; the chosen configurations were then *refitted* (trained again) once
on all 289,281 development rows and evaluated once on the test window.

![Validation error against the number of boosting stages; the dashed line marks the stage chosen by early stopping.](../results/figures/benchmark/bm_08_boosting_validation_curves.png){width=100%}

**Results on the test window** (39,940 rows). *CI* is a 95% *bootstrap confidence interval*: the 338 test series are
resampled with replacement 1,000 times, WAPE is recomputed each time, and the range holding the middle 95% of these
values is reported; it shows how much the score could vary with a different set of products. *Bias* as in
Experiment 2 (negative = under-forecast); $z$ = scaled target; "trees" and "learners" = number of boosting stages.

| Model | Chosen setting | Val. WAPE | **Test WAPE** (95% CI) | Bias |
|--------------------|------------------------------------|-----------|----------------------|----------|
| XGBoost | absolute loss, $z$, depth 8, 1,422 trees | 23.5% | **20.1%** (17.9–22.5) | $-4.9$% |
| Gradient Boosting | absolute loss, $z$, depth 6, 380 trees | 23.4% | **20.2%** (18.0–22.6) | $-5.3$% |
| Random Forest | raw, 50% samples, max_features 0.5 | 25.4% | 22.1% (19.8–24.7) | $+2.0$% |
| AdaBoost | depth 10, $z$, 100 learners | 26.9% | 22.8% (20.3–25.5) | $+1.2$% |
| Ridge | $\alpha=10^7$, $z$ | 26.6% | 23.6% (20.7–27.0) | $-2.8$% |
| LASSO | $\alpha=0.01$, $z$, 35 non-zero weights | 26.5% | 23.6% (20.9–26.8) | $-4.5$% |
| PCA + least squares | 65 components (95% var.), $z$ | 27.5% | 24.4% (21.5–27.9) | $-3.3$% |
| Decision Tree | depth 20, min split 2000, $z$ | 27.4% | 24.7% (22.8–27.1) | $-0.1$% |
| Least squares | $z$ | 31.5% | 26.9% (23.8–30.7) | $-10.8$% |
| Seasonal mean | — | 31.1% | 29.9% (25.4–34.5) | $-1.0$% |
| Naive lag-14 | — | 35.7% | 35.0% (29.7–40.7) | $+0.5$% |

![Test WAPE of every model with 95% series-bootstrap confidence intervals (whiskers).](../results/figures/benchmark/bm_01_test_wape.png){width=80%}

**Interpretation.** (Below, *model bias* means systematic underfitting — a model too simple to capture the
pattern — and *model variance* means sensitivity to the particular training rows; together they form the
*bias–variance trade-off*. "Points" are percentage points of WAPE.)

1. **Gradient boosting is the best family.** XGBoost (20.1%) and Gradient Boosting (20.2%) are *statistically tied*
   (their confidence intervals overlap almost completely, so the difference could be chance) and are **33% more
   accurate than the seasonal baseline**. Fitting trees one after another to what is still wrong lowers the model
   bias.
2. **Bagging beats a single tree, but not boosting.** The Random Forest (22.1%) cuts the single tree's error (24.7%)
   by averaging away its variance. For the forest the target mattered most: on the scaled target it stayed at
   27.9–29.6% validation WAPE, on raw units it reached 25.6%, and larger bootstrap samples (50% instead of 10% of the
   rows per tree) added a little more (25.4%). The forest minimises the squared error, and with the squared loss the
   scaled target was also worse for XGBoost (Experiment 2: 25.8% vs 24.9%).
3. **AdaBoost is the weakest boosting method.** Its re-weighting focuses later trees on the few rows with huge errors
   (promotion spikes), which helps less on this noisy target than fitting residuals.
4. **Regularisation and PCA rescue least squares.** Plain least squares (26.9%) suffers from 194 highly correlated
   inputs (multicollinearity makes its weights large and unstable). The L2 penalty of Ridge (23.6%) shrinks these
   weights; its validation error is *U-shaped* in $\alpha$ (too small: unstable weights; too large: everything shrunk
   to nothing), with the minimum at $10^7$ inside the grid — a clear bias–variance trade-off. LASSO matches Ridge
   with only 35 non-zero weights, so most features are redundant for a linear model. Keeping the 65 principal
   components that explain 95% of the variance also helps (24.4%); fewer components (5–40) were worse.
5. **The target matters most for linear models.** Least squares on raw units has a validation WAPE of 60.8%, on the
   scaled target 31.5%: one set of weights cannot fit products of very different sizes, but it can fit sales relative
   to each product's usual level.
6. **All linear models trail the tree ensembles**, because a weighted sum cannot represent interactions such as
   "this discount on this weekday for this kind of product".
7. **Validation and test agree** (Pearson correlation 0.98 between the models' validation and test WAPE), so choosing
   models on validation was reliable. Test errors are lower than validation errors for every model, because the
   validation window contains the Christmas peak and shop closures, while January–June is calmer.

*Code: `src/models.py` (all models), `src/tune.py` (tuning), `src/final.py` (refit and the single test run);
results in `results/tuning_results.csv` and `results/test_metrics.csv`.*

# Experiment 4: from forecast to stocking decision

**Why.** A forecast is not yet a decision. When a lost sale costs more than an unsold unit, stocking exactly the
forecast is not optimal, and models that under-forecast (negative bias) make it worse. The aim is the simplest
principled way to turn $\hat y$ into a good $q$.

**Method.** Next to $q=\hat y$ (always reported), a **safety margin** is used: stock $q=m\cdot\hat y$, a fixed
multiple of the forecast (e.g. $m=1.13$ means 13% extra). $m$ is chosen on the *validation* window as the value that
minimises NSC (*cost-function minimisation*). $\text{NSC}(m)$ is *piecewise linear* (made of straight pieces) and
*convex* (bowl-shaped, so it has a single minimum) in $m$; its *derivative* (slope)
$$\frac{d\,\text{NSC}}{dm}\;\propto\;\sum_i \hat y_i\big[c_o\,\mathbf 1(m\hat y_i>y_i)-c_u\,\mathbf 1(m\hat y_i<y_i)\big]$$
(where $\mathbf 1(\cdot)$ is 1 if the condition holds and 0 otherwise) is negative while raising $m$ still saves more
shortage cost than it adds leftover cost, and turns positive after the minimum. It changes sign where the
$\hat y$-weighted share of rows with $y/\hat y<m$ reaches $c_u/(c_u+c_o)=2/3$: with a 2:1 cost ratio, demand should be
covered on about two thirds of the (volume-weighted) days. One margin per top-level category is also fitted. The
margins are then applied unchanged to the test window. In the table, *demand served* (fill rate) is the share of the
actual sales that could be satisfied, $\sum\min(y,q)/\sum y$.

| Model | NSC, $q=\hat y$ | NSC, $q=m\hat y$ | $m$ | Demand served, $q=m\hat y$ |
|--------------------------|------------------|------------------|----------|----------------------------|
| XGBoost | 0.327 | **0.304** | 1.13 | 92.3% |
| Gradient Boosting | 0.330 | 0.305 | 1.12 | 92.0% |
| Random Forest | **0.322** | 0.326 | 1.12 | 93.9% |
| AdaBoost | 0.336 | 0.339 | 1.12 | 93.2% |
| Ridge | 0.368 | 0.348 | 1.13 | 91.6% |
| Decision Tree | 0.371 | 0.364 | 1.10 | 91.1% |
| Least squares | 0.458 | 0.388 | 1.16 | 88.3% |
| Seasonal mean | 0.454 | 0.466 | 1.12 | 88.1% |

![Left: NSC of XGBoost for every cost ratio $c_u:c_o$ under the three policies (P0: $q=\hat y$; P1: one safety margin; P1s: one margin per category). Right: demand served against units left over (as a share of demand) as the cost ratio grows.](../results/figures/benchmark/bm_04_nsc_by_cost_ratio.png){width=95%}

**Interpretation.**

1. **Stocking about 13% above the forecast pays** when a lost sale costs twice an unsold unit: for XGBoost the
   stocking cost drops from 0.327 to 0.304 ($-7$%) and the share of demand served rises from 87.5% to 92.3%, at the
   price of more leftovers (units left over: 7.6% $\to$ 15.0% of demand). One margin per category saves a little
   more (0.302).
2. **Bias matters for stocking, not only accuracy.** The margin helps the models that under-forecast (boosting, linear
   models) and does nothing for models that are already *unbiased* (right on average: Random Forest, AdaBoost,
   baselines). That is why the Random Forest has the lowest cost with $q=\hat y$ (0.322) although it is less accurate.
3. **The more a lost sale costs, the more the margin is worth.** For XGBoost the saving grows from almost nothing at
   1:1 (where NSC equals WAPE, 0.201) to 23% at 4:1 (0.577 $\to$ 0.447).
4. **The decisions file** (`results/stocking_decisions_test.csv`: $\hat y$ and $q$ for every series and test day) uses
   **Gradient Boosting**, because it had the best *validation* WAPE; choosing the model by its test score would be
   *selection on the test set* (using the test to make a choice, which makes the test score optimistic). A plan for
   the 14 days after the data ends is in `results/stocking_plan_next14days.csv`.

*Code: `src/policies.py` (margin), `src/final.py` (decisions), `src/metrics.py` (WAPE, NSC).*

# Experiment 5 (Analysis A): which information drives the accuracy?

**Why.** The features come in eight groups. The questions are which groups the models actually need, whether fewer
features or principal components would do, and what the 14-day rule costs. This kind of study is an *ablation*
(removing parts and measuring the effect). All of it uses the validation window only, because feature choices must
never look at the test window. Six models were retrained under each configuration, on the same training rows and
with fixed, slightly lighter (cheaper) settings: XGBoost, Gradient Boosting, Random Forest, AdaBoost, Decision Tree
and least squares (the representative of the linear family; regularisation and PCA are themselves studied here).
This kept the 174 fits affordable; only the comparison between configurations matters.

**Leave one group out** (*LOGO*: retrain without one feature group; the table shows the *increase* in validation WAPE
when that group is removed, as a fraction, so +0.035 = 3.5 points worse; positive = the group helps):

| Removed group | XGBoost | Grad. Boost. | Rand. Forest | AdaBoost | Dec. Tree | Least sq. |
|----------------------|-------------|-------------|-------------|-------------|-------------|-------------|
| **price & promotion** | **+0.035** | **+0.038** | **+0.058** | +0.024 | **+0.043** | **+0.026** |
| rolling statistics | +0.003 | +0.005 | +0.002 | **+0.087** | +0.021 | 0.000 |
| calendar | +0.005 | +0.009 | +0.001 | $-0.005$ | +0.001 | $-0.009$ |
| static codes | 0.000 | +0.006 | +0.001 | +0.002 | $-0.001$ | $-0.033$ |
| each of the other four | $\leq$ +0.003 | $\leq$ +0.006 | $\leq$ +0.003 | $\leq$ +0.003 | $\leq$ +0.002 | $\leq$ 0 |

**Lead time.** All features were rebuilt as if the decision were made $h$ days ahead (outcomes known up to day
$t-h$), for $h=1,7,14,21,28$. $h<14$ is not allowed by the task; it only measures the price of the rule.

![Validation WAPE against the information lead time $h$. The task requires $h=14$ (dashed line); the shaded area is not allowed.](../results/figures/ablation/ab_04_lead_time.png){width=86%}

**Interpretation.**

1. **Planned prices and promotions are the one group every model needs** (removing them costs 2.4–5.8 points of
   WAPE). Past sales cannot anticipate a promotion; the plan can. In a *forward build-up* (start with the lag features
   and add the other groups one at a time), adding this group gave the biggest single improvement (XGBoost 27.1%
   $\to$ 23.5%).
2. **Most other groups are redundant with each other.** Removing the rolling statistics hardly matters for gradient
   boosting because the lags carry the same information, but AdaBoost loses 8.7 points without them: the weaker
   learners rely on the ready-made averages. The Random Forest's *feature importance* (how much each feature reduces
   the squared error over all splits that use it) agrees: rolling statistics account for 79% of it (top features: the
   56- and 28-day means and the same-weekday mean).
3. **The static group helps trees but not least squares** (removing it improves least squares by 3.3 points). For
   trees it holds integer codes that are useful for splits ("code < 17?"). Least squares never uses those codes
   (a code is meaningless as a number multiplied by a weight); it only sees one-hot warehouse and category columns,
   and plain least squares, unstable with 194 correlated inputs, does better without them, just as it does without
   the outcome-like lagged group (2.0 points) or the calendar group (1.0 point): the multicollinearity problem that
   Ridge solves.
4. **Feature selection beats PCA for trees.** Validation WAPE of every model with all 117 features, with $k$ principal
   components instead (PCA), and with selected features:

   | Inputs | XGBoost | Grad. Boost. | Rand. Forest | AdaBoost | Dec. Tree | Least sq. |
   |------------------------------|----------|----------|----------|----------|----------|----------|
   | all 117 features (no PCA) | 23.6% | 23.5% | 25.3% | 27.5% | 27.4% | 31.5% |
   | PCA, 40 components | 24.3% | 24.8% | 26.6% | 28.9% | 29.8% | 29.7% |
   | PCA, 20 components | 25.4% | 25.5% | 27.1% | 29.6% | 28.7% | 30.0% |
   | PCA, 10 components | 26.7% | 26.7% | 27.5% | 29.8% | 28.9% | 30.8% |
   | PCA, 5 components | 30.7% | 30.8% | 32.3% | 31.8% | 32.5% | 33.1% |
   | top-40 features (importance) | 24.2% | 24.4% | 25.5% | 27.6% | 28.0% | 28.7% |
   | 34 features kept by LASSO | 24.0% | 24.0% | 25.8% | 27.5% | 27.4% | 28.2% |

   Every tree model is best with all features (no PCA), and with only 5 components every model is clearly worse;
   least squares is the only model that PCA improves (31.5% $\to$ 29.7%). Keeping only the 40 most important features, or the 34 features LASSO
   keeps (non-zero weights), stays within 0.01 WAPE of the full set, while replacing the features by 40 principal
   components costs XGBoost 0.7 and Gradient Boosting 1.2 points (24.3% vs 23.6%, and 24.8% vs 23.5%): the directions of
   maximum variance are not necessarily the most predictive ones, and each component mixes many features, so the
   trees can no longer split on a single meaningful feature. The single Decision Tree was unstable in two
   configurations (about 70% WAPE), another face of its high variance.
5. **The 14-day rule has a real price.** XGBoost would reach 19.7% validation WAPE with next-day information, 23.5% at
   the required 14 days and 25.8% at 28 days; least squares degrades much faster (21.1% $\to$ 31.5% $\to$ 38.7%).
   Shorter *replenishment* lead times (faster restocking) would be worth money, and the flexible models suffer least
   from long ones.

*Code: `analyses/ablation.py`; results in `results/ablation.csv` and `results/feature_importance.csv`.*

# Experiment 6 (Analysis C): what does each model cost?

**Why.** Accuracy is only one criterion: a stock planner must also be retrained often and predict quickly. The
measurements are the training time of the final refit, the prediction (*inference*) time, the model size on disk,
how accuracy grows with the amount of training data, and how much each model gains from parallel CPU cores
(*threads*: units of work that run at the same time). All timings were measured on the same CPU (Intel i7-13700HX,
24 threads).

| Model | Training (s) | Prediction (s per 100k rows) | Size (MB) | Test WAPE |
|------------------------------|---------------|----------------------|-------------|--------------------|
| XGBoost | 478 | 0.84 | 7.7 | 20.1% |
| Gradient Boosting | 4,273 | 1.02 | 1.7 | 20.2% |
| Random Forest | 851 | 0.88 | 184.6 | 22.1% |
| AdaBoost | 1,723 | 1.52 | 6.4 | 22.8% |
| Decision Tree | 159 | 0.03 | 0.05 | 24.7% |
| Ridge, LASSO, least squares | 13–21 | 0.45–0.47 | 0.01 | 23.6–26.9% |

**Parallelism.** Retrained with one thread and with all 24 threads, the **Random Forest becomes 11.4$\times$ faster**
(2,740 s $\to$ 240 s) but **XGBoost only 1.2$\times$** (182 s $\to$ 152 s).

![Test WAPE against training time (log scale: each step is a factor of 10); the bubble area is the model size. The best trade-offs lie at the bottom left.](../results/figures/efficiency/ef_01_accuracy_vs_cost.png){width=92%}

**Interpretation.**

1. **XGBoost gives the best accuracy at a moderate cost**: it trains 9$\times$ faster than Gradient Boosting for the
   same accuracy, because its histogram split search tries only bin edges instead of every value, and runs in
   parallel.
2. **Bagging parallelises, boosting does not.** The forest's trees are independent of each other, so they can be
   built at the same time on all cores; boosting must build its trees one after another (each tree needs the errors
   of the previous ones), and only the work *inside* one tree can be shared. The forest pays with its size: 185 MB of
   deep trees.
3. **More data helps the flexible models most.** From 50,000 to 248,439 training rows, Gradient Boosting improves
   from 24.9% to 23.4% validation WAPE and XGBoost from 24.3% to 23.5%, while the linear models stay flat (they reach
   their limit early: more data cannot fix a model that is too simple). AdaBoost is the exception among the
   flexible models: it does not improve (26.3% $\to$ 26.9%). This makes the subset a reasonable compute
   compromise, and suggests that training on all 5,390 series would help the boosting models a little more.
4. **A single tree is tiny and very fast** (0.03 s per 100k rows: a prediction is only about 20 yes/no questions) but
   not accurate; linear models are the cheapest overall.

*Code: `analyses/efficiency.py`; results in `results/efficiency_*.csv`.*

# Experiment 7 (Analysis E): where do the models still fail?

**Why.** A single WAPE hides where the errors are. Knowing *which* products and days are hard shows what to improve
next and where to be careful with the stocking decision. The test errors of all models were analysed after the
single test run (no model was changed afterwards), by splitting the rows into *segments* (groups of products or days)
defined only from information available before the test window.

The table gives the WAPE within each segment. *Top-10% / bottom-10% sellers* are the series with the highest / lowest
average sales before the test window. *CV* (coefficient of variation) = standard deviation / mean of a series' daily
sales before the test window: a high CV means erratic sales. *History* is how long the product had been listed. The
share of demand says how much of all test sales the segment represents.

| Segment (its share of demand) | XGBoost | Seasonal mean |
|--------------------------------------------------|-------------------------|-------------------------|
| top-10% sellers (53%) / bottom-10% (1%) | 16.9% / 33.2% | 27.2% / 39.1% |
| steady series, CV $<0.3$ / volatile, CV $>1.2$ | 11.5% / 38.4% | 15.2% / 69.8% |
| no discount / discount above 30% (7%) | 19.5% / 30.3% | 27.5% / 63.3% |
| normal day / shops closed | 19.3% / 35.9% | 29.1% / 49.6% |
| history over 1 year / 4–13 weeks | 19.2% / 41.4% | 29.0% / 54.0% |
| Bakery / Fruit and vegetables | 15.2% / 23.5% | 17.6% / 38.8% |

**Demand clusters (K-means).** *K-means* is a clustering method (unsupervised: it groups items without using any
target): it places K centres and repeatedly assigns every item to its nearest centre and moves each centre to the
mean of its items. *k-means++* is a smart way of choosing the starting centres far apart from each other. The 338
series were clustered by their *demand profile* before the test window: log sales level, CV, share of days with zero
sales, how often the product is discounted, share of days it is listed, and the *weekly shape* (average sales on each
weekday relative to the week). K was chosen with the *elbow method*: the *within-cluster sum of squares* (total
squared distance of items to their centre) always falls as K grows, and the chosen K is the one after which it stops
falling quickly; this gives **K = 2**. Cluster 1 (253 series, 83% of demand) is steady (CV 0.61); cluster 2 (85
series) is more volatile (CV 0.84), has more zero-sale days and a much stronger weekly swing (Friday 1.29$\times$,
Sunday 0.66$\times$ the weekly average). XGBoost's WAPE is **18.8%** on cluster 1 and **26.4%** on cluster 2.

![K-means on the series' demand profiles: elbow of the within-cluster sum of squares (left), the clusters drawn on their first two principal components (middle), and the test WAPE per cluster (right).](../results/figures/errors/er_07_kmeans_clusters.png){width=100%}

**A small tree on the errors.** A depth-3 decision tree was fitted to predict XGBoost's *relative error*
($|y-\hat y|$ divided by the series' scale) from ten simple traits of the row (discount, price change versus 14
days earlier, the series' sales level, CV and history, availability, holiday, upcoming closure, weekday, category);
its splits show automatically which situations are hardest: a **price cut of more than a third compared with 14 days
earlier** (mean relative error 1.47, i.e. the error is about 1.5 times the product's usual daily sales) and a
**discount above 17%** (0.67), against 0.11–0.20 on ordinary days.

**Interpretation.** (A *residual* is the error $y-\hat y$ of one prediction.)

1. **Promotions and sudden price changes are the main source of error.** The model knows a promotion is planned, but
   the size of the lift varies a lot between products, and deep promotions are under-predicted (bias $-22$% for
   discounts above 30%).
2. **Volatile, slow-selling and new products are hard, but carry little demand.** Their relative errors are two to
   three times higher, yet they move the total WAPE little. Errors are concentrated: the top 10% of series cause 47%
   of all absolute error, so improving a few large products matters most.
3. **Shop closures and holidays remain hard** (36% and 27% WAPE): they are rare in the training data, so the models
   have few examples to learn from.
4. **The models make similar errors.** The residuals of XGBoost and Gradient Boosting have a correlation of 0.94, and
   those of the linear models 0.92–0.98 with each other; averaging the predictions of all trained models gives 21.0%
   WAPE, no better than the best single model (averaging only helps when models make *different* errors). The
   remaining error is mostly noise and censored demand, not the weakness of one algorithm.
5. **Stock-out days are not harder in WAPE** (20.1% in both cases), but the forecasts are more biased there ($-8.1$%
   vs $-3.9$%): observed sales are censored on those days (capped by the stock), so part of the "error" is demand
   that was never recorded.
6. **Every segment improves over the baseline**, and the improvement is largest exactly where the baseline is blind:
   deep promotions (63.3% $\to$ 30.3%) and volatile series (69.8% $\to$ 38.4%).

*Code: `analyses/error_analysis.py`; results in `results/errors_*.csv` and `results/kmeans_*.csv`.*

# The user interface

A Streamlit app (Streamlit is a Python library for interactive web pages; started with `streamlit run app/app.py`)
is connected to the pipeline: it reads the protocol, the analyses and the saved predictions, and **loads the trained
models to predict live**. Its eight pages show the results and protocol, a data explorer, a test-window *backtest* of
any series (the forecasts the models made for the test days, next to what actually happened) with adjustable costs
$c_u$ and $c_o$ (the safety margin is re-fitted live on validation), the model benchmark, a **what-if simulator**
(change a planned price, discount or holiday and the model re-predicts), the **stocking plan for the next 14 days**,
the three analyses, and the rules of the protocol. Four pages (data explorer, forecast & stock, what-if simulator, next-14-days plan) take their input either one at a time or in **batch**, as an uploaded CSV file with a downloadable template: invalid rows are reported and skipped, and every result can be downloaded as a CSV file. Section 14 describes every page and its controls.

![The forecast & stock page: actual sales (black), forecasts of two models, and the stock decision $q$ (dashed) for one series, with the chosen costs and policy.](figures/ui_forecast_stock_report.png){width=88%}

*Code: `app/app.py`.*

# Conclusions and limitations

**Conclusions.**

1. A pipeline that provably respects the 14-day rule produces useful decisions: the best models forecast with a test
   WAPE of about 20%, a third better than a seasonal baseline.
2. Gradient boosting wins because adding trees one after another reduces model bias and captures interactions;
   bagging (Random Forest) reduces variance but helps less; regularisation and PCA make linear models usable but
   cannot model interactions.
3. The absolute loss suits a WAPE objective, and a scaled target (sales relative to the usual level) lets one global
   model serve small and large products.
4. Turning forecasts into stock needs a cost-aware rule: a 13% safety margin chosen on validation lowers the stocking
   cost by 7% at a 2:1 cost ratio, and the larger the shortage cost, the larger the gain.
5. The accuracy comes mostly from planned promotions plus recent sales levels, and promotions and price cuts are also
   where most of the remaining error is.

**Limitations.** (i) Sales on stock-out days are censored demand, so the models learn sales, not true demand.
(ii) The NSC cost ratio is assumed, since the problem statement does not define NSC; five ratios are therefore
reported. (iii) There is a single 140-day test window, so the result reflects one period of the year. (iv) Results are
for a stratified subset of 436 series, chosen for compute reasons. (v) Trees cannot *extrapolate*: they never predict
beyond the sales levels seen in training. (vi) The 14-day plan assumes current prices continue and no new promotions
are planned.

**Future work.** *Elastic net* (L1 and L2 penalties together, combining LASSO's feature selection with Ridge's
stability), *Gaussian-mixture* clustering of demand profiles (soft clusters, where each series belongs to each
cluster with a probability), and different cost ratios per category (for example a higher leftover cost for
perishables).

# Code map

Every experiment can be rerun with `bash run_all.sh` (random seeds are fixed, so the results repeat exactly).

| File | What it does |
|----------------------------------------|------------------------------------------------------------|
| `src/data.py` | downloads the dataset, flattens it to one row per series-day, checks and cleans it, draws the subset |
| `src/protocol.py` | $D$, $n_{test}$, the three windows, the evaluated rows and the excluded series |
| `src/features.py`, `src/audit.py` | the 117 features under the 14-day rule; the column audit |
| `tests/test_leakage.py` | Experiment 1, the leakage proof (with `tests/test_metrics.py`, `tests/test_models_smoke.py`) |
| `src/eda.py` | the exploratory analysis and its figures |
| `src/target_experiment.py` | Experiment 2, target and loss |
| `src/models.py`, `src/tune.py` | Experiment 3, the eleven models and their tuning on validation |
| `src/final.py`, `src/policies.py`, `src/metrics.py` | refit, the single test run, WAPE and NSC, the safety margin (Experiment 4), the decision files |
| `analyses/ablation.py` | Experiment 5 (Analysis A); `analyses/merge_ablation.py` merges ablation rows computed on a second machine into `results/ablation.csv` |
| `analyses/efficiency.py` | Experiment 6 (Analysis C) |
| `analyses/error_analysis.py` | Experiment 7 (Analysis E) |
| `analyses/figures.py` | all result figures |
| `app/app.py` | the user interface |
| `notebooks/` | three executed notebooks: EDA, benchmark, analyses |
| `report/build_report.py` | builds this report (LaTeX PDF) from `report/report.md` |
| `results/`, `models/final/` | every number and figure; the trained models |

# How to run the project

Everything in this report is already computed and saved (`data/`, `models/`, `results/`), so **nothing has to be
rerun** to use the app or read the results. This section lists everything needed to set up, run, check and rebuild
the project.

## Requirements

| Item | Details |
|------------------------|------------------------------------------------------------------|
| operating system | Linux, or Windows with WSL (Windows Subsystem for Linux, a Linux terminal inside Windows, e.g. Ubuntu) |
| Python | 3.10, in a *virtual environment* (an isolated folder of Python packages; the commands below use `~/.venvs/rohlik-stock`) |
| packages | listed with exact versions in `requirements.txt` (pandas, numpy, pyarrow, scikit-learn, xgboost, matplotlib, plotly, streamlit, pytest, nbconvert, python-pptx, pypandoc, playwright, …) |
| hardware | about 8 GB of RAM and a multi-core CPU; an NVIDIA GPU is optional and only speeds up XGBoost tuning |
| disk | about 750 MB: `data/` 495 MB, `models/` 200 MB, `results/` 49 MB |
| internet | only for the first download of the dataset (step 1 of the full run) and of LaTeX packages |
| LaTeX engine | only to rebuild this PDF: Tectonic, xelatex, lualatex or pdflatex, or Overleaf |
| Chromium browser | only for automatic UI screenshots; installed by `playwright install chromium` |

## One-time setup

```bash
# get the project (or copy the project folder) and go into it
git clone https://github.com/Rohithmanne13/ML_Project
cd ML_Project
# create the virtual environment
python3 -m venv ~/.venvs/rohlik-stock
# activate it (needed in every new terminal)
source ~/.venvs/rohlik-stock/bin/activate
# install the packages
pip install -r requirements.txt
# optional: browser for the UI screenshots
playwright install chromium
```

All commands below are run **from the project folder with the environment activated**. On another computer, the
whole project folder is copied, including `data/`, `models/` and `results/`.

## Folder layout

| Folder | Contents |
|------------------|------------------------------------------------------------------|
| `src/` | the pipeline: data, protocol, features, models, tuning, final test run, metrics, stocking policy |
| `analyses/` | Analyses A (ablation), C (efficiency), E (errors) and all result figures |
| `tests/` | automated checks: metrics, model smoke tests, the 14-day leakage proof |
| `app/` | the Streamlit user interface (`app.py`) and its screenshot script |
| `data/` | `raw/` the downloaded dataset; `processed/` the daily table and the feature tables (one per lead time $h$) |
| `models/final/` | the 11 trained final models (`.joblib`) with their settings (`.json`) |
| `results/` | every number (CSV / JSON), the predictions (parquet), the decision files and `figures/` |
| `notebooks/` | three executed notebooks: EDA, benchmark, analyses |
| `report/` | `report.md` (text), `report.tex` (LaTeX), `report.pdf`, `build_report.py`, UI screenshots |
| `slides/` | the presentation `Stock_Planning_Presentation.pptx` and its builder |

## Running the user interface

```bash
streamlit run app/app.py
```

The app is then opened at the address it prints (normally `http://localhost:8501`) in a browser and stopped with
Ctrl+C in the terminal. If the port is busy, `--server.port 8502` selects another one. The app reads the saved
results and models; nothing is retrained. Its eight pages (left sidebar):

| Page | What it shows | Controls |
|----------------------|--------------------------------------------------|------------------------------------------|
| **Overview** | headline numbers (best model's test WAPE and NSC vs the baseline), the hold-out protocol, a diagram of the pipeline, test WAPE of all models with confidence intervals | — |
| **Data explorer** | for one series: status, listed days, sales, price and discount over time with the validation and test windows shaded; tabs with the EDA figures, the column audit, the catalogue of the 117 features and the cleaning log | warehouse, category, product; or batch: a CSV of series ids → a summary of every series and their daily history (CSV) |
| **Forecast & stock** | the test-window backtest: actual sales, forecasts of up to 4 models, the stock $q$; WAPE, bias, NSC and fill rate for this series and for all evaluated series | series; models shown; model used for $q$; costs $c_u$, $c_o$; policy P0 ($q=\hat y$), P1 (one safety margin) or P1s (margin per category). The margin is re-fitted live on validation for the chosen costs; or batch: a CSV of series ids → WAPE, bias, NSC, fill rate per series and all their test-window forecasts and stock (CSV) |
| **Model benchmark** | the full results table, validation vs test WAPE, NSC for every cost ratio, every configuration tried in tuning | — |
| **What-if simulator** | a live prediction by a saved model for one series and day (test window or the 14 days after the data ends), the forecast before and after the change, the resulting stock, and curves of predicted demand against price and discount | model, day, price change (%), discount (%), discount type, public holiday on day $t$, shops closed on day $t+1$, costs; or batch: a CSV with one scenario per row (series id, date, optional changes) → original and what-if forecast and stock for every row (CSV) |
| **Next-14-days plan** | the stocking plan for 2024-06-03 to 2024-06-16 (the days that can be decided at the end of the data), per warehouse, as a chart and a table; downloadable as CSV | warehouse, category, model, policy, costs; or batch: a CSV of series ids → the plan for exactly those series |
| **Analyses A · C · E** | tabs with the ablation results, the efficiency results and the error analysis (WAPE per segment, K-means clusters) | segment and models in the error tab |
| **Methods & rules** | the 14-day rule, the protocol, the metric definitions, the leakage-test output and the column audit | — |

**Batch input files.** On each of the four pages, choose *Batch (upload a CSV file)* above the controls. Every file
needs a column `id` (the series id shown in every series label, e.g. *Roll_11 @ Brno_1 (id 1032)*); the what-if file
also needs `date` (YYYY-MM-DD, a day of the test window or of the 14 days after the data ends) and may contain
`price_change_pct` ($-50$ to 50), `discount_pct` (0 to 70), `discount_type` (0 to 6), `holiday` and
`closed_next_day` (1/0) — an empty cell keeps the original plan, the same ranges as the single-input sliders. At most
5,000 rows per file; a template with real examples can be downloaded on each page. Rows with an unknown id, a series
without data in the requested window, a wrong date or an out-of-range value are listed with the reason and skipped.

## Quick checks

```bash
# metric definitions + every model trains and predicts: prints "7 passed"
python -m pytest tests -q
# the 14-day-rule proof: no feature changes up to cutoff + 14
python -m tests.test_leakage
```

## Rerunning the whole project

```bash
bash run_all.sh
# or, without activating the environment:
PY=~/.venvs/rohlik-stock/bin/python bash run_all.sh
```

The script runs the following steps in order; each step can also be run on its own with the command shown.

| Step | Command | What it produces |
|----|---------------------------------------------|--------------------------------------------------|
| 1 | `python -m src.data` | downloads the dataset, builds the daily table, cleaning log, draws the 436-series subset |
| 2 | `python -m src.protocol` | $D$, $n_{test}$, the three windows, evaluated rows, excluded series (`results/protocol.json`) |
| 3 | `python -m src.features` | the 117 features under the 14-day rule (`data/processed/features_h14.parquet`) |
| 4 | `python -m src.audit` | the column audit and the feature catalogue |
| 5 | `python -m pytest tests -q`; `python -m tests.test_leakage` | the tests and the leakage proof (`results/leakage_test.json`) |
| 6 | `python -m src.eda` | EDA figures and summary |
| 7 | `python -m src.target_experiment` | Experiment 2 (`results/target_experiment.json`) |
| 8 | `python -m src.tune` | tuning of all models on validation (`results/tuning_results.csv`, `best_configs.json`) |
| 9 | `python -m src.final` | refit on development data, **the single test run**, test metrics, stocking decisions, 14-day plan, saved models |
| 10 | `python -m analyses.ablation`, `python -m analyses.efficiency`, `python -m analyses.error_analysis` | Analyses A, C, E (the ablation also builds the feature tables for the other lead times $h$ = 1, 7, 21, 28) |
| 11 | `python -m analyses.figures` | all result figures (`results/figures/`) |
| 12 | `python -m src.build_app_data` | the small data bundle the app reads (`results/app/`) |
| 13 | `python app/screenshot_ui.py` | opens every app page in a hidden browser, fails on any error, saves screenshots |
| 14 | `python notebooks/make_notebooks.py` | builds and executes the three notebooks |
| 15 | `python report/build_report.py`, `python slides/build_slides.py` | this report (`.tex` and `.pdf`) and the slides |

**The test window can be used only once.** Step 9 writes `results/test_run_log.json`, and from then on it refuses to
run again, so the test set can never be used to make a choice. `run_all.sh` therefore stops at step 9 on a project
that has already been run. A deliberate repeat of the test run (with unchanged model choices) is done with
`python -m src.final --allow-rerun "<reason>"`; every rerun is recorded in the log. Only the test metrics are
recomputed from the saved predictions with `python -m src.final --evaluate-only`.

**Useful settings** (environment variables, written before the command, e.g. `ROHLIK_N_JOBS=4 python -m src.tune`):
`ROHLIK_N_JOBS` = number of CPU threads to use (default: all); `ROHLIK_XGB_DEVICE=cpu` forces XGBoost onto the CPU
even when a GPU is present. `python -m src.tune --retune <model name>` re-tunes a single model.

## Rebuilding the report and slides

After editing `report/report.md`, `python report/build_report.py` converts the text to `report/report.tex` with
pandoc and compiles `report/report.pdf` with the first LaTeX engine it finds. Without a LaTeX engine,
`report/report.tex` can be compiled on Overleaf together with the `results/figures/` and `report/figures/` folders,
keeping the same folder structure. The slides are rebuilt with `python slides/build_slides.py`.

## Troubleshooting

| Problem | Solution |
|----------------------------------------|------------------------------------------------------------|
| `ModuleNotFoundError` (e.g. `No module named 'src'`) | run from the project folder with the environment activated |
| `Test window already used` | intended protection, see above; `--allow-rerun "<reason>"` only on purpose |
| the app says results are missing | run steps 9–12 (or copy the `results/` and `models/` folders) |
| the address is already in use | `streamlit run app/app.py --server.port 8502` |
| a process is killed / out of memory | fewer threads, e.g. `ROHLIK_N_JOBS=4`, and other programs closed |
| XGBoost reports a CUDA (GPU) error | `ROHLIK_XGB_DEVICE=cpu` |
| `no LaTeX engine found` | install Tectonic, or compile `report/report.tex` on Overleaf |
