# %% [markdown]
# # Retail Demand Forecasting: Classic Models vs a Foundation Model
# **Author:** Data Science @ Georgia Tech
#
# **Level:** Intermediate · **Time:** about 3 hours · **Runs on:** any laptop (CPU is fine) or free Colab; a GPU is optional
#
# **Dataset:** [M5 Forecasting](https://www.kaggle.com/competitions/m5-forecasting-accuracy), a Kaggle competition built on Walmart sales:
# daily unit sales of 3,049 products in 10 stores across California, Texas and Wisconsin, which makes 30,490 series.
# We read the copy in [autogluon/chronos_datasets](https://huggingface.co/datasets/autogluon/chronos_datasets) (config `m5`).
#
# Every store has to decide how much of each product to order for the coming weeks. Order too little and shelves
# run empty; order too much and stock sits around. In this project you forecast the next four weeks of sales for a
# random sample of products and compare three kinds of forecaster:
#
# - **Seasonal naive**: "next Tuesday will look like last Tuesday". It is the simple baseline every other model has to beat.
# - **Classical statistical models** from [statsforecast](https://github.com/Nixtla/statsforecast): exponential smoothing (AutoETS)
#   and Croston's method, which was designed for products that sell only now and then.
# - **[Chronos-3](https://github.com/amazon-science/chronos-forecasting)**, a pretrained time-series *foundation model* from Amazon. You will use it
#   zero-shot: it is not trained or tuned on these stores at all.
#
# You will load and reshape the data with [Polars](https://pola.rs), score every model on the same four weeks, and
# find out where a foundation model helps and where it does not.
#
# **You will practice:** list columns and long-format time series in Polars, time-based train/test splits, exploring
# intermittent demand, classical forecasting models, zero-shot forecasting with a pretrained model, forecast metrics that
# survive zeros (MASE, WAPE and RMSSE), and prediction intervals.
#
# The first run downloads about 80 MB of data and a 100 MB model, so give it a few minutes.
# Each exercise has an empty cell for your code. Try it yourself first, then open the solution toggle below it.

# %%
# Setup: libraries and the settings used throughout.
import datetime as dt

import plotly.express as px
import plotly.graph_objects as go
import polars as pl

N_SERIES = 300  # smoke: N_SERIES = 40
H = 28          # forecast horizon in days: four weeks, as in the M5 competition
HISTORY = 730   # days of training history each model gets (about two years)
SEED = 42

# %% [markdown]
# ## 1. Load the data
#
# The file is one Parquet file on the Hugging Face Hub. `hf_hub_download` from the `huggingface_hub` package downloads it
# once and keeps a copy on disk, so the next run is instant.
#
# Download `m5/train-00000-of-00001.parquet` from the dataset repo `autogluon/chronos_datasets`
# (pass `repo_type="dataset"`), read it with Polars into a DataFrame named `raw`, and look at its shape.

# %% [exercise] Download and read the file
from huggingface_hub import hf_hub_download

path = hf_hub_download("autogluon/chronos_datasets", "m5/train-00000-of-00001.parquet", repo_type="dataset")
raw = pl.read_parquet(path)
raw.shape

# %% [markdown]
# ## 2. One row per series
#
# The dataset does not store one row per day. It stores one row per *series* (a product in a store), and the sales
# live in list columns: `timestamp` holds all the dates of a series and `target` all its daily unit sales.
#
# Show the first 3 rows without the two list columns, then answer three questions about the lists:
# how many days does each series have (describe the list lengths), what is the earliest first date, and on which dates do the series end?
#
# Hint: `pl.col("target").list.len()` is the length of each list. `list.first()` and `list.last()` pick one element.

# %% [exercise] Look inside the list columns
display(raw.select(pl.exclude("timestamp", "target")).head(3))
display(raw.select(pl.col("target").list.len().alias("days")).describe())
raw.select(
    pl.col("timestamp").list.first().min().alias("earliest_start"),
    pl.col("timestamp").list.last().unique().alias("end_dates"),
)

# %% [markdown]
# The `id` column names the product and the store (`FOODS_1_001_CA_1` is item 001 of department `FOODS_1` in store `CA_1`).
# The series have different lengths but they all end on the same day, so a product that arrived late simply has a shorter history.
#
# ## 3. Sample series and reshape to long format
#
# Forecasting libraries want **long format**: one row per series and day, with three columns:
# `unique_id` (which series), `ds` (the date) and `y` (the value). You get there by *exploding* the list columns.
#
# Draw `N_SERIES` random rows from `raw` (use `seed=SEED`, so everyone gets the same sample), then build `long` with the
# columns `unique_id` (the old `id`), `ds` and `y`. Cast `y` to `Float64`, since the libraries below expect it, and sort by `unique_id` and `ds`.
#
# Hint: `DataFrame.explode("a", "b")` explodes several list columns of equal length together.

# %% [exercise] Sample series and explode them
sample = raw.sample(N_SERIES, seed=SEED)

long = (
    sample.select(pl.col("id").alias("unique_id"), pl.col("timestamp").alias("ds"), pl.col("target").alias("y"))
    .explode("ds", "y")
    .with_columns(pl.col("y").cast(pl.Float64))
    .sort("unique_id", "ds")
)
print(long.shape)
long.head()

# %% [markdown]
# ## 4. Hold out the last four weeks
#
# To judge a forecast honestly, you hide the last `H` days, forecast them, and compare. Always cut **by time**, never by
# random rows: a shuffled split would let a model peek at days that come after the days it predicts.
#
# Build three things:
# - `cutoff`: the last training day, which is `H` days before the final date in `long`.
# - `train`: rows up to the cutoff, and at most `HISTORY` days back from it. Older sales usually matter less for a four-week
#   forecast, and a shorter history keeps every model fast.
# - `test`: the `H` days after the cutoff.
#
# Check that every series has exactly `H` test days.

# %% [exercise] Split by time
cutoff = long["ds"].max() - dt.timedelta(days=H)
train = long.filter((pl.col("ds") <= cutoff) & (pl.col("ds") > cutoff - dt.timedelta(days=HISTORY)))
test = long.filter(pl.col("ds") > cutoff)
print("last training day:", cutoff.date())
print("test days per series:", test.group_by("unique_id").len()["len"].unique().to_list())
print("train rows:", train.height, "| test rows:", test.height)

# %% [markdown]
# From here on we only look at `train`. Peeking at the test weeks while you explore is a quiet way to cheat.
#
# ## 5. Explore the training data
#
# **Intermittent demand.** A product does not sell every day, so many days have `y = 0`. How common is that?
#
# For each series compute the share of its training days with zero sales (`zero_share`) and its mean sales (`mean_y`).
# Then label each series: `smooth` if `zero_share` is below 0.3, `intermittent` if it is 0.6 or more, and `mixed` in between
# (these cut-offs are rough rules of thumb, not a standard). Call the result `per_series`, count the series in each
# label, and plot the histogram of `zero_share`.

# %% [exercise] How many zero days?
per_series = (
    train.group_by("unique_id")
    .agg((pl.col("y") == 0).mean().alias("zero_share"), pl.col("y").mean().alias("mean_y"))
    .with_columns(
        pl.when(pl.col("zero_share") < 0.3).then(pl.lit("smooth"))
        .when(pl.col("zero_share") < 0.6).then(pl.lit("mixed"))
        .otherwise(pl.lit("intermittent"))
        .alias("kind")
    )
)
print(f"share of zero-sales days overall: {train.select((pl.col('y') == 0).mean()).item():.1%}")
display(per_series.group_by("kind").len().sort("len"))
fig = px.histogram(per_series, x="zero_share", nbins=40, title="Share of days with zero sales, per series")
fig.show()

# %% [markdown]
# **Weekly seasonality.** Shops are busier on some weekdays. To compare series that sell very different amounts, divide each
# series by its own mean first (1.0 then means "an average day"), and average these ratios by weekday over all series.
#
# Hint: `pl.col("y") / pl.col("y").mean().over("unique_id")`, and `pl.col("ds").dt.weekday()` gives 1 for Monday up to 7 for Sunday.
# Use `.fill_nan(None)` on the ratio, so a series that never sold anything cannot spoil the average.

# %% [exercise] Average sales by weekday
weekly = (
    train.with_columns((pl.col("y") / pl.col("y").mean().over("unique_id")).fill_nan(None).alias("relative"))
    .group_by(pl.col("ds").dt.weekday().alias("weekday"))
    .agg(pl.col("relative").mean())
    .sort("weekday")
    .with_columns(pl.Series("day", ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]))
)
display(weekly.select("day", "relative"))
fig = px.bar(weekly, x="day", y="relative", title="Sales relative to a series' own mean, by weekday")
fig.update_yaxes(rangemode="tozero")
fig.show()

# %% [markdown]
# A weekly pattern is something **seasonal naive** copies and **ETS** can learn, so both can use it. Croston's method ignores it.
#
# **Four example series.** Averages hide the picture. Pick four series along the zero-share scale: sort `per_series`
# by `zero_share` and take the series at the 5%, 40%, 70% and 95% positions of that ordering. Store their ids in the list `picks`,
# and plot the last 90 training days of each in its own row of one figure.
#
# Hint: `px.line(..., facet_row="unique_id")`, then `fig.update_yaxes(matches=None)` lets every row use its own y-scale.

# %% [exercise] Four series from smooth to sparse
ranked = per_series.sort("zero_share")
picks = [ranked["unique_id"][int(q * (ranked.height - 1))] for q in (0.05, 0.4, 0.7, 0.95)]
recent = train.filter(pl.col("unique_id").is_in(picks) & (pl.col("ds") > cutoff - dt.timedelta(days=90)))
fig = px.line(recent, x="ds", y="y", facet_row="unique_id", category_orders={"unique_id": picks},
              title="Last 90 training days", height=650)
fig.update_yaxes(matches=None)
fig.show()

# %% [markdown]
# Compare the rows from top to bottom. How does the weekly wave change as the zeros take over? What would a sensible forecast
# look like for the bottom series: a wave, a flat line, or a spike?
#
# ## 6. Classical baselines
#
# [statsforecast](https://github.com/Nixtla/statsforecast) fits a model per series, quickly, and reads Polars DataFrames directly.
# It expects the columns `unique_id`, `ds` and `y`, which is why we reshaped. We use three models:
#
# - `SeasonalNaive(season_length=7)`: repeat the last 7 days. Our yardstick for "is this worth the effort?".
# - `AutoETS(season_length=7)`: exponential smoothing. It tries a family of level, trend and seasonal combinations per series
#   and keeps the best one.
# - `CrostonSBA()`: Croston's method for intermittent demand (SBA is a bias-corrected version). It smooths the *size* of a sale and the
#   *gap* between sales separately, then divides one by the other. It has no weekly pattern.
#
# Create a `StatsForecast` object with the first two models and `freq="1d"`, then call `.forecast(df=train, h=H, level=[80])`.
# The `level` argument also asks for an 80% prediction interval. `CrostonSBA` cannot give one without extra setup, so forecast it with
# a second object and no `level`, then join the two results on `unique_id` and `ds`. Keep the result as `stat_fc`.
#
# The first call can take a few minutes while the library compiles its code.

# %% [exercise] Fit the classical models
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, CrostonSBA, SeasonalNaive

with_intervals = StatsForecast(models=[SeasonalNaive(season_length=7), AutoETS(season_length=7)], freq="1d")
croston = StatsForecast(models=[CrostonSBA()], freq="1d")
stat_fc = with_intervals.forecast(df=train, h=H, level=[80]).join(
    croston.forecast(df=train, h=H), on=["unique_id", "ds"]
)
stat_fc.head()

# %% [markdown]
# ## 7. Chronos, zero-shot
#
# Chronos-3 is a transformer pretrained on a huge collection of time series. You hand it the history of a series and it
# returns forecasts for the next steps as **quantiles**: "10% chance sales are below this, 50% below that, 90% below this".
# Nothing is fitted to our data, which is what *zero-shot* means.
#
# Is that fair on M5? The M5 competition does not appear in the list of training sources that Amazon publishes for the model
# (`TRAINING_DATA.md` in the [model repo](https://huggingface.co/amazon/chronos-3-mini)), though other retail data does. Read the list yourself
# when you judge the result.
#
# We use `amazon/chronos-3-mini`, the 46M-parameter size: small enough to forecast hundreds of series on a CPU. Chronos-3 also comes in
# `tiny` (even smaller) and in `small`, `base` and `large` (more accurate, slower; the model cards recommend a GPU for `base` and `large`).
# The package still supports the older Chronos-2 as well.
#
# 1. Load the pipeline with `Chronos3Pipeline.from_pretrained(...)`. Pass `device_map="cuda"` when a GPU is there and `"cpu"` otherwise.
# 2. Call `pipeline.predict_df(...)` on the training data. Chronos reads pandas, so this is one of the few places where we convert
#    with `train.to_pandas()`. Tell it the column names (`id_column`, `timestamp_column`, `target`), the `prediction_length`
#    and `quantile_levels=[0.1, 0.5, 0.9]`, and set `cross_learning=False`.
# 3. Convert the answer back with `pl.from_pandas` and keep it as `chronos_raw`.
#
# `cross_learning=False` makes Chronos forecast every series on its own, just like the classical models do. The default lets
# the series of a batch share information, which can help, but then a forecast depends on which other series happen to be in the batch.
# You can try the default in "Go further".

# %% [exercise] Forecast with Chronos-3
import torch
from chronos import Chronos3Pipeline

device = "cuda" if torch.cuda.is_available() else "cpu"
pipeline = Chronos3Pipeline.from_pretrained("amazon/chronos-3-mini", device_map=device)
chronos_raw = pl.from_pandas(
    pipeline.predict_df(
        train.to_pandas(),
        prediction_length=H,
        quantile_levels=[0.1, 0.5, 0.9],
        id_column="unique_id",
        timestamp_column="ds",
        target="y",
        cross_learning=False,
    )
)
chronos_raw.head()

# %% [markdown]
# ## 8. All forecasts in one table
#
# Now line everything up with the real values. Build `fc`: the test rows (`unique_id`, `ds`, `y`) with one forecast column per model:
#
# - `SeasonalNaive`, `AutoETS`, `CrostonSBA` from `stat_fc` (already named like that), and their `-lo-80` and `-hi-80` interval columns where they exist.
# - `Chronos3` (the 0.5 quantile, which is the median), `Chronos3-lo-80` (the 0.1 quantile) and `Chronos3-hi-80` (the 0.9 quantile). Those two
#   quantiles leave 10% of the probability on each side, so together they bound an 80% interval.
#
# Sales cannot be negative, but a model can still predict below zero. Clip every forecast column at 0. Also cast Chronos' dates to
# milliseconds so they match the other tables, and check that no test row got lost or left empty in the joins.
#
# Keep two names for later: `MODELS`, the list of the four point-forecast columns, and `INTERVALS`, a dict that maps a model name to its
# (low, high) interval column names.

# %% [exercise] Join the forecasts to the actuals
chronos_fc = chronos_raw.select(
    "unique_id",
    pl.col("ds").cast(pl.Datetime("ms")),
    pl.col("0.5").cast(pl.Float64).alias("Chronos3"),
    pl.col("0.1").cast(pl.Float64).alias("Chronos3-lo-80"),
    pl.col("0.9").cast(pl.Float64).alias("Chronos3-hi-80"),
)
MODELS = ["SeasonalNaive", "AutoETS", "CrostonSBA", "Chronos3"]
INTERVALS = {m: (f"{m}-lo-80", f"{m}-hi-80") for m in ["SeasonalNaive", "AutoETS", "Chronos3"]}
forecast_cols = MODELS + [c for pair in INTERVALS.values() for c in pair]

fc = (
    test.join(stat_fc, on=["unique_id", "ds"], how="left")
    .join(chronos_fc, on=["unique_id", "ds"], how="left")
    .with_columns(pl.col(forecast_cols).clip(lower_bound=0))
)
assert fc.height == test.height and fc.null_count().sum_horizontal().item() == 0
fc.head()

# %% [markdown]
# ## 9. How to score a forecast
#
# **Why not MAPE?** The usual percentage error divides each miss by the actual value, `|y - ŷ| / |y|`. Many days here have
# `y = 0`, so the division is by zero. Run the cell to see what happens.

# %%
print(f"share of test days with zero sales: {fc.select((pl.col('y') == 0).mean()).item():.1%}")
fc.select([((pl.col("y") - pl.col(m)).abs() / pl.col("y").abs()).mean().alias(m) for m in MODELS])

# %% [markdown]
# A single day with `y = 0` makes the average `inf` or `NaN`, and dropping those days would throw away a large part of the data.
#
# Three measures work fine on zeros. The first two use the absolute error, the third the squared error.
#
# - **MASE** (mean absolute scaled error): the model's mean absolute error on a series, divided by that series' *scale*, the mean absolute
#   error that "same weekday last week" makes on its **training** data (`mean |y_t - y_(t-7)|`). A MASE of 1 means the model misses by as
#   much, on average, as seasonal naive does on the training data. Average it over the series, so every product counts the same.
# - **WAPE** (weighted absolute percentage error): the total absolute error of all forecasts divided by the total actual sales.
#   A WAPE of 0.8 means the errors add up to 80% of the units sold, and a poor forecast can go above 1. Busy products weigh more,
#   which is also how a store's stock bill works.
# - **RMSSE** (root mean squared scaled error): like MASE, but with squared errors, scaled by the training error of "same as yesterday"
#   (`mean (y_t - y_(t-1))²`). The M5 competition ranked entries with this family of scores.
#
# A series whose scale is 0 (it never changed) has no MASE or RMSSE, so skip those series.
#
# The error type is not a detail. Absolute error is smallest for the *median* of the possible outcomes, squared error for the *mean*.
# For a product that sells on 70% of days the median is positive, and for one that sells on 20% of days it is 0, while the mean is
# always a small positive number. ETS and Croston forecast a mean. The point forecast of Chronos here is its median (the 0.5 quantile).
# So compare the three columns and check whether the ranking changes with the metric.
#
# Build the table `errors` with one row per model, series and test day (hint: `fc.unpivot(index=[...], on=MODELS, variable_name="model", value_name="y_hat")`)
# with the column `err` (`y - y_hat`) and the two training scales joined on. Then compute `series_scores` (MASE and RMSSE per model and series)
# and a `scores` table with the mean MASE, the mean RMSSE and the WAPE of each model, sorted by MASE.
#
# Hint: the scales are `pl.col("y").diff(7).abs().mean()` and `pl.col("y").diff(1).pow(2).mean()`, per series in `train`.

# %% [exercise] MASE, WAPE and RMSSE
scale = train.group_by("unique_id").agg(
    pl.col("y").diff(7).abs().mean().alias("mae_scale"),
    pl.col("y").diff(1).pow(2).mean().alias("mse_scale"),
)
print("series with a zero scale, skipped:", scale.filter((pl.col("mae_scale") == 0) | (pl.col("mse_scale") == 0)).height)

errors = (
    fc.unpivot(index=["unique_id", "ds", "y"], on=MODELS, variable_name="model", value_name="y_hat")
    .with_columns((pl.col("y") - pl.col("y_hat")).alias("err"))
    .join(scale, on="unique_id")
)
series_scores = (
    errors.filter((pl.col("mae_scale") > 0) & (pl.col("mse_scale") > 0))
    .group_by("model", "unique_id")
    .agg(
        (pl.col("err").abs().mean() / pl.col("mae_scale").first()).alias("mase"),
        (pl.col("err").pow(2).mean() / pl.col("mse_scale").first()).sqrt().alias("rmsse"),
    )
)
scores = (
    series_scores.group_by("model").agg(pl.col("mase").mean(), pl.col("rmsse").mean())
    .join(errors.group_by("model").agg((pl.col("err").abs().sum() / pl.col("y").sum()).alias("wape")), on="model")
    .sort("mase")
)
scores

# %% [markdown]
# ## 10. Who wins where?
#
# One average hides a lot. You labelled each series `smooth`, `mixed` or `intermittent` in section 5. Join `per_series` to
# `series_scores` and show the mean MASE of every model for each label, as a table with one row per label and one column per model,
# plus the number of series behind each row.
#
# Hint: `df.pivot(on="model", index="kind", values="mase")`, and a second `group_by("kind")` for the counts.

# %% [exercise] MASE by kind of series
by_kind = series_scores.join(per_series.select("unique_id", "kind"), on="unique_id")
(
    by_kind.pivot(on="model", index="kind", values="mase", aggregate_function="mean")
    .join(by_kind.group_by("kind").agg(pl.col("unique_id").n_unique().alias("series")), on="kind")
    .sort("series")
)

# %% [markdown]
# ## 11. Are the intervals honest?
#
# A forecast is more useful when it says how sure it is. An 80% prediction interval should contain the real value on about 80%
# of the days. Narrow intervals that miss too often are overconfident, and very wide ones are of little use.
#
# For each model in `INTERVALS`, compute the **coverage** (the share of test rows with `y` between the low and high column) and the
# **mean width** of the interval (high minus low). Show them in one table called `interval_scores`.
#
# `CrostonSBA` has no interval, so it is not in the dict.

# %% [exercise] Coverage and width
interval_scores = pl.concat(
    [
        fc.select(
            pl.lit(model).alias("model"),
            ((pl.col("y") >= pl.col(lo)) & (pl.col("y") <= pl.col(hi))).mean().alias("coverage"),
            (pl.col(hi) - pl.col(lo)).mean().alias("mean_width"),
        )
        for model, (lo, hi) in INTERVALS.items()
    ]
)
interval_scores

# %% [markdown]
# ## 12. Look at the forecasts
#
# Numbers need a picture next to them. Write a function `plot_forecast(uid)` that returns a Plotly figure with, for one series:
#
# - the last 56 training days in grey, and the actual test days in black,
# - the `AutoETS` and `Chronos3` forecasts as lines, each with its 80% interval as a shaded band.
#
# Then draw it for every id in `picks`.
#
# Hint: for a band, add the upper line with `line_width=0`, then the lower line with `fill="tonexty"` and a transparent `fillcolor`.

# %% [exercise] Forecast plots with intervals
def plot_forecast(uid):
    history = train.filter(pl.col("unique_id") == uid).tail(56)
    part = fc.filter(pl.col("unique_id") == uid).sort("ds")
    days = part["ds"].to_list()

    fig = go.Figure()
    fig.add_scatter(x=history["ds"].to_list(), y=history["y"].to_list(), name="history", line_color="lightgray")
    fig.add_scatter(x=days, y=part["y"].to_list(), name="actual", line_color="black")
    for model, color, fill in [("AutoETS", "#1f77b4", "rgba(31,119,180,0.2)"), ("Chronos3", "#d62728", "rgba(214,39,40,0.2)")]:
        lo, hi = INTERVALS[model]
        fig.add_scatter(x=days, y=part[hi].to_list(), line_width=0, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=days, y=part[lo].to_list(), line_width=0, fill="tonexty", fillcolor=fill,
                        name=f"{model} 80% interval", hoverinfo="skip")
        fig.add_scatter(x=days, y=part[model].to_list(), name=model, line_color=color)
    fig.update_layout(title=uid, yaxis_title="units sold", height=380)
    return fig


for uid in picks:
    plot_forecast(uid).show()

# %% [markdown]
# ## 13. When does a foundation model win?
#
# Use your tables to test these rules of thumb. They are common patterns in forecasting benchmarks, not guarantees, and one
# four-week window on a random sample is a thin basis for a verdict.
#
# - **Always compare against seasonal naive.** A fancy model that does not beat "same as last week" is not earning its cost. Find the `SeasonalNaive` row in your tables.
# - **Short or noisy histories** are where a pretrained model tends to help most, since it brings patterns it learned elsewhere.
#   Long, clean series let a classical model learn the same patterns from the series itself. Does the `smooth` row of section 10 agree?
# - **Intermittent demand is hard for everyone.** When most days are zeros (check section 5), the best point forecast depends on the metric
#   (see the median and mean remark in section 9), and a probabilistic forecast says more than a single number.
# - **Cost matters.** ETS and Croston are cheap to run on a laptop. A transformer needs a model download and more compute per
#   forecast, and the gap grows with bigger models. Time the two cells in sections 6 and 7 and decide what a 1% gain is worth.
# - **A foundation model has no idea what your business knows.** Holidays, prices and promotions are invisible to it unless you pass them in as covariates.
#
# Write down in two sentences which model you would ship for this data, and why.
#
# ## 14. Go further
#
# No solutions for these: they are yours to explore.
#
# - Pass `cross_learning=True` (the default) to `predict_df` and compare. What changes when the series share information?
# - Try `amazon/chronos-3-small` and `amazon/chronos-3-base` (a GPU helps for `base`). Does a bigger model pay for itself?
# - Chronos returns quantiles, not a mean. Ask for many quantile levels (0.05, 0.10, ... 0.95), average them into a mean-like forecast, and score
#   it with RMSSE. Does it close the gap to ETS and Croston on that metric?
# - One window is noisy. Repeat the experiment with a rolling origin (cut at several dates) and report the mean and spread of each score.
# - Add `AutoARIMA`, `TSB`, `ADIDA` or `IMAPA` from `statsforecast.models`, which are other classical choices for this kind of data.
# - M5 also ships a calendar, SNAP benefit days and sell prices (see the Kaggle page). Chronos-3's `predict_df` accepts known future
#   covariates through `future_df`. Do prices and holidays improve the forecast?
# - Chronos-3 cannot be fine-tuned yet, but `Chronos2Pipeline` has a `fit` method. Fine-tune Chronos-2 on your training windows and compare it to its zero-shot self.
# - Compute the competition's own metric, WRMSSE, and see how your models would have ranked.
# - Forecast at a higher level of the hierarchy (total by store, or by department) with `group_by`, and compare the errors with the item-level ones.
