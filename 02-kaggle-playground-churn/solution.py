# %% [markdown]
# # Kaggle Playground: Predict Customer Churn
# **Author:** Data Science @ Georgia Tech
#
# **Level:** Intermediate · **Time:** about 4 hours · **Runs on:** free Colab or any laptop, plus a free Kaggle account
#
# **Competition:** [Playground Series S6E3, Predict Customer Churn](https://www.kaggle.com/competitions/playground-series-s6e3) (tabular data, a yes/no target, scored by ROC AUC).
#
# **Original data:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d), also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
#
# Welcome! This is a real Kaggle competition, not a practice dataset. You will do the full loop that Kaggle
# competitors repeat: download the data with the Kaggle API, explore it, build a baseline, train a stronger model
# with cross-validation, test ideas by asking whether your validation score improves, and finally submit
# predictions and read the public leaderboard.
#
# Playground Series data is synthetic: a model learned from a real dataset and then generated new rows. Here the
# real dataset is the IBM Telco customer churn table (a phone and internet company, one row per customer, and a
# label for whether the customer left). That is why the original table is useful as extra training data later on.
#
# We use [Polars](https://pola.rs) for loading and wrangling. LightGBM wants NumPy arrays, so we convert to NumPy
# at that one boundary. (Current scikit-learn accepts a Polars DataFrame directly, so the baseline needs no conversion.)
#
# **You will practice:** the Kaggle API, exploring data with Polars, ROC AUC, a scikit-learn pipeline, LightGBM,
# stratified cross-validation with out-of-fold predictions, adding the original dataset, feature importance and SHAP
# values, building a submission, and why your validation score is more trustworthy than the leaderboard.
#
# Each exercise has an empty cell for your code. Try it yourself first, then open the solution toggle below it.

# %% [markdown]
# ## 1. Set up Kaggle
#
# Do these four things once:
#
# 1. Create a free account at [kaggle.com](https://www.kaggle.com).
# 2. Open the [competition page](https://www.kaggle.com/competitions/playground-series-s6e3) and click **Join Competition**, then accept the rules.
#    Downloads and submissions are refused until you do.
# 3. Open [kaggle.com/settings/api](https://www.kaggle.com/settings/api), click **Generate New Token**, and copy it.
#    Treat the token like a password: never paste it into a cell you will share or commit.
# 4. Give the token to this notebook. On Colab, add a secret named `KAGGLE_API_TOKEN` (the key icon on the left) and
#    turn on notebook access. On a laptop, either set the environment variable `KAGGLE_API_TOKEN`, save the token in
#    a file called `~/.kaggle/access_token`, or just run `kagglehub.login()` below and paste it when asked.
#    (`login()` remembers the token only inside this notebook's Python process. Section 12 submits through a separate
#    command, which needs the environment variable or the file, and it will ask for the token if it finds neither.)
#
# Playground competitions normally accept late submissions, so you can join at any time and still get a public score.
# If the **Submit Predictions** button is greyed out on the competition page, this one has closed: you can still do
# everything up to the submission file.
#
# First the imports and three settings. `SEED` makes the shuffles repeatable, and `N_FOLDS` is the number of
# cross-validation folds we use throughout.

# %%
import getpass
import itertools
import os
import subprocess
import sys
from pathlib import Path

import kagglehub  # smoke: sys.path.insert(0, "../../02-kaggle-playground-churn"); import check_standin as kagglehub
import lightgbm as lgb
import numpy as np
import plotly.express as px
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SLUG = "playground-series-s6e3"
SEED = 42
N_FOLDS = 5

# %% [markdown]
# `kagglehub.competition_download` fetches the competition files into a cache folder and returns the folder's path.
# If it fails with a permission error, you have not accepted the competition rules yet (step 2 above).
#
# Log in (skip that line if you already set `KAGGLE_API_TOKEN`), download the data, and list the files you got.

# %% [exercise] Log in and download the data
kagglehub.login()
data_dir = Path(kagglehub.competition_download(SLUG))
sorted(p.name for p in data_dir.rglob("*") if p.is_file())

# %% [markdown]
# ## 2. Load the data
#
# Every Playground competition ships the same three files: `train.csv` (features and the answer), `test.csv`
# (features only) and `sample_submission.csv` (the exact format Kaggle expects back).
#
# Read all three with Polars. Pass `infer_schema_length=None` so Polars looks at every row before it decides each
# column's type (one stray text value in a number column would otherwise break the read).
#
# Then read the names of the id column and the target column from the sample submission: they are its first and
# second columns. Store them in `ID` and `TARGET`. Reading names instead of typing them keeps the rest of the notebook
# working if a column is called something slightly different from what you expect.

# %% [exercise] Read the files and find the id and target columns
train = pl.read_csv(next(data_dir.rglob("train.csv")), infer_schema_length=None)
test = pl.read_csv(next(data_dir.rglob("test.csv")), infer_schema_length=None)
sample = pl.read_csv(next(data_dir.rglob("sample_submission.csv")))

ID, TARGET = sample.columns[:2]
print("id column:", ID, "| target column:", TARGET)
print("train:", train.shape, "| test:", test.shape)
print("columns with nulls:", [c for c in train.columns if train[c].null_count() > 0])
train.head()

# %% [markdown]
# Public notebooks and write-ups for this competition show the familiar Telco columns: an `id`, a few customer facts
# (`gender`, `SeniorCitizen`, `Partner`, `Dependents`), `tenure` in months, phone and internet services,
# `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`, and the target `Churn`.
# That list comes from other people's notebooks, so check it against the table above.
#
# The code below never types those names. It reads the id and target from the sample submission and sorts every other
# column by its type, so it keeps working if the real file differs.

# %% [markdown]
# ## 3. The target and the metric
#
# The score is **ROC AUC**: the chance that a randomly chosen customer who churned gets a higher predicted
# probability than a randomly chosen customer who stayed. A coin flip scores 0.5 and a perfect ranking scores 1.0.
# Only the *order* of your predictions matters, so you submit probabilities (not 0/1 labels), and plain accuracy is
# the wrong yardstick.
#
# The target may be stored as `Yes`/`No` or as 0/1. Write a helper `add_y(df)` that returns the DataFrame with a new
# 0/1 column `y`, whichever way the target is stored. Apply it to `train`, then print the churn rate and how often
# the lazy guess "nobody churns" would be right. Draw the two counts as a bar chart.

# %% [exercise] A 0/1 target and its balance
def add_y(df):
    """Add a 0/1 column `y` from the target column, stored as Yes/No, True/False or 0/1."""
    target = pl.col(TARGET)
    y = (target == "Yes") if df.schema[TARGET] == pl.String else target
    return df.with_columns(y.cast(pl.Int8).alias("y"))


train = add_y(train)
rate = train["y"].mean()
print(f"churn rate: {rate:.3f}. Always guessing 'stays' is right {1 - rate:.3f} of the time.")

counts = train["y"].value_counts().sort("y")
fig = px.bar(x=["stays", "churns"], y=counts["count"], labels={"x": "", "y": "customers"}, title="Target balance")
fig.show()

# %% [markdown]
# ## 4. Numeric and categorical columns
#
# Different column types need different treatment, so split them. Put every column except the id, the target and `y`
# in a list `features`. Then split `features` into `numeric` (columns whose Polars dtype `is_numeric()`) and
# `categorical` (all the others).
#
# Print how many columns are in each group, how many distinct values each categorical column has, and a `describe()`
# of the numeric ones. A 0/1 flag stored as a number counts as numeric here, and that is fine for tree models.

# %% [exercise] Split the columns by type
features = [c for c in train.columns if c not in (ID, TARGET, "y")]
numeric = [c for c in features if train[c].dtype.is_numeric()]
categorical = [c for c in features if c not in numeric]

print(len(numeric), "numeric:", numeric)
print(len(categorical), "categorical:", categorical)
print(train.select(pl.col(categorical).n_unique()))
train.select(numeric).describe()

# %% [markdown]
# Which categorical columns separate churners from stayers best? For every category value, compute the churn rate
# and the number of customers. Ignore values that cover under 1% of the rows: a rate from a handful of customers is
# mostly noise.
#
# Then give each column a **spread**: its highest churn rate minus its lowest. Keep the table `rates` (columns
# `column`, `value`, `churn_rate`, `n`) and the sorted table `spread`. Draw `spread` as a horizontal bar chart and
# print the rates of the column with the largest spread.
#
# Hint: build one small table per column in a list comprehension, then `pl.concat` them.

# %% [exercise] Churn rate by category
min_n = 0.01 * train.height
rates = pl.concat(
    [
        train.group_by(c)
        .agg(pl.col("y").mean().alias("churn_rate"), pl.len().alias("n"))
        .select(pl.lit(c).alias("column"), pl.col(c).cast(pl.String).alias("value"), "churn_rate", "n")
        for c in categorical
    ]
).filter(pl.col("n") >= min_n)

spread = (
    rates.group_by("column")
    .agg((pl.col("churn_rate").max() - pl.col("churn_rate").min()).alias("spread"))
    .sort("spread", descending=True)
)
fig = px.bar(spread, x="spread", y="column", orientation="h", title="Churn-rate gap between best and worst category")
fig.update_layout(yaxis={"categoryorder": "total ascending"})
fig.show()

rates.filter(pl.col("column") == spread["column"][0]).sort("churn_rate")

# %% [markdown]
# ## 5. Does the test set look like the training set?
#
# Cross-validation only predicts your leaderboard score if the test rows come from the same distribution as the
# training rows. Check that before you trust anything else.
#
# For each numeric column, build a table `num_cmp` with the mean and standard deviation in train and in test, plus
# `shift`: the difference of the means divided by the training standard deviation. For each categorical column, find
# the largest gap between a category's share of the train rows and its share of the test rows.
#
# Small numbers mean the two sets look alike. Hint: `Series.value_counts(normalize=True)` gives each value's share,
# and a `full` join lines up two share tables even when one is missing a category.

# %% [exercise] Compare train and test
num_cmp = pl.DataFrame(
    {
        "column": numeric,
        "train_mean": [train[c].mean() for c in numeric],
        "test_mean": [test[c].mean() for c in numeric],
        "train_std": [train[c].std() for c in numeric],
        "test_std": [test[c].std() for c in numeric],
    }
).with_columns(((pl.col("test_mean") - pl.col("train_mean")) / pl.col("train_std")).alias("shift"))
print(num_cmp)


def largest_share_gap(c):
    a = train[c].value_counts(normalize=True).rename({"proportion": "train"})
    b = test[c].value_counts(normalize=True).rename({"proportion": "test"})
    both = a.join(b, on=c, how="full", coalesce=True).fill_null(0)
    return (both["train"] - both["test"]).abs().max()


pl.DataFrame({"column": categorical, "largest_share_gap": [largest_share_gap(c) for c in categorical]}).sort(
    "largest_share_gap", descending=True
)

# %% [markdown]
# ## 6. A baseline
#
# Every project starts with a boring model, so you know what an improvement is worth. Ours is logistic regression
# inside a scikit-learn `Pipeline`:
#
# - numeric columns: fill missing values with the median, then standardize (so large numbers like charges do not drown
#   out small ones),
# - categorical columns: one-hot encode, ignoring categories unseen in training.
#
# Putting the preprocessing *inside* the pipeline matters: during cross-validation it is fitted on the training folds
# only, so nothing leaks from the validation fold.
#
# Cross-validate it with `StratifiedKFold` (it keeps the churn rate the same in every fold) and
# `cross_val_predict(..., method="predict_proba")`. That returns one out-of-fold prediction per training row, made by a
# model that never saw that row. Score all of them together with `roc_auc_score`. Keep the folds in `skf`: we reuse the
# same splits for every model, so the comparisons are fair. Store the score in `auc_base` and in a dict `scores`.

# %% [exercise] Baseline with a pipeline and cross-validation
X, y = train.select(features), train["y"].to_numpy()
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

baseline = make_pipeline(
    ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    ),
    LogisticRegression(max_iter=1000),
)
oof_base = cross_val_predict(baseline, X, y, cv=skf, method="predict_proba")[:, 1]
auc_base = roc_auc_score(y, oof_base)
scores = {"logistic regression": auc_base}
print(f"logistic regression, out-of-fold AUC: {auc_base:.5f}")

# %% [markdown]
# ## 7. LightGBM with cross-validation
#
# Gradient-boosted trees are the workhorse of tabular Kaggle. [LightGBM](https://lightgbm.readthedocs.io) is fast and
# reads categorical columns natively, so we skip one-hot encoding. Here is the plan for each of the five folds:
#
# 1. train on four folds, using the fifth as a validation set,
# 2. **early stopping**: stop adding trees once validation AUC has not improved for 100 rounds, so we never guess the
#    number of trees,
# 3. predict the held-out fold (the out-of-fold predictions) and the whole test set.
#
# The test predictions of the five models are averaged. One honest caveat: the validation fold picks the stopping
# point, so the out-of-fold AUC is a hair optimistic. It is still the standard way to compare ideas.
#
# LightGBM wants a NumPy array, so this is where we leave Polars. First write `to_matrices(frames, num_cols, cat_cols)`.
# It turns each DataFrame into a `float32` array: numeric columns as they are, and each categorical column as integer
# codes. All frames share one list of categories, so a code means the same thing in train, test and anything else you
# add later. Hint: cast the column to `pl.Enum(levels)`, then call `.to_physical()` to get the codes.
#
# Then write `cv_lgbm(...)` for the plan above. It takes an optional `extra=(X_extra, y_extra)`: rows to add to
# every training fold but never to a validation fold. We use that in the next section. Run it on the competition data
# and print the per-fold AUCs.
#
# `learning_rate=0.1` is deliberately fast, to keep experiments quick. A final model would use a smaller rate and
# more trees.

# %% [exercise] Cross-validated LightGBM
PARAMS = dict(
    objective="binary",
    metric="auc",
    learning_rate=0.1,
    num_leaves=31,
    min_data_in_leaf=50,
    bagging_fraction=0.8,
    bagging_freq=1,
    feature_fraction=0.8,
    verbose=-1,  # smoke: verbose=-1, num_threads=1,
)


def to_matrices(frames, num_cols, cat_cols):
    levels = {
        c: pl.concat([f[c].cast(pl.String) for f in frames]).drop_nulls().unique().sort().to_list() for c in cat_cols
    }
    return [
        f.select(
            [pl.col(c).cast(pl.Float32) for c in num_cols]
            + [
                pl.col(c).cast(pl.String).cast(pl.Enum(levels[c]), strict=False).to_physical().cast(pl.Float32)
                for c in cat_cols
            ]
        ).to_numpy()
        for f in frames
    ]


def cv_lgbm(X, y, X_test, names, n_num, extra=None):
    """One LightGBM per fold. `names` lists the columns (numeric first), `n_num` is how many are numeric."""
    cat_idx = list(range(n_num, len(names)))
    oof = np.zeros(len(y))
    test_pred = np.zeros(len(X_test))
    models = []
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X[tr], y[tr]
        if extra is not None:
            X_tr, y_tr = np.vstack([X_tr, extra[0]]), np.concatenate([y_tr, extra[1]])
        train_set = lgb.Dataset(X_tr, y_tr, categorical_feature=cat_idx)
        valid_set = lgb.Dataset(X[va], y[va], reference=train_set)
        booster = lgb.train(
            {**PARAMS, "seed": SEED + fold},
            train_set,
            num_boost_round=2000,  # smoke: num_boost_round=150,
            valid_sets=[valid_set],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        oof[va] = booster.predict(X[va], num_iteration=booster.best_iteration)
        test_pred += booster.predict(X_test, num_iteration=booster.best_iteration) / N_FOLDS
        models.append(booster)
        print(f"fold {fold + 1}: AUC {roc_auc_score(y[va], oof[va]):.5f} after {booster.best_iteration} trees")
    auc = roc_auc_score(y, oof)
    print(f"out-of-fold AUC: {auc:.5f}")
    return dict(auc=auc, oof=oof, test=test_pred, models=models, names=names, X=X)


names = numeric + categorical
X_lgb, X_test_lgb = to_matrices([train, test], numeric, categorical)
runs = {"LightGBM": cv_lgbm(X_lgb, y, X_test_lgb, names, len(numeric))}
scores["LightGBM"] = runs["LightGBM"]["auc"]
pl.DataFrame({"model": list(scores), "oof_auc": list(scores.values())})

# %% [markdown]
# ## 8. The Playground trick: add the original dataset
#
# Playground rows are generated from a real dataset, so the real rows are extra training data from nearly the same
# source. Appending them to the training set is a common Playground trick. Whether it helps is an empirical question,
# and cross-validation answers it.
#
# Two rules make the experiment fair:
#
# - the original rows go into the **training** part of each fold only. Validation rows stay competition rows, because
#   the test set is competition data and the score should measure exactly that,
# - the original table must look like `train`: same column names, same types, and the same 0/1 target.
#
# Read the IBM table from this URL, rename its `Churn` column to `TARGET`, add `y` with `add_y`, keep only `features`
# and `y`, and cast every column to the type it has in `train` (`strict=False` turns unparseable values, such as the
# blank `TotalCharges` of brand-new customers, into nulls that LightGBM handles). Then run `cv_lgbm` with
# `extra=(X_orig, y_orig)` and compare the scores.
#
# `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
#
# Compare the fold scores too, not only the mean. If a gain is smaller than the fold-to-fold wobble, treat it as no
# gain.

# %% [exercise] Append the original data
ORIGINAL_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

orig = pl.read_csv(ORIGINAL_URL, infer_schema_length=None).rename({"Churn": TARGET})
orig = add_y(orig).select(features + ["y"]).cast({c: train.schema[c] for c in features}, strict=False)
y_orig = orig["y"].to_numpy()
print("original rows:", orig.shape, "| churn rate:", round(float(y_orig.mean()), 3))

X_lgb, X_test_lgb, X_orig = to_matrices([train, test, orig], numeric, categorical)
runs["LightGBM + original"] = cv_lgbm(X_lgb, y, X_test_lgb, names, len(numeric), extra=(X_orig, y_orig))
scores["LightGBM + original"] = runs["LightGBM + original"]["auc"]
pl.DataFrame({"model": list(scores), "oof_auc": list(scores.values())})

# %% [markdown]
# ## 9. One feature idea, judged by CV
#
# Trees find interactions on their own, but you can hand them a head start. A simple trick for categorical data:
# glue two categorical columns into one, so "which contract" and "how they pay" become a single column with one value
# per combination.
#
# Take the three columns with the largest `spread` from section 4 (`spread["column"].head(3)`) and build a new
# column for each pair among them. Write `add_pairs(df)` that does it, run `cv_lgbm` on train, test and the original
# data with the pair columns added, and keep the original rows only if section 8 showed they helped
# (`scores["LightGBM + original"] > scores["LightGBM"]`).
#
# Finally pick `best`: the run with the highest out-of-fold AUC. Choosing by CV, not by what you hoped would work, is
# the habit this whole project is about. The later sections use the best run.

# %% [exercise] Pair features, then pick the best run
top3 = spread["column"].head(3).to_list()
pairs = list(itertools.combinations(top3, 2))
pair_names = [f"{a}|{b}" for a, b in pairs]


def add_pairs(df):
    return df.with_columns(
        [(pl.col(a).cast(pl.String) + "|" + pl.col(b).cast(pl.String)).alias(f"{a}|{b}") for a, b in pairs]
    )


use_original = scores["LightGBM + original"] > scores["LightGBM"]
names2 = numeric + categorical + pair_names
X2, X2_test, X2_orig = to_matrices(
    [add_pairs(train), add_pairs(test), add_pairs(orig)], numeric, categorical + pair_names
)
label = "LightGBM + pairs" + (" + original" if use_original else "")
runs[label] = cv_lgbm(X2, y, X2_test, names2, len(numeric), extra=(X2_orig, y_orig) if use_original else None)
scores[label] = runs[label]["auc"]

best = max(runs, key=lambda k: runs[k]["auc"])
final = runs[best]
print("best run by out-of-fold AUC:", best)
pl.DataFrame({"model": list(scores), "oof_auc": list(scores.values())})

# %% [markdown]
# ## 10. What does the model use?
#
# Two views of feature importance, both from the final models (no extra package needed):
#
# - **Gain**: how much each feature's splits reduced the loss, summed over all trees. Get it from
#   `booster.feature_importance(importance_type="gain")` and average over the five fold models.
# - **SHAP values**: how much each feature pushed one particular prediction up or down. LightGBM computes them itself:
#   `booster.predict(X, pred_contrib=True)` returns one column per feature plus a last column holding the starting
#   point. Take the mean absolute value per feature over a random sample of 5,000 rows, using the first fold model.
#
# SHAP values have a built-in check: for every row, the columns add up to the model's raw score
# (`booster.predict(X, raw_score=True)`). Verify that on your sample before you trust them.
#
# Put both measures, each as a share of its own total, in one table `imp` sorted by gain, and draw the top 12 features
# as grouped bars. Do the two rankings agree on the top three?

# %% [exercise] Gain and SHAP importance
boosters, X_final = final["models"], final["X"]

gain = np.mean([b.feature_importance(importance_type="gain") for b in boosters], axis=0)

rng = np.random.default_rng(SEED)
sample_idx = rng.choice(len(X_final), size=min(5000, len(X_final)), replace=False)
contrib = boosters[0].predict(X_final[sample_idx], pred_contrib=True)
raw = boosters[0].predict(X_final[sample_idx], raw_score=True)
print("contributions add up to the raw score:", np.allclose(contrib.sum(axis=1), raw))
shap = np.abs(contrib[:, :-1]).mean(axis=0)

imp = pl.DataFrame(
    {"feature": final["names"], "gain": gain / gain.sum(), "shap": shap / shap.sum()}
).sort("gain", descending=True)
fig = px.bar(
    imp.head(12).unpivot(index="feature", variable_name="measure", value_name="share"),
    x="share", y="feature", color="measure", barmode="group", orientation="h", title="Top 12 features",
)
fig.update_layout(yaxis={"categoryorder": "total ascending"})
fig.show()
imp.head(12)

# %% [markdown]
# ## 11. Build the submission
#
# Kaggle wants a CSV with exactly the layout of `sample_submission.csv`: the id column and the target column, one row
# per test row. The values are your **probabilities**: use the test predictions of the final run (the average of the
# five fold models).
#
# Build `sub` from the test ids and those predictions, check it against the sample (same columns, same number of rows,
# same ids, no nulls, every value between 0 and 1), save it as `submission.csv`, and read it back to look at it.
# A malformed file is the most common reason a first submission fails, so these checks are worth a minute.

# %% [exercise] Write submission.csv
sub = pl.DataFrame({ID: test[ID], TARGET: final["test"]})

assert sub.columns == sample.columns, "columns differ from the sample submission"
assert sub.height == sample.height, "row count differs from the sample submission"
assert set(sub[ID]) == set(sample[ID]), "ids differ from the sample submission"
assert sub[TARGET].null_count() == 0, "null predictions"
assert sub[TARGET].min() >= 0 and sub[TARGET].max() <= 1, "predictions must be probabilities"

sub.write_csv("submission.csv")
pl.read_csv("submission.csv").head()

# %% [markdown]
# ## 12. Submit and read the leaderboard
#
# `kagglehub` downloads data but does not submit, so we use the Kaggle command-line tool that `pip install kaggle`
# provides. Run it with `python -m kaggle.cli` (so it works even when the `kaggle` command is not on your `PATH`).
#
# That command runs as a separate process, so it cannot see a token you gave to `kagglehub.login()` or a Colab secret.
# It reads the environment variable `KAGGLE_API_TOKEN` or the file `~/.kaggle/access_token`. If neither exists yet, ask
# for the token with `getpass.getpass`, which hides what you type and keeps the token out of the notebook file, and put
# it in `os.environ` for this session.
#
# Write a small helper `kaggle(*args)` that runs one command and prints what it says. Then:
#
# 1. `competitions submit` with `-f submission.csv` and `-m` for a message. Put your model name and CV score in the
#    message: in a week you will not remember which file was which. `--wait 600` makes it wait up to ten minutes for
#    the public score.
# 2. `competitions submissions` lists your submissions with their scores.
# 3. `competitions leaderboard --show` prints the top of the public leaderboard. Open the **Leaderboard** tab on the
#    competition page to find your own row.

# %% [exercise] Submit with the Kaggle CLI
has_token = "KAGGLE_API_TOKEN" in os.environ or (Path.home() / ".kaggle" / "access_token").exists()
if not has_token:
    os.environ["KAGGLE_API_TOKEN"] = getpass.getpass("Kaggle API token: ")  # smoke: pass


def kaggle(*args):
    cmd = [sys.executable, "-m", "kaggle.cli", *args]
    out = subprocess.run(cmd, capture_output=True, text=True)  # smoke: out = subprocess.CompletedProcess(cmd, 0, "(not run in the check)", "")
    print(out.stdout or out.stderr)


message = f"{best}, {N_FOLDS}-fold CV AUC {final['auc']:.5f}"
kaggle("competitions", "submit", SLUG, "-f", "submission.csv", "-m", message, "--wait", "600")
kaggle("competitions", "submissions", SLUG)
kaggle("competitions", "leaderboard", SLUG, "--show")

# %% [markdown]
# ## 13. Why CV beats leaderboard-chasing
#
# Put your public score next to your out-of-fold AUC. They will not match exactly, and that is normal. As in most
# Kaggle competitions, the public leaderboard scores only a slice of the test set; the rest stays hidden until the
# end and decides the final ranking. A score on a slice carries noise, and a few hundred submissions tuned against
# that noise end up fitting the slice, not the problem.
#
# Your out-of-fold AUC uses every training row, so it is far less noisy. You can see how noisy a slice is, using only
# your own predictions. Draw 200 random subsets that each hold 20% of the rows, compute the AUC of your out-of-fold
# predictions on each subset, and look at the spread. Print the mean, the standard deviation and the 2.5th and 97.5th
# percentiles, and draw a histogram with a vertical line at the full out-of-fold AUC.
#
# Now compare that width with the gaps between your runs in section 9. How many of those gaps are bigger than the noise
# from one slice?

# %% [exercise] How noisy is a slice of the data?
rng = np.random.default_rng(SEED)
oof = final["oof"]
size = len(y) // 5
slice_aucs = np.array([roc_auc_score(y[i], oof[i]) for i in (rng.choice(len(y), size, replace=False) for _ in range(200))])
low, high = np.percentile(slice_aucs, [2.5, 97.5])
print(f"full out-of-fold AUC: {final['auc']:.5f}")
print(f"20% slices: mean {slice_aucs.mean():.5f}, std {slice_aucs.std():.5f}, middle 95%: {low:.5f} to {high:.5f}")

fig = px.histogram(x=slice_aucs, nbins=30, labels={"x": "AUC on a 20% slice"}, title="AUC on random 20% slices")
fig.add_vline(x=final["auc"], line_dash="dash")
fig.show()

# %% [markdown]
# A practical rule that follows from this:
#
# - decide between ideas with cross-validation, using the same folds every time,
# - use the leaderboard as a sanity check. If CV and the leaderboard disagree by a lot, suspect leakage (something in
#   your features gives away the answer) or a train/test shift (section 5), not bad luck,
# - when two ideas tie within the noise, prefer the simpler one.
#
# ## 14. Go further
#
# No solutions for these: they are yours to explore. Judge each one by out-of-fold AUC.
#
# - **Adversarial validation.** Train a LightGBM to tell training rows from test rows. If its AUC is near 0.5, the sets
#   look alike. If not, look at which features give them away.
# - **More interactions.** We glued pairs of categorical columns. Try triples, or ratios of numeric columns (for
#   example `TotalCharges` divided by `tenure`), and keep only what CV rewards.
# - **Target encoding.** Replace a category by its churn rate. It leaks unless the rate is computed inside each
#   training fold, so write it that way and check that CV still improves.
# - **Weight the original rows.** Give the original data a weight other than 1 in `cv_lgbm` and see what happens.
# - **More models.** Train XGBoost or CatBoost with the same folds, then average the out-of-fold predictions of two
#   models and score the average.
# - **Tune.** Lower `learning_rate`, then search `num_leaves` and `min_data_in_leaf` with
#   [Optuna](https://optuna.org). Keep the folds fixed while you search.
# - **Read one feature.** Plot a numeric feature against its SHAP value (column from `pred_contrib` in section 10)
#   and describe the shape in one sentence.
# - **Share it.** Publish your approach as a Kaggle notebook with one clear chart. Explaining your work is half of
#   data science.
