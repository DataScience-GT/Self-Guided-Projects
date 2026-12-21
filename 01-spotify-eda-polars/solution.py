# %% [markdown]
# # Spotify Tracks: Exploratory Data Analysis with Polars
# **Author:** Data Science @ Georgia Tech
#
# **Level:** Beginner · **Time:** about 2 hours · **Runs on:** any laptop or free Colab
#
# **Dataset:** [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (114,000 tracks across 114 genres, with Spotify's audio features). It is also on [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset).
#
# Welcome! In this project you will explore what separates popular songs from the rest, using
# [Polars](https://pola.rs), the fast DataFrame library that many teams now pick over pandas,
# and [Plotly](https://plotly.com/python/) for interactive charts. You will finish by building a
# small "more songs like this" recommender out of plain NumPy.
#
# **You will practice:** reading data, the Polars expression API, lazy queries, group-bys, window
# functions, interactive charts, and cosine similarity.
#
# Each exercise has an empty cell for your code. Try it yourself first, then open the solution toggle below it.

# %% [markdown]
# ## 1. Load the data
#
# Import `polars` as `pl`, `numpy` as `np` and `plotly.express` as `px`.
# Then read the CSV straight from this URL into a DataFrame named `df` and look at its first 5 rows:
#
# `https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv`

# %% [exercise] Import libraries and read the data
import numpy as np
import plotly.express as px
import polars as pl

URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
df = pl.read_csv(URL)
df.head()

# %% [markdown]
# ## 2. First look
#
# Print the shape and the schema (column names and types), then count the nulls in each column.
#
# Hint: `df.null_count()` returns one row with a count per column.

# %% [exercise] Shape, schema and nulls
print(df.shape)
print(df.schema)
df.null_count()

# %% [markdown]
# The first column (`""` or `"Unnamed: 0"`, depending on how it was read) is a leftover pandas index, and one row has null text fields.
#
# Drop the index column (it is the first column, `df.columns[0]`) and every row that has a null. Keep the result as `df`.

# %% [exercise] Clean up
df = df.drop(df.columns[0]).drop_nulls()
df.shape

# %% [markdown]
# ## 3. Duplicates
#
# The dataset has 1,000 tracks per genre, but a song can be tagged with several genres, so the same
# `track_id` shows up more than once.
#
# How many rows are there, and how many *unique* tracks? Then build `tracks`: one row per `track_id`
# (keep the first occurrence). Use `tracks` when you ask questions about songs, and `df` when you ask about genres.

# %% [exercise] Count and remove duplicate tracks
print("rows:", df.height, "unique tracks:", df["track_id"].n_unique())
tracks = df.unique(subset="track_id", keep="first", maintain_order=True)
tracks.height

# %% [markdown]
# ## 4. Popularity
#
# Spotify's `popularity` runs from 0 to 100. Plot a histogram of it for `tracks` with 50 bins.
# What do you notice at 0?

# %% [exercise] Popularity histogram
fig = px.histogram(tracks, x="popularity", nbins=50, title="Track popularity")
fig.show()

# %% [markdown]
# A big spike sits at 0: about one track in ten has a popularity of 0. Before you model popularity, ask
# whether those are real "nobody listens" songs or a data artifact (duplicates, re-releases), since the answer
# changes what a model should learn.
#
# Next, find the **15 genres with the highest mean popularity**. Use `group_by` and `agg` on `df` to compute,
# per genre, the mean popularity, the median popularity and the number of tracks. Sort by mean, keep the
# top 15, and draw a horizontal bar chart.

# %% [exercise] Most popular genres
by_genre = (
    df.group_by("track_genre")
    .agg(
        pl.col("popularity").mean().alias("mean_pop"),
        pl.col("popularity").median().alias("median_pop"),
        pl.len().alias("n"),
    )
    .sort("mean_pop", descending=True)
)
top = by_genre.head(15)
fig = px.bar(top, x="mean_pop", y="track_genre", orientation="h", title="Top 15 genres by mean popularity")
fig.update_layout(yaxis={"categoryorder": "total ascending"})
fig.show()

# %% [markdown]
# ## 5. Lazy queries
#
# Polars can plan a whole query before running it. Start from `df.lazy()`, chain your steps, and call
# `.collect()` at the end; Polars then skips work it does not need.
#
# Write one lazy query that, per genre, returns:
# - `minutes`: the mean track length in minutes (`duration_ms / 60000`)
# - `explicit_share`: the fraction of explicit tracks (hint: the mean of a boolean column is a fraction)
#
# Keep only genres where more than 20% of tracks are explicit, sorted by `explicit_share`. Print the plan with
# `.explain()` before you collect it.

# %% [exercise] A lazy query
query = (
    df.lazy()
    .group_by("track_genre")
    .agg(
        (pl.col("duration_ms").mean() / 60_000).alias("minutes"),
        pl.col("explicit").mean().alias("explicit_share"),
    )
    .filter(pl.col("explicit_share") > 0.2)
    .sort("explicit_share", descending=True)
)
print(query.explain())
query.collect()

# %% [markdown]
# ## 6. How do the audio features relate?
#
# Spotify describes each track with features such as `danceability`, `energy`, `loudness`, `speechiness`,
# `acousticness`, `instrumentalness`, `liveness`, `valence` and `tempo` (see the dataset card for definitions).
#
# Put those column names in a list called `FEATURES`, then plot the correlation matrix of `tracks[FEATURES]`
# with `px.imshow`. Add `popularity` to the matrix too. Which two features are most strongly related?
#
# Hint: `tracks.select(cols).corr()` returns the matrix as a DataFrame; `.to_numpy()` turns it into an array.

# %% [exercise] Correlation heatmap
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo"]
cols = FEATURES + ["popularity"]
corr = tracks.select(cols).corr().to_numpy()
fig = px.imshow(corr, x=cols, y=cols, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                text_auto=".2f", title="Correlation of audio features")
fig.show()

# %% [markdown]
# `energy` and `loudness` move together, and both move against `acousticness`. Popularity barely correlates
# with any single feature, so "what makes a hit" is not one knob.
#
# Pick four genres that sound very different, for example `classical`, `metal`, `hip-hop` and `ambient`.
# Scatter `energy` against `acousticness` for those genres only, coloured by genre.

# %% [exercise] Genres in feature space
picked = df.filter(pl.col("track_genre").is_in(["classical", "metal", "hip-hop", "ambient"]))
fig = px.scatter(picked, x="acousticness", y="energy", color="track_genre", opacity=0.5,
                 hover_data=["track_name", "artists"], title="Energy vs acousticness")
fig.show()

# %% [markdown]
# ## 7. Window functions
#
# A window function computes a value per group but keeps every row. In Polars you write it with `.over()`.
#
# Add a column `genre_rank` to `df`: each track's popularity rank inside its own genre (1 = most popular;
# use `method="ordinal"` so ties still get distinct ranks). Then show the top 3 tracks of `k-pop`, `jazz` and `edm`.

# %% [exercise] Rank tracks within each genre
ranked = df.with_columns(
    pl.col("popularity").rank(method="ordinal", descending=True).over("track_genre").alias("genre_rank")
)
(
    ranked.filter(pl.col("track_genre").is_in(["k-pop", "jazz", "edm"]) & (pl.col("genre_rank") <= 3))
    .select("track_genre", "genre_rank", "track_name", "artists", "popularity")
    .sort("track_genre", "genre_rank")
)

# %% [markdown]
# ## 8. Build a tiny recommender
#
# Two songs that sit close together in audio-feature space should sound alike. Let's use that.
#
# 1. Build a matrix `X` from `tracks[FEATURES]` and **standardize** each column (subtract the mean, divide by
#    the standard deviation), so `tempo` (around 120) does not drown out features that run from 0 to 1.
# 2. Divide each row by its length, so a dot product between two rows is their **cosine similarity**.

# %% [exercise] Standardize and normalize the features
X = tracks.select(FEATURES).to_numpy().astype(np.float64)
X = (X - X.mean(axis=0)) / X.std(axis=0)
X = X / np.linalg.norm(X, axis=1, keepdims=True)
X.shape

# %% [markdown]
# Write a function `recommend(title, k=10)` that:
# 1. finds the first track in `tracks` whose `track_name` equals `title`,
# 2. computes its cosine similarity to every track (one matrix-vector product),
# 3. returns the `k` most similar *other* tracks with their name, artists, genre and similarity.
#
# Try it on a song you know. Do the picks make sense? Where does it go wrong?

# %% [exercise] recommend()
def recommend(title, k=10):
    matches = np.flatnonzero(tracks["track_name"].to_numpy() == title)
    if len(matches) == 0:
        raise ValueError(f"no track named {title!r}")
    seed = matches[0]
    sims = X @ X[seed]
    sims[seed] = -np.inf  # never recommend the song itself
    best = np.argsort(-sims)[:k]
    return tracks[best].select("track_name", "artists", "track_genre").with_columns(
        pl.Series("similarity", sims[best]).round(3)
    )

recommend("Blinding Lights")

# %% [markdown]
# ## 9. Go further
#
# No solutions for these: they are yours to explore.
#
# - The recommender ignores genre and popularity. Blend them in (for example, add a small bonus for the same
#   genre) and compare the results.
# - Train a model that predicts `track_genre` from the audio features with scikit-learn's
#   `HistGradientBoostingClassifier`. Which genres does it confuse, and why?
# - Use [DuckDB](https://duckdb.org) to run the query from section 5 as SQL directly on the Polars DataFrame
#   (`duckdb.sql("select ... from df")`) and compare the results.
# - Write up one finding as a short post with two charts. Clear communication is half of data science.
