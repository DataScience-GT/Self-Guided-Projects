# %% [markdown]
# # Semantic Search and a Paper Recommender over Fresh arXiv Papers
# **Author:** Data Science @ Georgia Tech
#
# **Level:** Intermediate · **Time:** about 3 hours · **Runs on:** any laptop or free Colab (no GPU needed)
#
# **Dataset:** the newest machine learning papers on [arXiv](https://arxiv.org), which you download yourself from the
# [arXiv API](https://info.arxiv.org/help/api/index.html) (title, abstract, categories and date for each paper).
# Run the notebook again next week and you will get a different set.
#
# Welcome! A flood of new machine learning papers lands on arXiv every day and nobody can read them all. In this
# project you will build the two tools you would want for that: a search box that finds papers by what they
# *mean*, and a "more papers like this" button.
#
# You will build the search twice. First the classic way, with keyword matching (TF-IDF). Then with a small neural
# model that turns text into vectors (embeddings). You will compare them on the same queries, group the papers into
# topics, and draw an interactive map of the whole collection. All data wrangling uses [Polars](https://pola.rs),
# charts use [Plotly](https://plotly.com/python/), and the models come from
# [scikit-learn](https://scikit-learn.org) and [sentence-transformers](https://sbert.net).
#
# **You will practice:** calling a web API politely, parsing XML, Polars cleaning and group-bys, TF-IDF, sentence
# embeddings, cosine similarity search, KMeans clustering, and t-SNE maps.
#
# Each exercise has an empty cell for your code. Try it yourself first, then open the solution toggle below it.
# The papers come live from arXiv, so your numbers and search results will differ from anyone else's. That is expected.

# %% [markdown]
# ## 1. Download recent papers
#
# arXiv has a free API. You send it a search and it answers with an XML document (an Atom feed) that holds one
# `<entry>` per paper. Three habits make you a good API citizen:
#
# - **Be slow.** arXiv asks for at most one request every 3 seconds. The helper below waits for you.
# - **Ask for pages.** We download 500 papers per request, so the whole download is only a few requests.
# - **Cache.** We save the result to a file, so rerunning the notebook does not hit the server again.
#
# Run the next cell. It sets up the imports, the settings you may want to change, and `api_get`, a small helper that
# waits between requests, identifies itself, and retries with a growing pause if the server is slow, drops the
# connection, or answers `429 Too Many Requests` (arXiv sends that when it is busy or your network, which may be
# shared with other people, has made too many requests lately).
# The query `cat:cs.LG` means "papers listed under Machine Learning", and `sortBy=submittedDate` puts the newest first.

# %%
import http.client
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import plotly.express as px
import polars as pl
from IPython.display import display
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE

pl.Config.set_fmt_str_lengths(100)  # show whole titles in tables
pl.Config.set_tbl_rows(20)

API = "https://export.arxiv.org/api/query"
QUERY = "cat:cs.LG"  # try "cat:cs.CL" (language) or "cat:cs.CV" (vision) instead
N_PAPERS = 1500  # smoke: N_PAPERS = 200
PAGE_SIZE = 500  # smoke: PAGE_SIZE = 100
CACHE = Path(f"arxiv_{N_PAPERS}_{QUERY.replace(':', '_').replace(' ', '_')}.parquet")  # delete this file to download again

_last_call = 0.0


def api_get(params, retries=6):
    """Return the body of an arXiv API response. Waits 3 s between calls, retries after 15, 30, then 60 s."""
    global _last_call
    url = API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "self-guided-projects-notebook"})
    for attempt in range(retries + 1):
        time.sleep(max(0.0, 3.0 - (time.monotonic() - _last_call)))
        _last_call = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except (OSError, http.client.HTTPException) as error:  # timeouts and HTTP errors are OSErrors
            if attempt == retries:
                raise
            wait = min(15 * 2**attempt, 60)
            print(f"{error}. Trying again in {wait} s.")
            time.sleep(wait)


# %% [markdown]
# Let's look at the raw response for two papers before we parse anything. It is saved next to `CACHE`, so a rerun
# does not need arXiv again.

# %%
RAW = CACHE.with_suffix(".xml")
if RAW.exists():
    raw = RAW.read_bytes()
else:
    raw = api_get({"search_query": QUERY, "sortBy": "submittedDate", "sortOrder": "descending", "start": 0, "max_results": 2})
    RAW.write_bytes(raw)
print(raw.decode("utf-8")[:1800])

# %% [markdown]
# ## 2. Parse the XML
#
# Each `<entry>` holds a paper: `<id>`, `<title>`, `<summary>` (the abstract), `<published>`, one `<category>` per
# category, one `<author>` per author, and `<arxiv:primary_category>`.
#
# Python's standard library can read this with `xml.etree.ElementTree` (imported as `ET`). Every tag lives in an XML
# *namespace*, which you can see on the `<feed>` line at the top of the output above. You give `ElementTree` a
# prefix-to-URL dictionary, and then write tags as `"atom:entry"` or `"arxiv:primary_category"`.
#
# Write `parse_feed(xml)`. It takes the response bytes and returns a list of dicts, one per paper, with these keys:
#
# - `arxiv_id`: the id from the `<id>` link, without the version suffix (`.../abs/2501.01234v2` becomes `2501.01234`)
# - `title` and `abstract`: the text with line breaks and double spaces squashed to single spaces
#   (hint: `" ".join(text.split())`)
# - `published`: the timestamp string as it comes
# - `primary_category`: hint: `entry.find("arxiv:primary_category", NS).get("term")`
# - `categories`: a list with the `term` of every `<category>`
# - `n_authors`: how many `<author>` elements there are
#
# Test it on `raw`.

# %% [exercise] Parse the feed
NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def squash(text):
    return " ".join(text.split())


def parse_feed(xml):
    rows = []
    for entry in ET.fromstring(xml).findall("atom:entry", NS):
        link = entry.findtext("atom:id", namespaces=NS)
        if "/abs/" not in link:  # on a bad request the API sends a single "Error" entry
            raise ValueError(squash(entry.findtext("atom:summary", namespaces=NS)))
        rows.append({
            "arxiv_id": re.sub(r"v\d+$", "", link.rsplit("/abs/", 1)[1]),
            "title": squash(entry.findtext("atom:title", namespaces=NS)),
            "abstract": squash(entry.findtext("atom:summary", namespaces=NS)),
            "published": entry.findtext("atom:published", namespaces=NS),
            "primary_category": entry.find("arxiv:primary_category", NS).get("term"),
            "categories": [c.get("term") for c in entry.findall("atom:category", NS)],
            "n_authors": len(entry.findall("atom:author", NS)),
        })
    return rows


parse_feed(raw)[0]

# %% [markdown]
# Now write `fetch_papers(query, n, page_size=PAGE_SIZE)`. It asks the API for page after page (`start` is the offset,
# `max_results` the page size), parses each page with `parse_feed`, and collects the rows.
# Stop early if a page comes back empty, because that means the API has no more papers. Print a progress line after
# each page, since a big page can take the server several seconds. The next exercise calls it for real.

# %% [exercise] Page through the API
def fetch_papers(query, n, page_size=PAGE_SIZE):
    rows = []
    for start in range(0, n, page_size):
        xml = api_get({
            "search_query": query, "sortBy": "submittedDate", "sortOrder": "descending",
            "start": start, "max_results": min(page_size, n - start),
        })
        page = parse_feed(xml)
        if not page:  # ran out of papers
            break
        rows += page
        print(f"fetched {len(rows)} of {n}")
    return rows

# %% [markdown]
# ## 3. A Polars DataFrame, cached
#
# Build the DataFrame `papers`:
#
# - if the `CACHE` file exists, read it with `pl.read_parquet`;
# - otherwise download `N_PAPERS` papers, build the DataFrame with `pl.DataFrame(rows)`, and write it to `CACHE`
#   with `write_parquet`, so the next run skips the download.
#
# Two cleanups belong before the write. New papers arrive while you page through the API, which shifts the pages
# and can return the same paper twice, so keep one row per `arxiv_id`. And `published` is still text like
# `2026-01-31T18:02:11Z`, so turn it into a real datetime with `.str.to_datetime(...)`.
# Print the shape and show the first rows.
#
# The download can take a few minutes, because arXiv is sometimes slow to answer. If it stops with `HTTP Error 429`
# even after the retries, wait a while and run the cell again.

# %% [exercise] Build and cache the DataFrame
if CACHE.exists():
    papers = pl.read_parquet(CACHE)
else:
    papers = (
        pl.DataFrame(fetch_papers(QUERY, N_PAPERS))
        .unique("arxiv_id", keep="first", maintain_order=True)
        .with_columns(pl.col("published").str.to_datetime("%Y-%m-%dT%H:%M:%SZ"))
    )
    papers.write_parquet(CACHE)
print(papers.shape)
papers.head()

# %% [markdown]
# ## 4. Explore the papers
#
# First, a sanity check: count the nulls and the duplicated ids.
#
# Then add three columns with `with_columns`, since the next steps need them:
#
# - `day`: the date part of `published` (`.dt.date()`)
# - `n_words`: the number of words in the abstract (hint: `.str.count_matches(r"\S+")`)
# - `text`: the title and abstract joined as `"<title>. <abstract>"`. This is what we will search, because titles
#   carry a lot of meaning in few words.

# %% [exercise] Checks and helper columns
print("nulls:", sum(papers.null_count().row(0)), "| duplicate ids:", papers.height - papers["arxiv_id"].n_unique())
papers = papers.with_columns(
    pl.col("published").dt.date().alias("day"),
    pl.col("abstract").str.count_matches(r"\S+").alias("n_words"),
    (pl.col("title") + ". " + pl.col("abstract")).alias("text"),
)
papers.select("day", "n_words", "text").head()

# %% [markdown]
# **Papers per day.** Count the papers for each `day` with `group_by` and `agg`, sort by day, and draw a bar chart.
# Look for weekend dips, and for the oldest day on the left: we stopped downloading partway through it, so it is
# probably cut short.

# %% [exercise] Papers per day
per_day = papers.group_by("day").agg(pl.len().alias("papers")).sort("day")
fig = px.bar(per_day, x="day", y="papers", title="Papers per day")
fig.show()

# %% [markdown]
# **Categories.** Our query matches any paper that lists `cs.LG` among its categories, so each paper lists `cs.LG`
# plus whatever else its authors chose (vision, language, statistics, and so on). The `primary_category` column is
# the one the authors marked as the main one.
#
# Count how often each category appears in the `categories` lists (hint: `explode` turns a list column into one row
# per item), and draw the top 15 as a horizontal bar chart. Then count the `primary_category` values with
# `value_counts`. We will use them as rough topic labels later.

# %% [exercise] Category counts
category_counts = (
    papers.select(pl.col("categories").explode().alias("category"))
    .group_by("category")
    .len()
    .sort("len", descending=True)
)
fig = px.bar(category_counts.head(15), x="len", y="category", orientation="h", title="Top 15 categories")
fig.update_layout(yaxis={"categoryorder": "total ascending"})
fig.show()
papers["primary_category"].value_counts(sort=True).head(8)

# %% [markdown]
# **Abstract length.** Embedding models read only a limited number of tokens, so it matters how long the texts are.
# Draw a histogram of `n_words` and print summary statistics (`Series.describe()`). Later, when we load the model,
# we will check how much of a typical abstract it reads.

# %% [exercise] Abstract lengths
fig = px.histogram(papers, x="n_words", nbins=40, title="Words per abstract")
fig.show()
papers["n_words"].describe()

# %% [markdown]
# ## 5. Baseline: keyword search with TF-IDF
#
# Before neural networks, search was keyword matching, and TF-IDF is its simplest good version. It gives each word in
# a paper a weight: high when the word appears often in *that* paper and rarely in the others, so a word like
# "diffusion" counts for much more than a word like "propose". Every paper becomes one long mostly-zero vector with a
# slot per word. A query becomes a vector the same way, and the papers whose vectors point in the same direction
# (high **cosine similarity**) come first.
#
# Build it in three steps:
#
# 1. Fit a `TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)` on `papers["text"]`
#    and keep the sparse matrix as `X_tfidf`. The settings drop common English words, also keep two-word phrases,
#    ignore words that appear in only one paper, and dampen the weight of words repeated many times.
# 2. Write `top_k(scores, k=5)`, which takes one score per paper and returns a DataFrame of the `k` best papers
#    (`arxiv_id`, `title`, `primary_category` and the `score`). We will reuse it for every search below.
# 3. Write `search_keyword(query, k=5)`. The vectorizer already scales each row to length 1, so a dot product
#    between the query vector and `X_tfidf` is the cosine similarity. Hint: `(X_tfidf @ q.T).toarray().ravel()`.

# %% [exercise] Keyword search
tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X_tfidf = tfidf.fit_transform(papers["text"].to_list())
print(X_tfidf.shape)


def top_k(scores, k=5):
    best = np.argsort(-scores)[:k]
    return papers[best].select("arxiv_id", "title", "primary_category").with_columns(
        pl.Series("score", scores[best]).round(3)
    )


def search_keyword(query, k=5):
    q = tfidf.transform([query])
    return top_k((X_tfidf @ q.T).toarray().ravel(), k)


search_keyword("graph neural networks for molecules")

# %% [markdown]
# ## 6. Embeddings
#
# Keyword search has a blind spot: it only knows the words, not what they mean. A paper about "compressing networks"
# will not match a query for "pruning" unless it happens to use that word.
#
# A **sentence embedding model** fixes this. It reads a text and outputs a vector (a list of numbers) such that texts
# with similar meaning get vectors that point in similar directions. Nearby vectors mean nearby meaning.
#
# We use [`MongoDB/mdbr-leaf-ir`](https://huggingface.co/MongoDB/mdbr-leaf-ir) for four reasons:
#
# - **Small.** It has 23 million parameters, the same size as the classic `all-MiniLM-L6-v2`, so a CPU is enough.
# - **Built for search.** It was trained for retrieval, where a short query looks for a long document, which is exactly
#   our task. Its model card reports a BEIR retrieval score (nDCG@10) of 53.6 against 42.0 for `all-MiniLM-L6-v2`.
# - **Easy to load.** It works with plain `sentence-transformers` and runs no custom code from the internet.
# - **Open.** It is released under the Apache 2.0 licence.
#
# If you prefer the classic model, swap in `sentence-transformers/all-MiniLM-L6-v2` (and drop `prompt_name="query"`
# below). Everything else stays the same.
#
# Load the model and encode every `text` into a matrix `E` with `normalize_embeddings=True`, which scales each vector
# to length 1, so a dot product between two rows is their cosine similarity, as in TF-IDF. Print the shape of `E` and
# `model.max_seq_length`, the number of tokens the model reads from each text (a token is a word or part of a word).
# Compare that limit with the abstract lengths you saw earlier. The first download of the model takes a moment, and the
# progress bar shows how the encoding is going.

# %% [exercise] Embed the papers
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("MongoDB/mdbr-leaf-ir")
E = model.encode(papers["text"].to_list(), batch_size=32, normalize_embeddings=True, show_progress_bar=True)
print(E.shape, "| tokens read per text:", model.max_seq_length)

# %% [markdown]
# Now write `search_semantic(query, k=5)`:
#
# 1. Encode the query with `model.encode(query, prompt_name="query", normalize_embeddings=True)`. This model is
#    *asymmetric*: it expects a short instruction in front of queries (the `"query"` prompt, which `sentence-transformers`
#    adds for you), and none in front of documents.
# 2. Score every paper with one matrix-vector product, `E @ q`.
# 3. Return `top_k(scores, k)`.
#
# Run it on the same query as before, `"graph neural networks for molecules"`.

# %% [exercise] Semantic search
def search_semantic(query, k=5):
    q = model.encode(query, prompt_name="query", normalize_embeddings=True)
    return top_k(E @ q, k)


search_semantic("graph neural networks for molecules")

# %% [markdown]
# ## 7. Keyword vs semantic
#
# The helper below runs both searches on one query and prints the results side by side, together with how many of
# the top results they share.
#
# Now find out where each method wins. Run `compare` on at least four queries, and include:
#
# - a query that describes an idea in everyday words that few abstracts would use literally,
# - a query that is one exact, rare term, such as a method name or an acronym.
#
# Read the titles (and the abstracts of the doubtful ones at `arxiv.org/abs/<arxiv_id>`) and decide which list you
# would rather get. Papers change every day, so check the results yourself. In the keyword list, a score of 0 means
# the paper contains none of your words, so the rows below that are filler.

# %%
def compare(query, k=5):
    keyword, semantic = search_keyword(query, k), search_semantic(query, k)
    shared = len(set(keyword["arxiv_id"]) & set(semantic["arxiv_id"]))
    print(f"Query: {query!r}  (results in common: {shared} of {k})")
    print("Keyword (TF-IDF):")
    display(keyword)
    print("Semantic (embeddings):")
    display(semantic)


# %% [exercise] Compare the two searches
queries = [
    "making language models cheaper to run on a phone",
    "teaching a small model to imitate a bigger one",
    "LoRA",
    "GRPO",
]
for query in queries:
    compare(query)

# %% [markdown]
# What to take from it. Keyword search needs the paper to use *your* words. It misses paraphrases and can match the
# wrong sense of a word, but on an exact, rare term (a method name, an acronym) it returns precisely the papers that
# contain it. Embeddings match meaning, so they handle paraphrases, but they can latch onto the surface of a phrase
# instead of the idea, and they are fuzzier about rare names. Check your results for these patterns.
#
# Neither method wins every time, which is why real search systems often combine both. You can try that in
# "Go further".
#
# ## 8. More papers like this
#
# Because every paper has an embedding, "more like this" is just nearest neighbours. Write `more_like(arxiv_id, k=5)`:
# find the row of that paper, print its title, compute its similarity to all papers with `E @ E[i]`, set its own
# similarity to `-np.inf` so it never recommends itself, and return `top_k`.
#
# To get a seed paper, take the first result of a semantic search, as if you had clicked on it in a search box.

# %% [exercise] More like this
def more_like(arxiv_id, k=5):
    i = papers["arxiv_id"].to_list().index(arxiv_id)
    print("Seed:", papers["title"][i])
    sims = E @ E[i]
    sims[i] = -np.inf
    return top_k(sims, k)


seed = search_semantic("diffusion models for image generation", k=1)["arxiv_id"][0]
more_like(seed)

# %% [markdown]
# Try a few other seeds. Do the neighbours share a topic, a method, or only a few words? Where does it go wrong?
#
# ## 9. Topic clusters
#
# Can the computer find the topics on its own? **KMeans** puts each paper in one of `K` groups so that papers in a
# group are close together in embedding space. We have no labels, so the groups need names.
#
# 1. Fit `KMeans(n_clusters=K, n_init=10, random_state=0)` on `E` with `K = 10`, and add the labels to `papers` as
#    a column `cluster`.
# 2. Name each cluster with its **most distinctive TF-IDF terms**. For each cluster, take the mean of the `X_tfidf` rows
#    of its papers and subtract the mean over *all* papers. Without the subtraction, common words like "model" would
#    top every list. Keep the 8 terms with the largest difference (term names are in `tfidf.get_feature_names_out()`).
#
# Collect one row per cluster (cluster id, number of papers, top terms) in a DataFrame named `cluster_terms`.

# %% [exercise] Cluster and label
K = 10
labels = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(E)
papers = papers.with_columns(pl.Series("cluster", labels))

terms = tfidf.get_feature_names_out()
overall = np.asarray(X_tfidf.mean(axis=0)).ravel()
rows = []
for c in range(K):
    members = np.flatnonzero(labels == c)
    lift = np.asarray(X_tfidf[members].mean(axis=0)).ravel() - overall
    rows.append({"cluster": c, "papers": len(members), "top_terms": ", ".join(terms[np.argsort(-lift)[:8]])})
cluster_terms = pl.DataFrame(rows)
cluster_terms

# %% [markdown]
# Read the table. Do the terms describe a topic you could name? Some clusters will be sharp, and one or two are
# usually a grab bag of papers that do not fit elsewhere. You may also spot terms like `sqrt` or `varepsilon`. Those
# are LaTeX commands from math-heavy abstracts, a reminder that real text is messy.
#
# ## 10. A map of the papers
#
# An embedding has hundreds of dimensions, which we cannot draw. **t-SNE** squeezes them into 2, trying to keep each
# paper's nearest neighbours nearby. It is slower than PCA but usually shows clusters much better. Read the map for
# "what sits near what". The distances between far-apart groups and the sizes of the blobs mean little.
#
# Run `TSNE(n_components=2, perplexity=30, init="pca", metric="cosine", random_state=0)` on `E`. Then draw a Plotly
# scatter of the two coordinates, coloured by cluster, with the paper title as `hover_name`. Use the first three
# terms of each cluster as its legend name, so the colours explain themselves.

# %% [exercise] Interactive map
xy = TSNE(n_components=2, perplexity=30, init="pca", metric="cosine", random_state=0).fit_transform(E)
names = {
    r["cluster"]: f"{r['cluster']}: " + ", ".join(r["top_terms"].split(", ")[:3])
    for r in cluster_terms.iter_rows(named=True)
}
map_df = papers.select("title", "arxiv_id", "primary_category").with_columns(
    pl.Series("x", xy[:, 0]),
    pl.Series("y", xy[:, 1]),
    pl.Series("cluster", [names[c] for c in labels]),
)
fig = px.scatter(
    map_df, x="x", y="y", color="cluster", hover_name="title", hover_data=["arxiv_id", "primary_category"],
    category_orders={"cluster": [names[c] for c in range(K)]}, title="Recent arXiv papers",
)
fig.update_traces(marker={"size": 6, "opacity": 0.8})
fig.update_xaxes(visible=False)
fig.update_yaxes(visible=False)
fig.update_layout(height=650)
fig.show()

# %% [markdown]
# Hover over a few points and read the titles. Neighbours should share a method or a problem. Where a colour is split
# across the map or mixed with another, KMeans (which works in the full embedding space) and t-SNE (which works on
# local neighbourhoods) disagree about a paper. That is normal, because they optimise different things.
#
# ## 11. Go further
#
# No solutions for these: they are yours to explore.
#
# - **Measure search quality.** Use `primary_category` as a rough label. For each paper, search with its title,
#   drop the paper itself from the results, and count how many of the top 5 share its primary category (precision at 5).
#   Compare TF-IDF and embeddings. The labels are noisy, since authors pick categories by hand, so treat the numbers as
#   a guide and not as truth.
# - **Hybrid search.** Combine the two score vectors, for example by adding the normalised scores or by reciprocal
#   rank fusion, and run the queries from section 7 again. Does the blend fix the failures of each method?
# - **Try other models.** Embed with `sentence-transformers/all-MiniLM-L6-v2` or `BAAI/bge-small-en-v1.5` (read the model card
#   for the query prefix it expects), then compare speed and results with `mdbr-leaf-ir`.
# - **Re-rank.** Take the top 20 papers from the semantic search and re-score them with a cross-encoder such as
#   `cross-encoder/ms-marco-MiniLM-L6-v2`. A cross-encoder reads the query and the paper together, so it is slower but
#   often sharper. Does the order change?
# - **A reading-list recommender.** Average the embeddings of three papers you like, normalise the result, and
#   recommend the closest others.
# - **Search on the map.** Add the top 10 results of a query to the Plotly map as a second, bigger marker trace.
# - **Fresh data.** Delete the cache file tomorrow and run everything on the new papers, or switch `QUERY` to `cat:cs.CL`.
#   What changes, and what stays the same?
