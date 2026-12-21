# %% [markdown]
# # Fine-Tune a Small LLM to Write SQL with LoRA
# **Author:** Data Science @ Georgia Tech
#
# **Level:** Advanced · **Time:** about 4 hours · **Runs on:** free Colab with a T4 GPU
#
# **Dataset:** [sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) (78,577 questions, each with its `CREATE TABLE` statements and a SQL answer; built from WikiSQL and Spider, CC BY 4.0).
# **Model:** [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache 2.0, no sign-up needed).
#
# Welcome to the capstone! Large chat models write SQL well, but they are slow and costly to run for one
# narrow job. A small model that has been *fine-tuned* for that job can do it cheaply on your own hardware.
# In this project you take a 0.6-billion-parameter model and teach it to turn a question plus a table
# definition into a SQL query.
#
# You will not retrain the whole model. [LoRA](https://arxiv.org/abs/2106.09685) freezes it and trains a
# small set of extra weights, which is why this fits on a free GPU. Along the way you will build the part
# most tutorials skip: a real evaluation. Two SQL queries can look different and still return the same
# answer, so instead of comparing text you will *run* the model's SQL and compare the results.
#
# We use [Polars](https://pola.rs) for the data, the EDA and every results table. We convert to a Hugging Face
# `Dataset` in one place only, because that is the format TRL (the training library) expects.
#
# **You will practice:** Polars EDA, chat templates, zero-shot baselines, building an execution-based
# evaluation with `sqlite3`, LoRA with `peft`, supervised fine-tuning with `trl`, reading a loss curve,
# failure analysis, and merging an adapter into a model you can ship.
#
# Each exercise has an empty cell for your code. Try it yourself first, then open the solution toggle below it.

# %% [markdown]
# ## 0. Set up the GPU
#
# Training needs a GPU. The Colab link opens this notebook on a T4 GPU, and the cell below tells you what it found.
# If it prints `cpu`, open **Runtime > Change runtime type**, choose **T4 GPU** and save. The runtime restarts,
# so run the install cell at the top again.
# The notebook also runs on a CPU, but training and evaluation would be far too slow to be useful.

# %%
import random
import re
import sqlite3
import time
from pathlib import Path

import plotly.express as px
import polars as pl
import torch

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
pl.Config.set_fmt_str_lengths(110)
pl.Config.set_tbl_rows(25)

GPU = torch.cuda.is_available()
DEVICE = "cuda" if GPU else "cpu"
print("device:", torch.cuda.get_device_name(0) if GPU else "cpu (switch the runtime to a T4 GPU before training)")

# Starting sizes for a free T4. Raise N_TRAIN if you have time and a bigger GPU.
N_TRAIN = 4000  # smoke: N_TRAIN = 24
N_EVAL = 200  # smoke: N_EVAL = 4
MAX_NEW_TOKENS = 128  # smoke: MAX_NEW_TOKENS = 40
MAX_STEPS = -1  # smoke: MAX_STEPS = 2
GRAD_ACCUM = 4  # smoke: GRAD_ACCUM = 1
LOG_EVERY = 10  # smoke: LOG_EVERY = 1

# %% [markdown]
# ## 1. Load the data
#
# The dataset is one JSON file of records with three fields: `question`, `context` (the `CREATE TABLE`
# statements the question is about) and `answer` (the SQL we want).
#
# Download the file with `hf_hub_download` (repo `b-mc2/sql-create-context`, file `sql_create_context_v4.json`,
# `repo_type="dataset"`) and read it with `pl.read_json` into a DataFrame named `df`. Then check it:
# print the shape, count the nulls in each column, and count rows that have an exact duplicate.
# Drop the duplicates and keep the result as `df`.
#
# Hint: `df.is_duplicated()` flags every row that has a twin, and `df.unique()` removes them.
# Duplicates matter because a row that appears twice can leak from training data into test data.

# %% [exercise] Read the data and check it
from huggingface_hub import hf_hub_download

path = hf_hub_download("b-mc2/sql-create-context", "sql_create_context_v4.json", repo_type="dataset",
                       revision="9d80a6a118b838d9defc3798d659a54a2ac2ff37")  # a fixed version, so results stay comparable
df = pl.read_json(path)
print(df.shape)
print(df.null_count())
print("rows that have an exact duplicate:", df.is_duplicated().sum())
df = df.unique(maintain_order=True)
print("rows after dropping duplicates:", df.height)
df.head()

# %% [markdown]
# This dataset comes clean: no nulls and no exact duplicates. Checking is still the habit to keep. A random
# sample shows more of the variety than the first rows do:

# %%
df.sample(6, seed=SEED)

# %% [markdown]
# ## 2. Explore the data
#
# How long are the pieces? Length matters here: the schema, the question and the answer all have to fit in the
# model's context window and in GPU memory.
#
# Add four columns to `df`: `q_chars`, `schema_chars` and `sql_chars` (the number of characters in `question`,
# `context` and `answer`) and `n_tables` (how many times `CREATE TABLE` appears in `context`).
# Print `describe()` for those four columns, then draw a histogram of `sql_chars` with a log-scaled y axis.
#
# Hint: `pl.col("x").str.len_chars()` and `pl.col("x").str.count_matches("text")`.

# %% [exercise] Lengths and table counts
df = df.with_columns(
    pl.col("question").str.len_chars().alias("q_chars"),
    pl.col("context").str.len_chars().alias("schema_chars"),
    pl.col("answer").str.len_chars().alias("sql_chars"),
    pl.col("context").str.count_matches("CREATE TABLE").alias("n_tables"),
)
print(df.select("q_chars", "schema_chars", "sql_chars", "n_tables").describe())
fig = px.histogram(df, x="sql_chars", nbins=60, log_y=True, title="Length of the SQL answers (characters)")
fig.show()

# %% [markdown]
# Next, which parts of SQL does the data contain? A model can only learn what it sees, so a rare keyword
# will be weak after fine-tuning.
#
# For each keyword in the list below, compute the **share of queries** that contain it (as a whole word, so
# `MIN` does not match `MINUTE`). Do it in one `select`, with one expression per keyword, then use `unpivot` to turn
# the single wide row into a tall table with columns `keyword` and `share`. Sort it and draw a horizontal bar chart.
#
# Hint: `pl.col("answer").str.to_uppercase().str.contains(r"\bJOIN\b")` is a boolean column, and the mean of
# a boolean column is the share of `True`.

# %% [exercise] SQL keyword mix
KEYWORDS = ["WHERE", "COUNT", "ORDER BY", "JOIN", "GROUP BY", "AVG", "MAX", "MIN", "SUM", "DISTINCT",
            "LIMIT", "HAVING", "UNION", "INTERSECT", "EXCEPT"]
upper_sql = pl.col("answer").str.to_uppercase()
mix = (
    df.select([upper_sql.str.contains(rf"\b{kw}\b").mean().alias(kw) for kw in KEYWORDS])
    .unpivot(variable_name="keyword", value_name="share")
    .sort("share", descending=True)
)
print(mix.with_columns(pl.col("share").round(4)))
fig = px.bar(mix, x="share", y="keyword", orientation="h", title="Share of queries that use each keyword")
fig.update_layout(yaxis={"categoryorder": "total ascending"})
fig.show()

# %% [markdown]
# Almost every query has a `WHERE`. `HAVING`, `INTERSECT`, `EXCEPT` and `UNION` each appear in well under 1% of
# the queries, so expect the model to be weakest on those.
#
# The data also mixes two sources. Spider-style queries join several tables and use aliases like `T1`.
# WikiSQL-style queries are short, ask about one table with a generic name like `table_name_12`, and write text
# values in double quotes. How much of the data is WikiSQL-style?

# %%
df.select(
    pl.col("context").str.contains("table_name_").mean().alias("share_generic_table_name"),
    pl.col("answer").str.contains('"').mean().alias("share_double_quoted_value"),
)

# %% [markdown]
# Most of the data is the short, one-table kind, so a model trained on a random sample will see mostly that.
# Some WikiSQL tables also have odd or placeholder column names, so a few examples are noisy. We keep them:
# real data is messy.

# %% [markdown]
# ## 3. Split by schema, not by row
#
# Some tables get more than one question. If one question about a table lands in the training set and another
# in the test set, the model has already seen that schema, and the test score flatters it. How common is it?
# Count the rows whose `context` appears more than once (hint: `pl.col("context").is_duplicated()`).
#
# Whatever the count, splitting by schema closes the leak at no cost. Add a column `bucket` to `df` that is the
# hash of `context` modulo 100 (the same table always gets the same bucket). Put buckets 0 to 9 (about 10%) in
# `test_pool` and the rest in `train_pool`. Print the two sizes and check that no `context` appears in both.
#
# Hint: `pl.col("context").hash(seed=0) % 100`. A Polars hash is stable within one version of Polars, which
# is all we need here.

# %% [exercise] Split by schema
print("rows whose schema appears more than once:", df.filter(pl.col("context").is_duplicated()).height)
df = df.with_columns((pl.col("context").hash(seed=0) % 100).alias("bucket"))
train_pool = df.filter(pl.col("bucket") >= 10)
test_pool = df.filter(pl.col("bucket") < 10)
print("train pool:", train_pool.height, "test pool:", test_pool.height)
print("schemas in both:", len(set(train_pool["context"]) & set(test_pool["context"])))

# %% [markdown]
# ## 4. Turn each example into a prompt
#
# A chat model does not read raw text. It reads a *conversation* turned into one string by the model's **chat
# template**, which adds special tokens such as `<|im_start|>user`. If you train with one format and test with
# another, the model gets confused, so we render the prompt once and use the same string everywhere.
#
# First load the tokenizer. Qwen3 can "think" before it answers; we switch that off with
# `enable_thinking=False` because we want the SQL straight away.

# %%
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(MODEL)

# %% [markdown]
# Write `make_prompt(context, question)` that returns the prompt string for one example. Build a one-message
# conversation: a `user` message that shows the schema, then the question, then asks for a single SQLite
# query and nothing else. Render it with
# `tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)`.
# `add_generation_prompt=True` ends the string with the start of the assistant's turn, so the model's next
# tokens are the answer. Print the prompt for the first row of `df`.

# %% [exercise] make_prompt
def make_prompt(context, question):
    content = (
        f"Schema:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Write one SQLite query that answers the question. Reply with the SQL only."
    )
    messages = [{"role": "user", "content": content}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


print(make_prompt(df["context"][0], df["question"][0]))

# %% [markdown]
# For training, each example becomes a **prompt** (what the model reads) and a **completion** (the SQL it
# should write). We draw `N_TRAIN` examples from the train pool and keep the rest of the pools aside.

# %%
def add_prompts(frame):
    prompts = [make_prompt(c, q) for c, q in zip(frame["context"], frame["question"])]
    return frame.with_columns(pl.Series("prompt", prompts), pl.col("answer").alias("completion"))


train = add_prompts(train_pool.sample(N_TRAIN, seed=SEED))
train.select("prompt", "completion").head(3)

# %% [markdown]
# How many tokens does one training example take? We will cap each example at `MAX_LENGTH` tokens, so check
# that the cap cuts almost nothing.

# %%
MAX_LENGTH = 512
full_text = (train["prompt"] + train["completion"]).to_list()
tokens = pl.Series("tokens", [len(ids) for ids in tok(full_text)["input_ids"]])
print(tokens.describe())
print(f"share of examples longer than {MAX_LENGTH} tokens:", (tokens > MAX_LENGTH).mean())

# %% [markdown]
# ## 5. A better test than string matching
#
# How do you grade a model that writes SQL? The obvious way is **exact match**: is the model's text identical
# to the reference? That punishes correct answers. `SELECT COUNT(*) FROM head WHERE age > 56` and
# `select count(age) from head where age>56` look different but return the same number.
#
# **Execution accuracy** asks the question we care about: do the two queries return the same *result*?
# To run a query we need a database, and we only have schemas. So for every example we build a tiny in-memory
# SQLite database from the `CREATE TABLE` statements and fill it with synthetic rows.
#
# Random rows are not enough, because a query like `WHERE team = "csc"` would return nothing on random data and
# any other empty query would "match" it. So `make_db` reads the values the reference query asks for
# (`"csc"`, `56`, ...) and plants matching rows, then adds random rows around them.
# The model's output is untrusted text, so `run_sql` lets it read data but not change anything, and stops a
# query that runs too long.

# %%
STRING = r"'(?:[^']|'')*'|\"[^\"]*\""  # 'text' or "text"
CONDITION = re.compile(rf"([\w.]+)\s*(=|!=|<>|>=|<=|>|<|LIKE)\s*({STRING}|\d+(?:\.\d+)?)", re.I)
NUMERIC_TYPES = ("INT", "REAL", "FLOAT", "DOUBLE", "NUM", "DEC")
READ_ONLY = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


def literals(sql):
    """The text values and numbers written inside a SQL query."""
    strings = [s[1:-1].replace("''", "'") for s in re.findall(STRING, sql)]
    numbers = re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", re.sub(STRING, " ", sql))
    return strings, [float(n) if "." in n else int(n) for n in numbers]


def wanted_values(gold):
    """For each column the gold query tests, the values a row needs for that test to pass."""
    wanted = {}
    for column, op, literal in CONDITION.findall(gold):
        column = column.split(".")[-1].lower()
        if literal[0] in "'\"":
            value = literal[1:-1].replace("''", "'").strip("%")
        else:
            number = float(literal) if "." in literal else int(literal)
            value = number + 1 if op == ">" else number - 1 if op == "<" else number
        wanted.setdefault(column, []).append(value)
    return wanted


def make_db(context, gold, n_rows=30, n_planted=6, seed=0):
    """An in-memory SQLite database with the schema and synthetic rows shaped by the gold query."""
    rng = random.Random(seed)
    strings, numbers = literals(gold)
    wanted = wanted_values(gold)
    text_pool = strings + [str(n) for n in numbers] + ["alpha", "beta", "gamma"]
    number_pool = numbers + [n + d for n in numbers for d in (-1, 1)] + [1, 2, 3]
    con = sqlite3.connect(":memory:")
    con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)  # the schema comes from the internet: no ATTACH, so no files on disk
    con.executescript(context)
    tables = [name for (name,) in con.execute("select name from sqlite_master where type = 'table'")]
    for table in tables:
        columns = con.execute(f'pragma table_info("{table}")').fetchall()
        for i in range(n_rows):
            row = []
            for _, name, col_type, *_ in columns:
                numeric = any(t in col_type.upper() for t in NUMERIC_TYPES)
                pool = wanted.get(name.lower()) if i < n_planted else None
                value = rng.choice(pool or (number_pool if numeric else text_pool))
                row.append(value if numeric else str(value))
            con.execute(f'insert into "{table}" values ({",".join("?" * len(columns))})', row)
    return con


def run_sql(con, sql, seconds=2):
    """Run one read-only query. Returns (rows, None) on success or (None, error message) on failure."""
    if not sql.strip():
        return None, "empty query"
    deadline = time.time() + seconds
    con.set_progress_handler(lambda: int(time.time() > deadline), 10_000)
    con.set_authorizer(lambda action, *_: sqlite3.SQLITE_OK if action in READ_ONLY else sqlite3.SQLITE_DENY)
    try:
        rows = con.execute(sql).fetchall()
    except (sqlite3.Error, ValueError) as e:
        return None, str(e)
    return [tuple(round(v, 4) if isinstance(v, float) else v for v in row) for row in rows], None


# %% [markdown]
# Now the two metrics. Write three functions:
#
# 1. `normalize_sql(sql)` for the second metric, **normalized exact match**: strip spaces and a trailing `;`, and treat
#    `"` like `'`. Outside quoted values, also lowercase, collapse runs of whitespace and remove the spaces around
#    `( ) , = < > !`. Leave the text inside quotes alone: SQLite compares text case by case, so `'Alice'` and
#    `'alice'` are different answers. Hint: `re.split(r"""("[^"]*"|'[^']*')""", sql)` puts the quoted values at
#    the odd positions of the list.
# 2. `same_rows(gold, gold_rows, pred_rows)`: True if the two result lists hold the same rows. Order only matters
#    when the gold query has an `ORDER BY`; otherwise compare them sorted (hint: `sorted(rows, key=repr)`).
# 3. `score(context, gold, pred)`: build the database with `make_db(context, gold)`, run both queries with
#    `run_sql`, and return a dict with `exact` (normalized exact match), `executes` (the prediction ran without
#    an error), `exec_match` (it ran *and* returned the same rows as the gold query) and `error` (the error
#    message or `None`).

# %% [exercise] The two metrics
def normalize_sql(sql):
    parts = re.split(r"""("[^"]*"|'[^']*')""", sql.strip().rstrip(";"))
    for i, part in enumerate(parts):
        if i % 2:
            parts[i] = "'" + part[1:-1] + "'"  # a quoted value: keep its text, unify the quote
        else:
            parts[i] = re.sub(r"\s*([(),=<>!])\s*", r"\1", re.sub(r"\s+", " ", part).lower())
    return "".join(parts).strip()


def same_rows(gold, gold_rows, pred_rows):
    if "ORDER BY" in gold.upper():
        return gold_rows == pred_rows
    return sorted(gold_rows, key=repr) == sorted(pred_rows, key=repr)


def score(context, gold, pred):
    con = make_db(context, gold)
    gold_rows, _ = run_sql(con, gold)
    pred_rows, error = run_sql(con, pred)
    return {
        "exact": normalize_sql(gold) == normalize_sql(pred),
        "executes": error is None,
        "exec_match": error is None and gold_rows is not None and same_rows(gold, gold_rows, pred_rows),
        "error": error,
    }


# %% [markdown]
# Try the metrics on five hand-written answers to the same question. Predict each row before you run the
# cell: which should match on text, which on results, and which should fail with an error?

# %%
demo_context = "CREATE TABLE head (name VARCHAR, born_state VARCHAR, age INTEGER)"
demo_gold = "SELECT COUNT(*) FROM head WHERE age > 56"
demo_preds = [
    "select count(*) from head where age>56;",
    "SELECT COUNT(head.age) FROM head WHERE head.age > 56",
    "SELECT AVG(age) FROM head WHERE age > 56",
    "SELECT COUNT(*) FROM head WHERE years > 56",
    "SELECT COUNT(* FROM head WHERE age > 56",
]
pl.DataFrame([{"pred": p, **score(demo_context, demo_gold, p)} for p in demo_preds])

# %% [markdown]
# Normalized exact match gives full credit to the first answer only. The second is a correct query written
# differently, and only execution accuracy sees that. The last three are wrong in different ways. The `error`
# column explains the last two; the third runs fine and returns a different number. We sort misses like these
# into types in the failure analysis at the end.
#
# ### The test set
#
# We test on `N_EVAL` examples from the test pool. Two things keep the test fair. We keep only examples whose
# gold query runs on the synthetic database and returns at least one row; with an empty result, a wrong query
# that also returns nothing would look right. And we draw from the schema split of section 3, so the model has
# never seen these tables.

# %%
def gold_is_testable(context, gold):
    try:
        con = make_db(context, gold)
    except (sqlite3.Error, OverflowError):
        return False
    rows, error = run_sql(con, gold)
    return error is None and len(rows) > 0


candidates = test_pool.sample(N_EVAL * 3, seed=SEED)
testable = pl.Series([gold_is_testable(c, a) for c, a in zip(candidates["context"], candidates["answer"])])
eval_df = add_prompts(candidates.filter(testable)).head(N_EVAL)
print("candidates:", candidates.height, "testable:", int(testable.sum()), "kept:", eval_df.height)

# %% [markdown]
# ### Generating answers
#
# `generate_sql` runs the model on a list of prompts. It uses greedy decoding (`do_sample=False`) so results are
# repeatable, and it pads on the left, which batched generation needs so every answer starts right after its prompt.
#
# A model that was never trained for this format may wrap its answer in a Markdown fence or add an explanation.
# `extract_sql` pulls out the first SQL statement. We apply it to every model, so nobody gets an advantage from cleanup.

# %%
@torch.no_grad()
def generate_sql(model, prompts, batch_size=32):
    model.eval()
    answers = []
    for i in range(0, len(prompts), batch_size):
        batch = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True, padding_side="left",
                    add_special_tokens=False).to(model.device)
        out = model.generate(**batch, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, use_cache=True,
                             temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        answers += tok.batch_decode(out[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    return answers


def extract_sql(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    fenced = re.search(r"```(?:sql)?\s*(.*?)(?:```|$)", text, flags=re.S | re.I)
    text = fenced.group(1) if fenced else text
    return text.strip().split(";")[0].split("\n\n")[0].strip()


def evaluate(model, name, frame=None):
    """One row per test example: the answer, the metrics and the error."""
    frame = eval_df if frame is None else frame
    raw = generate_sql(model, frame["prompt"].to_list())
    preds = [extract_sql(r) for r in raw]
    scores = pl.DataFrame(
        [score(c, g, p) for c, g, p in zip(frame["context"], frame["answer"], preds)],
        schema={"exact": pl.Boolean, "executes": pl.Boolean, "exec_match": pl.Boolean, "error": pl.String},
    )
    head = frame.select("question", "context", gold="answer").with_columns(
        pl.lit(name).alias("model"), pl.Series("raw", raw), pl.Series("pred", preds)
    )
    return head.hstack(scores)


# %% [markdown]
# Write `summarize(results)`: group `results` by `model` (keep the order the models appear in) and aggregate
# `n` (the number of examples), `exec_acc` (the share with `exec_match`), `exact_match` (the share with `exact`)
# and `valid_sql` (the share with `executes`).

# %% [exercise] Summary table
def summarize(results):
    return results.group_by("model", maintain_order=True).agg(
        pl.len().alias("n"),
        pl.col("exec_match").mean().alias("exec_acc"),
        pl.col("exact").mean().alias("exact_match"),
        pl.col("executes").mean().alias("valid_sql"),
    )


# %% [markdown]
# ## 6. The baseline: zero-shot
#
# Before you train anything, measure what the model can already do. A **zero-shot** test gives it the prompt and
# no examples. Without this number you cannot tell whether fine-tuning helped.
#
# Load the model as `model` in `float32` and move it to `DEVICE`. Why float32? A T4 has no fast bfloat16, and
# float16 weights can overflow, so full precision is the safe choice for the weights. The model is small enough
# for that (print `model.get_memory_footprint()` to see how much memory it takes). The trainer will still do
# its heavy math in float16 later. Then run `evaluate(model, "base (zero-shot)")`, keep the result as
# `baseline`, print `summarize(baseline)`, and show the question, the raw text and the gold SQL for four of
# the misses.

# %% [exercise] Evaluate the base model
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEVICE)
print(f"model memory: {model.get_memory_footprint() / 1e9:.1f} GB")
baseline = evaluate(model, "base (zero-shot)")
print(summarize(baseline))
baseline.filter(~pl.col("exec_match")).select("question", "raw", "gold").head(4)

# %% [markdown]
# `raw` is what the model wrote, and `gold` is the reference. For each miss, find what differs. Look at how
# text values are written (case, date format, quoting) and at which columns are selected. Fine-tuning is how
# the model learns this dataset's conventions.

# %% [markdown]
# ## 7. LoRA: train a small add-on, not the whole model
#
# A linear layer multiplies its input by a weight matrix `W`. In Qwen3-0.6B the query projection `q_proj` has
# `W` of shape 2048 x 1024, about 2.1 million numbers. Full fine-tuning would update every one of them, in every
# layer, and keep optimizer state for all of them in memory.
#
# LoRA freezes `W` and learns a *change* to it, written as the product of two thin matrices:
#
# ```
# W_new = W + (alpha / r) * B @ A        A is r x 1024, B is 2048 x r
# ```
#
# - **`r`** (the rank) sets how thin the matrices are, so how much the adapter can learn. With `r = 16` the pair
#   holds 16 x (1024 + 2048) = 49,152 numbers instead of 2,097,152.
# - **`lora_alpha`** scales the update by `alpha / r`. A common starting point is `alpha = 2 * r`.
# - **`target_modules`** says which layers get an adapter: here every attention projection (`q_proj`, `k_proj`,
#   `v_proj`, `o_proj`) and every MLP projection (`gate_proj`, `up_proj`, `down_proj`).
# - **`lora_dropout`** randomly drops adapter activations during training, a light guard against overfitting.
#
# `B` starts at zero, so before training the model behaves exactly like the base model.
#
# Create a `LoraConfig` with `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, those seven target modules and
# `task_type="CAUSAL_LM"`, and wrap `model` with `get_peft_model`. Print `model.print_trainable_parameters()`.
# Then see where the trainable parameters live: build a Polars DataFrame with one row per trainable tensor
# (its name and `numel()`), extract the module name (for example `q_proj`) and the matrix (`A` or `B`) from the
# name with `str.extract`, and sum the parameters by module and matrix.
#
# Hint: tensor names look like `...self_attn.q_proj.lora_A.default.weight`, so the regex
# `(\w+_proj)\.lora_([AB])` captures both parts.

# %% [exercise] Add a LoRA adapter
from peft import LoraConfig, get_peft_model

lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

trainable = pl.DataFrame(
    [{"name": n, "params": p.numel()} for n, p in model.named_parameters() if p.requires_grad]
)
(
    trainable.with_columns(
        pl.col("name").str.extract(r"(\w+_proj)\.lora_[AB]", 1).alias("module"),
        pl.col("name").str.extract(r"lora_([AB])", 1).alias("matrix"),
    )
    .group_by("module", "matrix")
    .agg(pl.col("params").sum())
    .sort("module", "matrix")
)

# %% [markdown]
# About 10 million weights are trainable, under 2% of the model. Notice that `A` and `B` differ in size for the
# same module. `A` is `r` x (input size) and `B` is (output size) x `r`, so `q_proj` (1024 in, 2048 out) has
# a bigger `B`, while `down_proj` (3072 in, 1024 out) has a bigger `A`.

# %% [markdown]
# ## 8. Fine-tune with TRL
#
# **Supervised fine-tuning (SFT)** shows the model many (prompt, completion) pairs and trains it to predict the
# completion one token at a time. TRL's `SFTTrainer` does the batching and the training loop for you.
#
# This is the one place we leave Polars: `SFTTrainer` reads a Hugging Face `Dataset`, and
# `Dataset.from_polars` converts our DataFrame in one line.
#
# Build `train_ds` from the `prompt` and `completion` columns of `train`, create an `SFTConfig`, and train.
# The settings that matter:
#
# - `completion_only_loss=True`: the loss counts only the SQL tokens. The prompt is given at test time, so
#   there is nothing to learn from predicting it.
# - `max_length=MAX_LENGTH`: longer examples are cut.
# - `per_device_train_batch_size=4` with `gradient_accumulation_steps=GRAD_ACCUM` (4): the optimizer sees 16
#   examples per step but only 4 are in memory at once.
# - `learning_rate=2e-4`: LoRA trains few weights and tolerates a much larger rate than full fine-tuning.
#   A cosine schedule with `warmup_steps=20` starts gently and then decays smoothly.
# - `fp16=GPU`: a T4 supports float16 mixed precision. The weights stay in float32; the trainer runs the heavy
#   math in float16 and scales the loss to keep small gradients from vanishing. Also pass `bf16=False` (a T4 has
#   no bfloat16) and `use_cpu=not GPU`, so the same cell runs on a CPU too.
# - TRL also turns on activation checkpointing by default. It recomputes some activations instead of storing
#   them, which saves memory at the cost of some speed. Leave it on. If you still hit an out-of-memory error,
#   halve `per_device_train_batch_size` and double `gradient_accumulation_steps`.
# - `max_steps=MAX_STEPS` (-1 means "train for the whole epoch") and `logging_steps=LOG_EVERY` (how often to record
#   the loss). Also set `report_to="none"`, `save_strategy="no"` (we save the adapter ourselves), `seed=SEED`, and
#   train for one epoch.
#
# Then call `trainer.train()`. The trainer prints its loss as it goes and its total runtime when it finishes.

# %% [exercise] Train the adapter
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

train_ds = Dataset.from_polars(train.select("prompt", "completion"))

args = SFTConfig(
    output_dir="sql-lora-runs",
    num_train_epochs=1,
    max_steps=MAX_STEPS,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=20,
    logging_steps=LOG_EVERY,
    max_length=MAX_LENGTH,
    completion_only_loss=True,
    fp16=GPU,
    bf16=False,
    use_cpu=not GPU,
    report_to="none",
    save_strategy="no",
    seed=SEED,
)
trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds, processing_class=tok)
trainer.train()

# %% [markdown]
# What did the loss cover? The trainer tokenized each pair and built a `labels` column, where the value -100
# means "ignore this token". Decode only the tokens that count for the first training example. You should see the
# SQL followed by the end-of-turn token `<|im_end|>`, which TRL adds so the model learns when to stop.

# %%
example = trainer.train_dataset[0]
print(repr(tok.decode([t for t in example["labels"] if t != -100])))

# %% [markdown]
# ### Read the loss curve
#
# The trainer keeps its log in `trainer.state.log_history`, a list of dictionaries. Turn it into a Polars
# DataFrame with `pl.from_dicts(..., infer_schema_length=None)` (the entries have different keys, so Polars must
# look at all of them), keep the rows that have a `loss`, and plot loss against `step`.
#
# A healthy curve drops fast at first, then flattens. A curve that stays flat means the model is not learning
# (check the learning rate and the data). A curve that keeps falling is a sign that more steps could still help.

# %% [exercise] Plot the training loss
log = pl.from_dicts(trainer.state.log_history, infer_schema_length=None).filter(pl.col("loss").is_not_null())
fig = px.line(log, x="step", y="loss", markers=True, title="Training loss")
fig.show()

# %% [markdown]
# ## 9. Did it work?
#
# Run the same harness on the fine-tuned `model` (same test set, same decoding, same metrics) and keep the
# result as `after`. Stack `baseline` and `after` with `pl.concat`, call `summarize`, and show the metrics
# as percentages rounded to one decimal. Then draw a grouped bar chart of the three metrics for the two models.
#
# Hint: for the chart, `unpivot` the summary with `index="model"` to get one row per model and metric.

# %% [exercise] Before and after
after = evaluate(model, "LoRA fine-tuned")
results = pl.concat([baseline, after])
table = summarize(results).with_columns(pl.col("exec_acc", "exact_match", "valid_sql").mul(100).round(1))
print(table)
long = table.unpivot(on=["exec_acc", "exact_match", "valid_sql"], index="model", variable_name="metric", value_name="percent")
fig = px.bar(long, x="metric", y="percent", color="model", barmode="group", title="Before and after fine-tuning")
fig.show()

# %% [markdown]
# Compare the three metrics. `valid_sql` says how often the output runs at all, `exec_acc` how often it
# returns the right rows, and `exact_match` how often the text agrees after normalization. Execution accuracy is the
# one to trust: it is the only metric that credits a correct query written in a different style.
#
# What to expect: the base model usually already writes runnable SQL, so `valid_sql` starts high. The gain from
# fine-tuning should show up mostly in `exec_acc` and `exact_match`, because the model has picked up this
# dataset's habits (lowercase text values, double quotes, the aggregate each question implies). That is an
# expectation, not a promise. Your own numbers are the result.
#
# This is a small test set, so differences of a few points are within noise. Treat a change of that size as
# "about the same", and a large gap as real.

# %% [markdown]
# ## 10. Failure analysis
#
# A single accuracy number does not tell you what to fix. Sort the misses into types.
#
# Write `error_type(gold, pred, error)` for a prediction that did **not** match. Return one of:
#
# - `"no SQL"` if the query was empty;
# - `"wrong column"` or `"wrong table"` if the error says `no such column` or `no such table`;
# - `"syntax error"` for errors that mention `syntax error`, `incomplete input` or `unrecognized token`;
# - `"other error"` for any remaining error;
# - for a query that ran but returned the wrong rows: `"wrong aggregation"` if it uses a different set of
#   aggregate functions (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`) than the gold query, `"wrong value"` if it
#   compares against different text or numbers (hint: the `literals` function from section 5), and `"wrong result"`
#   for everything else.
#
# Add an `error_type` column to `results` (`"correct"` where `exec_match` is true), then count the types per model
# and pivot so each model is a column.

# %% [exercise] Classify the failures
AGGREGATES = re.compile(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", re.I)


def error_type(gold, pred, error):
    if error == "empty query":
        return "no SQL"
    if error:
        if "no such column" in error:
            return "wrong column"
        if "no such table" in error:
            return "wrong table"
        if any(s in error for s in ("syntax error", "incomplete input", "unrecognized token")):
            return "syntax error"
        return "other error"
    aggregates = lambda sql: sorted(a.upper() for a in AGGREGATES.findall(sql))
    if aggregates(gold) != aggregates(pred):
        return "wrong aggregation"
    values = lambda sql: sorted(str(v) for part in literals(sql) for v in part)
    if values(gold) != values(pred):
        return "wrong value"
    return "wrong result"


types = [
    "correct" if ok else error_type(g, p, e)
    for ok, g, p, e in zip(results["exec_match"], results["gold"], results["pred"], results["error"])
]
results = results.with_columns(pl.Series("error_type", types))
(
    results.group_by("model", "error_type")
    .len()
    .pivot(on="model", index="error_type", values="len")
    .fill_null(0)
    .sort("error_type")
)

# %% [markdown]
# Now read some failures yourself. Counts say *how often*; the examples say *why*. Show the questions, the gold
# SQL, the model's SQL and the error type for five misses of the fine-tuned model.

# %%
results.filter((pl.col("model") == "LoRA fine-tuned") & ~pl.col("exec_match")).select(
    "question", "gold", "pred", "error_type"
).head(5)

# %% [markdown]
# Some misses will be real model mistakes. Others will be arguable: a correct query written in a way that
# our synthetic rows cannot tell apart from a wrong one (or the reverse). This is why teams check a sample by
# hand and why benchmarks such as Spider and BIRD use real databases with many rows.

# %% [markdown]
# ## 11. Save and merge the adapter
#
# The adapter is small, so save it first. Anyone can load it on top of the base model.
#
# Write the adapter and the tokenizer to `sql-lora-adapter` with `model.save_pretrained(...)` and
# `tok.save_pretrained(...)`, and print the size of the weights file `adapter_model.safetensors` in MB.
#
# Then **merge**: `model.merge_and_unload()` adds `(alpha / r) * B @ A` into each `W` and returns a plain
# model that needs no `peft` to run. Save it to `sql-lora-merged`, reload it with `AutoModelForCausalLM`,
# and check it still behaves: evaluate the first 8 test examples and count how many predictions equal those in `after`.
#
# Do the merge last: after `merge_and_unload()` the adapter wrapper in `model` is no longer usable.

# %% [exercise] Save, merge and reload
ADAPTER_DIR = Path("sql-lora-adapter")
MERGED_DIR = Path("sql-lora-merged")

model.save_pretrained(ADAPTER_DIR)
tok.save_pretrained(ADAPTER_DIR)
print(f"adapter weights: {(ADAPTER_DIR / 'adapter_model.safetensors').stat().st_size / 1e6:.1f} MB")

merged = model.merge_and_unload()
merged.save_pretrained(MERGED_DIR)
tok.save_pretrained(MERGED_DIR)
reloaded = AutoModelForCausalLM.from_pretrained(MERGED_DIR, dtype=torch.float32).to(DEVICE)
check = evaluate(reloaded, "merged, reloaded", eval_df.head(8))
print("same SQL as the adapter model:", (check["pred"] == after["pred"].head(8)).sum(), "of", check.height)

# %% [markdown]
# To use the adapter later without merging, load the base model and attach it:
#
# ```python
# from peft import PeftModel
# base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
# model = PeftModel.from_pretrained(base, "sql-lora-adapter")
# ```
#
# A merged model that differs on a rare example is not a bug. Adding the update into the weights changes the
# floating-point rounding slightly, and with greedy decoding a tiny change can flip a close call between two tokens.

# %% [markdown]
# ## 12. Go further
#
# No solutions for these: they are yours to explore.
#
# - **QLoRA.** Load the base model in 4-bit with `BitsAndBytesConfig` (NF4) and train the same adapter on top.
#   Memory drops a lot, which lets you try a bigger model on the same T4. Compare memory use, speed and accuracy.
# - **A bigger model.** Swap `MODEL` for `Qwen/Qwen3-1.7B` (or another instruct model whose layers are named like
#   Qwen's) and keep everything else. How much of the remaining error is capacity, and how much is data?
#   Newer Qwen models (the 3.5 family) mix in different layer types, so read the model card and the layer
#   names before you reuse `target_modules`.
# - **Tune LoRA.** Sweep `r` (4, 8, 16, 64) and the set of `target_modules`. Plot execution accuracy against the
#   number of trainable parameters. Where do the returns flatten?
# - **Real benchmarks.** [Spider](https://yale-lily.github.io/spider) and [BIRD](https://bird-bench.github.io)
#   ship real databases and harder questions. Run your model on a Spider dev subset with its official
#   evaluation script and compare it to your synthetic-row score.
# - **Reward the result.** Use TRL's `GRPOTrainer` with a reward that runs the generated SQL and checks the
#   rows, so the model is trained on exactly the metric you care about.
# - **Self-repair.** When a query fails with a SQLite error, feed the error message back to the model and let
#   it try once more. How many of the "wrong column" failures does that fix?
