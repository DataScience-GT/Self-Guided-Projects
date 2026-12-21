# %% [markdown]
# # Should You Use an LLM? Building an Eval for Intent Classification
# **Author:** Data Science @ Georgia Tech
#
# **Level:** Advanced · **Time:** about 3 hours · **Runs on:** free Colab GPU (recommended) or a laptop CPU with a small eval set
#
# **Dataset:** [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) (13,083 customer-service messages from an online bank, each labelled with one of 77 intents; [paper](https://arxiv.org/abs/2003.04807)).
#
# Sooner or later every team that handles text asks: "Should we just use an LLM for this?" Sometimes the
# answer is yes. Sometimes a small embedding model and a logistic regression do the same job faster and
# cheaper. You cannot tell by gut feeling, so in this project you will measure. You will build a fixed eval
# set and a small harness, then run three approaches through it:
#
# 1. A baseline: sentence embeddings plus logistic regression, trained on only 8 labelled examples per intent.
# 2. A small open LLM used zero-shot: no examples, just the list of intents.
# 3. The same LLM used few-shot: the same 8 examples per intent, pasted into the prompt.
#
# Everything runs locally on open models. There are no API keys and nothing to pay for.
#
# **You will practice:** seeded and stratified eval sets, sentence embeddings, chat templates, scoring label
# options with log-probabilities, KV-cache reuse, accuracy / macro-F1 / confidence intervals, confusion and
# disagreement analysis, prompt sensitivity, and learning curves.
#
# Each exercise has an empty cell for your code. Try it yourself first, then open the solution toggle below it.

# %%
import time

import numpy as np
import plotly.express as px
import polars as pl
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 7
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)

# %% [markdown]
# ## 1. The data
#
# BANKING77 has 77 intents, such as `card_arrival` and `exchange_rate`. That is a lot for a first experiment,
# and some intents overlap in meaning (for example `lost_or_stolen_card` and `compromised_card`). A small model
# would struggle with those for reasons unrelated to the question we care about. So we start with **10 intents
# that are easy to tell apart by reading their names**. The full 77 is a "Go further" task.
#
# The keys below are BANKING77's label ids. Run the cell, then load the data.

# %%
INTENTS = {
    0: "activate_my_card",
    1: "age_limit",
    18: "card_swallowed",
    21: "change_pin",
    24: "country_support",
    32: "exchange_rate",
    41: "lost_or_stolen_card",
    52: "request_refund",
    55: "terminate_account",
    63: "transaction_charged_twice",
}
LABELS = list(INTENTS.values())

# %% [markdown]
# The dataset is stored as two Parquet files on the Hugging Face Hub, and Polars can read a Parquet file straight
# from a URL:
#
# `https://huggingface.co/datasets/PolyAI/banking77/resolve/main/data/train-00000-of-00001.parquet`
#
# (and the same with `test` instead of `train`).
#
# Write a function `load(split)` that reads one split, keeps only the rows whose `label` is one of our 10 ids,
# and returns a DataFrame with two columns: `text` and `intent` (the intent *name*, not the id).
# Hint: `replace_strict` maps values through a dict.
#
# Then build `train` and `test`, and print how many rows each intent has in each.

# %% [exercise] Load the 10 intents
BASE = "https://huggingface.co/datasets/PolyAI/banking77/resolve/main/data/"


def load(split):
    return (
        pl.read_parquet(f"{BASE}{split}-00000-of-00001.parquet")
        .filter(pl.col("label").is_in(list(INTENTS)))
        .with_columns(pl.col("label").replace_strict(INTENTS).alias("intent"))
        .select("text", "intent")
    )


train, test = load("train"), load("test")
counts = (
    train.group_by("intent").len().rename({"len": "train"})
    .join(test.group_by("intent").len().rename({"len": "test"}), on="intent")
    .sort("intent")
)
counts

# %% [markdown]
# ## 2. A fixed eval set, and very little training data
#
# Two rules make an eval worth trusting:
#
# - **Fix it.** Every approach is scored on the *same* examples, chosen with a seed, so a difference between two
#   rows of a results table is a real difference and not a different draw.
# - **Keep it clean.** Nothing in the eval set may be used to train a model, write a prompt, or pick a setting.
#   Otherwise you are measuring how well you fitted the eval set, not how well the approach works.
#
# We also imitate a common situation: you have a few labelled examples, not thousands. Build two DataFrames:
#
# - `support`: **8 random examples per intent** from `train` (80 rows, shuffled). This is *all* the labelled data
#   the main comparison may use. (Section 11 asks what happens with more.)
# - `evalset`: `EVAL_PER_INTENT` random examples per intent from `test`, shuffled.
#
# Use `.sample(..., seed=SEED)` and `partition_by("intent")`. Finally, check that no text appears in both sets.

# %%
SHOTS = 8
EVAL_PER_INTENT = 40  # smoke: EVAL_PER_INTENT = 5

# %% [exercise] Build the support set and the eval set
support = (
    pl.concat(g.sample(SHOTS, seed=SEED) for g in train.partition_by("intent"))
    .sample(fraction=1, shuffle=True, seed=SEED)
)
evalset = (
    pl.concat(g.sample(EVAL_PER_INTENT, seed=SEED) for g in test.partition_by("intent"))
    .sample(fraction=1, shuffle=True, seed=SEED)
)
print("support:", support.height, "eval:", evalset.height)
print("texts in both:", support.join(evalset, on="text", how="semi").height)
evalset.head(5)

# %% [markdown]
# ## 3. An eval harness
#
# Before any model, build the thing that judges models. Write `evaluate(predict, name)`. Here `predict` is *any*
# function that takes a list of texts and returns a list of intent names, so the same harness can score a
# scikit-learn model, an LLM, or an API call. It runs `predict` on `evalset` and returns a dict with these keys:
#
# - `name`
# - `accuracy`, and `ci95`: the half-width of a rough 95% confidence interval, `1.96 * sqrt(acc * (1 - acc) / n)`
# - `macro_f1`: F1 averaged over the intents, so every intent counts equally
# - `ms_per_example`: average milliseconds per example
# - `per_intent`: a Polars DataFrame with `precision`, `recall`, `f1` and `support` for each intent
# - `pred`: the list of predictions
#
# Hint: `precision_recall_fscore_support(truth, pred, labels=LABELS, average=None, zero_division=0)` from
# scikit-learn returns the per-intent numbers as arrays.
#
# Two details matter. Call `predict` once on a couple of texts *before* the timer starts, because the first call
# often pays one-off setup costs. And keep `ci95` in mind when you read results: with a few hundred examples,
# accuracy is only known to within a few points, so a gap smaller than that is noise.
#
# Test it on a predictor that cannot be good: always answer `"age_limit"`. A balanced eval set should give an
# accuracy of exactly `1 / 10`.

# %% [exercise] The eval harness
def evaluate(predict, name):
    texts, truth = evalset["text"].to_list(), evalset["intent"].to_list()
    predict(texts[:2])  # warm-up, outside the timer
    start = time.perf_counter()
    pred = predict(texts)
    ms = (time.perf_counter() - start) / len(texts) * 1000

    precision, recall, f1, n = precision_recall_fscore_support(
        truth, pred, labels=LABELS, average=None, zero_division=0
    )
    acc = float(np.mean(np.array(truth) == np.array(pred)))
    return {
        "name": name,
        "accuracy": acc,
        "ci95": 1.96 * (acc * (1 - acc) / len(truth)) ** 0.5,
        "macro_f1": float(f1.mean()),
        "ms_per_example": ms,
        "per_intent": pl.DataFrame(
            {"intent": LABELS, "precision": precision, "recall": recall, "f1": f1, "support": n}
        ),
        "pred": pred,
    }


floor = evaluate(lambda texts: ["age_limit"] * len(texts), "always age_limit")
print(floor["accuracy"], floor["macro_f1"])

# %% [markdown]
# A small helper to print one line per result. Run it as is.

# %%
def show(r):
    mass = f", option mass {r['option_mass']:.2f}" if "option_mass" in r else ""
    print(f"{r['name']}: accuracy {r['accuracy']:.3f} +/- {r['ci95']:.3f}, macro-F1 {r['macro_f1']:.3f}, "
          f"{r['ms_per_example']:.0f} ms/example{mass}")

# %% [markdown]
# ## 4. Baseline: embeddings plus logistic regression
#
# A sentence-embedding model turns a message into a vector so that messages with similar meaning end up close
# together. A logistic regression can then draw boundaries between the intents using just our 80 labelled examples.
# This is cheap: the embedding model has about 22 million parameters, and the classifier is a single linear layer.
#
# Build it:
#
# 1. Load `sentence-transformers/all-MiniLM-L6-v2` with `SentenceTransformer`.
# 2. Write `embed(texts)` that returns normalized embeddings as a NumPy array (`normalize_embeddings=True`).
# 3. Fit a `LogisticRegression(max_iter=1000)` on the embeddings of `support`. Keep the default settings: do not
#    tune anything on the eval set.
# 4. Write `predict_baseline(texts)` that returns a list of intent names, and run it through `evaluate`.
#
# Print the one-line result with `show` and look at the per-intent table.

# %% [exercise] The baseline
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)


def embed(texts):
    return embedder.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)


clf = LogisticRegression(max_iter=1000).fit(embed(support["text"]), support["intent"].to_list())


def predict_baseline(texts):
    return clf.predict(embed(texts)).tolist()


baseline = evaluate(predict_baseline, "MiniLM + logistic regression")
show(baseline)
baseline["per_intent"]

# %% [markdown]
# ## 5. A small LLM as a classifier
#
# Now the LLM. The usual way to use one is to let it write an answer and then parse the text. That is fragile:
# it may reply "I think this is about a lost card!", or invent an intent that is not on your list.
#
# A sturdier way is to **score the options**. Ask the model to answer with the intent name, then look at the
# probability it assigns to the *first token* of each option at the position where the answer starts. The option
# with the highest log-probability wins. The output is always a valid intent, there is nothing to parse, and you
# get a score for every option for free.
#
# We use [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B): about 600 million parameters, open, ungated, and
# small enough for a CPU. It is also a plain text-only transformer with an ordinary KV cache, which the cache trick
# below relies on. Newer small models exist (see "Go further"). (Hugging Face may print a warning about an
# `HF_TOKEN`. You do not need one.)
#
# Load the tokenizer and model in `float32`, move the model to `DEVICE`, and put it in eval mode. Then print how
# many parameters it has.
#
# **Thinking mode.** Qwen3 models can write a long chain of thought inside `<think>...</think>` before they answer.
# For scoring we want the answer to start *immediately*. The chat template takes `enable_thinking=False` for this.
# Render the same short chat with `enable_thinking=True` and `False` and compare the two prompts. What does the
# `False` version add after `<|im_start|>assistant`?

# %% [exercise] Load the LLM and look at its chat template
MODEL_ID = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).to(DEVICE).eval()
LLM_PARAMS_M = sum(p.numel() for p in model.parameters()) / 1e6
print(f"{MODEL_ID}: {LLM_PARAMS_M:.0f}M parameters on {DEVICE}")

messages = [{"role": "user", "content": "Where is my card?"}]
for thinking in (True, False):
    print(f"--- enable_thinking={thinking}")
    print(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking))

# %% [markdown]
# With `enable_thinking=False` the template adds an empty `<think>` block, which tells the model its thinking is
# already over. The next token it predicts is the first token of the answer. That is the position we read.
#
# Next, the options. Show the model human-readable names (`lost or stolen card`, not `lost_or_stolen_card`).
# Build `LABEL_TEXT`, a dict from each intent to its readable name. Then find the **first token id** of each
# readable name and check that all ten are different, because if two options began with the same token we could
# not tell them apart by that token. Print each name next to its first token.

# %% [exercise] First token of every option
LABEL_TEXT = {name: name.replace("_", " ") for name in LABELS}
FIRST_IDS = [tok(LABEL_TEXT[name], add_special_tokens=False).input_ids[0] for name in LABELS]
assert len(set(FIRST_IDS)) == len(LABELS), "two intents start with the same token"
pl.DataFrame({"intent": LABELS, "first_token": [tok.decode(i) for i in FIRST_IDS]})

# %% [markdown]
# ### Reusing the prompt
#
# Our few-shot prompt will hold 80 examples, and it is the same for every message. Running it through the model
# again for each message would be wasteful. Instead we run the shared part (everything before the message) **once**
# and keep the model's attention keys and values, its **KV cache**. For each message we then process only the
# new tokens, read the scores, and `crop` the cache back to the shared part.
#
# The class below does this for any prompt. It takes `make_messages(query)`, a function that returns the chat
# messages for one query. It renders the chat template once with a placeholder where the query goes, splits the
# text at the placeholder, and caches the part before it.
#
# Read it, then complete `scores`, `predict` and `evaluate_llm`:
#
# - `scores(text)` returns a NumPy array with the log-probability of each option's first token (use
#   `torch.log_softmax` on the logits of the *last* position, then index with `FIRST_IDS`).
# - `predict(texts)` returns the intent name with the highest score for each text. It also saves `self.mass`: the
#   average probability the model puts on the ten options (`exp` of the scores, summed, then averaged over texts).
#   You will see why this number matters in a moment.
# - `evaluate_llm(scorer, name)` calls `evaluate` and adds `scorer.mass` to the result under the key `option_mass`.
#
# Two notes on the Transformers version. From 5.24 on, the model takes the cache as `cache=` (older versions called
# it `past_key_values=`), so `requirements.txt` asks for 5.24 or newer. And `cache.crop(-n)` with a negative `n`
# removes the last `n` tokens from the cache.

# %% [exercise] Score the options with a cached prompt
class LabelScorer:
    PLACEHOLDER = "<<QUERY>>"

    def __init__(self, make_messages):
        full = tok.apply_chat_template(
            make_messages(self.PLACEHOLDER), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        self.prefix, self.suffix = full.split(self.PLACEHOLDER)
        ids = tok(self.prefix, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        self.n_prefix = ids.shape[1]
        with torch.no_grad():
            self.cache = model(ids, use_cache=True, logits_to_keep=1).past_key_values

    @torch.no_grad()
    def scores(self, text):
        ids = tok(text + self.suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(DEVICE)
        logits = model(ids, cache=self.cache, use_cache=True, logits_to_keep=1).logits[0, -1]
        self.cache.crop(-ids.shape[1])  # forget this query (a negative number removes that many tokens)
        return torch.log_softmax(logits.float(), dim=-1)[FIRST_IDS].cpu().numpy()

    def predict(self, texts):
        s = np.stack([self.scores(t) for t in texts])
        self.mass = float(np.exp(s).sum(axis=1).mean())  # average probability sitting on the ten options
        return [LABELS[i] for i in s.argmax(axis=1)]


def evaluate_llm(scorer, name):
    result = evaluate(scorer.predict, name)
    result["option_mass"] = scorer.mass
    return result


# %% [markdown]
# ## 6. Zero-shot
#
# Now write the prompt. **Wording A** is the first thing most people would write: one line about the job, the
# list of topics, the customer message, and an instruction to answer with one item from the list. (The prompt
# says "topics" instead of "intents" because it is plainer English.)
#
# Write `prompt_a(shots=None)`, which returns a `make_messages(query)` function. With `shots=None` there are no
# examples, which is zero-shot. Later you will pass `support` as `shots` for the few-shot version, so leave a hook
# for it: print each example as `Message: ...` followed by `Topic: ...`, between the topic list and the customer message.
#
# Keep the customer message near the end, so the cache covers as much of the prompt as possible.
#
# Print the rendered prompt for one message, then score the zero-shot prompt with `evaluate_llm` and `show`.

# %% [exercise] Zero-shot prompt, wording A
def topic_list():
    return "\n".join(f"- {LABEL_TEXT[name]}" for name in LABELS)


def prompt_a(shots=None):
    examples = ""
    if shots is not None:
        lines = [f"Message: {t}\nTopic: {LABEL_TEXT[i]}" for t, i in shots.iter_rows()]
        examples = "Labelled examples:\n\n" + "\n\n".join(lines) + "\n\n"

    def make_messages(query):
        content = (
            "You sort messages sent to a bank's customer support.\n\n"
            f"Topics:\n{topic_list()}\n\n"
            f"{examples}"
            f"Customer message: {query}\n\n"
            "Reply with one item from the topics list, exactly as written."
        )
        return [{"role": "user", "content": content}]

    return make_messages


zero_a = LabelScorer(prompt_a())
print(zero_a.prefix + "<MESSAGE>" + zero_a.suffix)
zero_shot_a = evaluate_llm(zero_a, "Qwen3-0.6B zero-shot (wording A)")
show(zero_shot_a)

# %% [markdown]
# Look at `option_mass`. It is the probability the model puts on your ten options at the position where its answer
# starts. If it is far below 1, the model wanted to begin its reply with something else, such as a restatement of
# the question, and the ranking among your ten options says much less about what it would have answered. An early
# draft of this notebook asked for "the name of the intent" and put only a few percent of the probability on the
# options, because the model started its reply with the word "intent". Always check the mass before you trust an
# accuracy number.
#
# ## 7. Few-shot
#
# Give the LLM the same 80 labelled examples the baseline learned from: pass `support` as `shots` to the same prompt.
# This keeps the comparison fair, since both approaches now see exactly the same labelled data.
#
# Because of the KV cache, the long prompt is processed once. Print how many tokens the shared prefix has
# (`n_prefix`), and then evaluate.

# %% [exercise] Few-shot prompt, wording A
few_a = LabelScorer(prompt_a(support))
print("shared prefix:", few_a.n_prefix, "tokens")
few_shot_a = evaluate_llm(few_a, "Qwen3-0.6B few-shot (wording A)")
show(few_shot_a)

# %% [markdown]
# ## 8. Prompt sensitivity
#
# Small changes in wording can move an LLM's accuracy by more than the difference between two models. If you only
# ever test one prompt, you do not know whether you measured the model or the prompt.
#
# Write **wording B** with the same content but a different style:
#
# - add a system message ("You are a careful assistant at a bank's help desk.")
# - ask the question first, with the message in quotes: `A customer wrote: "..."`, then "Which topic are they
#   asking about? Choose one of: ..."
# - list the options in **reverse** order, separated by commas
# - format examples as `"message" -> topic`, and put them before everything else
#
# Evaluate B zero-shot and few-shot with `evaluate_llm`. Then compute, for zero-shot and for few-shot, the
# **spread**: the difference in accuracy between the two wordings. Compare that spread with `ci95`, and check
# `option_mass` too.
#
# One rule: do not pick whichever wording scores higher on `evalset` and report only that. You would be tuning on
# your test data. Report both, or choose before you look.

# %% [exercise] Prompt wording B
def prompt_b(shots=None):
    topics = ", ".join(LABEL_TEXT[name] for name in reversed(LABELS))
    examples = ""
    if shots is not None:
        lines = [f'"{t}" -> {LABEL_TEXT[i]}' for t, i in shots.iter_rows()]
        examples = "Past messages and their topics:\n" + "\n".join(lines) + "\n\n"

    def make_messages(query):
        return [
            {"role": "system", "content": "You are a careful assistant at a bank's help desk."},
            {
                "role": "user",
                "content": (
                    f"{examples}"
                    f'A customer wrote: "{query}"\n\n'
                    f"Which topic are they asking about? Choose one of: {topics}. Answer with the topic only."
                ),
            },
        ]

    return make_messages


zero_shot_b = evaluate_llm(LabelScorer(prompt_b()), "Qwen3-0.6B zero-shot (wording B)")
few_shot_b = evaluate_llm(LabelScorer(prompt_b(support)), "Qwen3-0.6B few-shot (wording B)")
for kind, a, b in [("zero-shot", zero_shot_a, zero_shot_b), ("few-shot", few_shot_a, few_shot_b)]:
    show(b)
    print(f"  {kind} spread between wordings: {abs(a['accuracy'] - b['accuracy']):.3f} (ci95 {a['ci95']:.3f})")

# %% [markdown]
# ## 9. Compare everything
#
# Put all the results in one Polars table, one row per approach, with these columns:
# `approach`, `accuracy`, `ci95`, `macro_f1`, `option_mass` (null for non-LLMs), `ms_per_example`, `params_m`
# (millions of parameters) and `hours_per_1M_messages` (how long one million messages would take at that latency,
# on this machine). Round the numbers and sort by accuracy. For the baseline, count parameters with
# `sum(p.numel() for p in embedder.parameters())`.
#
# Then draw a scatter plot of accuracy against latency, with latency on a log axis (leave out the floor, whose
# latency is about zero). The approach that suits you sits somewhere on that chart. It is rarely the top-left
# corner, because that corner is usually empty.

# %% [exercise] One table for all approaches
RESULTS = {
    "floor": floor,
    "baseline": baseline,
    "zero_a": zero_shot_a,
    "few_a": few_shot_a,
    "zero_b": zero_shot_b,
    "few_b": few_shot_b,
}
PARAMS_M = {
    "floor": 0.0,
    "baseline": sum(p.numel() for p in embedder.parameters()) / 1e6,
}
table = pl.DataFrame(
    [
        {
            "approach": r["name"],
            "accuracy": r["accuracy"],
            "ci95": r["ci95"],
            "macro_f1": r["macro_f1"],
            "option_mass": r.get("option_mass"),
            "ms_per_example": r["ms_per_example"],
            "params_m": PARAMS_M.get(key, LLM_PARAMS_M),
            "hours_per_1M_messages": r["ms_per_example"] * 1e6 / 3.6e6,
        }
        for key, r in RESULTS.items()
    ]
).with_columns(pl.col(pl.Float64).round(3)).sort("accuracy", descending=True)
fig = px.scatter(table.filter(pl.col("params_m") > 0), x="ms_per_example", y="accuracy", text="approach", log_x=True,
                 title="Accuracy vs latency (each dot is one approach)")
fig.update_traces(textposition="top center")
fig.show()
table

# %% [markdown]
# ## 10. Where does each approach go wrong?
#
# An accuracy number says *how often* a model is wrong, not *how*. Use Polars on the predictions to find out.
# First collect everything in one frame: `preds` is `evalset` plus one column per approach holding its prediction
# (use the keys of `RESULTS` as column names).
#
# Then answer three questions about the few-shot LLM (`few_a`) and the baseline:
#
# 1. Which pairs of intents does the few-shot LLM confuse most? (`group_by("intent", "few_a")` on the wrong rows)
# 2. Do the two approaches fail on the *same* messages? Cross-tabulate "baseline right" against "LLM right".
# 3. What do the messages that fool both look like? Print some of them.
#
# Finish with a confusion matrix for the LLM as a Polars table, one row per true intent, one column per
# predicted intent. Hint: build the full grid of intent pairs first so that pairs that never occur still show up
# as 0, then `pivot`.

# %% [exercise] Confusion and disagreement analysis
preds = evalset.with_columns([pl.Series(key, r["pred"]) for key, r in RESULTS.items()])

pairs = (
    preds.filter(pl.col("intent") != pl.col("few_a"))
    .group_by("intent", "few_a").len()
    .sort("len", descending=True)
    .rename({"few_a": "predicted"})
)
print(pairs.head(8))

agreement = (
    preds.group_by(
        (pl.col("intent") == pl.col("baseline")).alias("baseline_right"),
        (pl.col("intent") == pl.col("few_a")).alias("llm_right"),
    )
    .len()
    .sort("baseline_right", "llm_right")
)
print(agreement)

both_wrong = preds.filter((pl.col("intent") != pl.col("baseline")) & (pl.col("intent") != pl.col("few_a")))
print(both_wrong.select("text", "intent", "baseline", "few_a").head(8))

grid = pl.DataFrame({"intent": LABELS}).join(pl.DataFrame({"few_a": LABELS}), how="cross")
confusion = (
    grid.join(preds.group_by("intent", "few_a").len(), on=["intent", "few_a"], how="left")
    .with_columns(pl.col("len").fill_null(0))
    .pivot(on="few_a", index="intent", values="len")
)
confusion

# %% [markdown]
# Before you move on, read the messages in `both_wrong`. For each one, ask whether the models are wrong or the label
# is debatable. Real datasets contain both.
#
# ## 11. How much labelled data does the baseline need?
#
# The LLM zero-shot uses **no** labelled data. The baseline used 8 examples per intent. What if you had 1, or 32?
# This is the real question behind "should we use an LLM": at what point does a little labelled data make the cheap
# model good enough?
#
# Compute a **learning curve** for the baseline. For each `k` in `[1, 2, 4, 8, 16, 32]`, draw `k` examples per
# intent from `train`, fit the same logistic regression on their embeddings, and score it on `evalset`. Repeat with
# 5 different seeds for each `k` and keep the mean and standard deviation of the accuracy.
#
# Embed all of `train` and all of `evalset` once, up front, so each fit is nearly instant. Then draw a line chart
# of mean accuracy against `k` (log x axis) and add a horizontal line for the zero-shot LLM and for the few-shot LLM.

# %% [exercise] Learning curve for the baseline
train_x, eval_x = embed(train["text"]), embed(evalset["text"])
train_y, eval_y = train["intent"].to_numpy(), evalset["intent"].to_numpy()
indexed = train.with_row_index().partition_by("intent")

rows = []
for k in [1, 2, 4, 8, 16, 32]:
    for seed in range(5):
        idx = pl.concat(g.sample(k, seed=seed) for g in indexed)["index"].to_numpy()
        fitted = LogisticRegression(max_iter=1000).fit(train_x[idx], train_y[idx])
        rows.append({"k": k, "seed": seed, "accuracy": float(fitted.score(eval_x, eval_y))})

curve = pl.DataFrame(rows).group_by("k").agg(
    pl.col("accuracy").mean().alias("mean"), pl.col("accuracy").std().alias("std")
).sort("k")
fig = px.line(curve, x="k", y="mean", error_y="std", markers=True, log_x=True,
              title="Baseline accuracy vs labelled examples per intent")
fig.add_hline(y=zero_shot_a["accuracy"], line_dash="dot", annotation_text="LLM zero-shot (A)")
fig.add_hline(y=few_shot_a["accuracy"], line_dash="dash", annotation_text="LLM few-shot (A, 8 per intent)")
fig.show()
curve

# %% [markdown]
# ## 12. So, should you use an LLM?
#
# Read your own tables and charts before you read this. The notes below are the questions to ask, not the answer
# for your data.
#
# - **Is the accuracy gap bigger than the noise?** Compare it with `ci95` and with the spread between wordings.
# - **What does a wrong answer cost?** Look at the per-intent tables. One intent with poor recall may matter more
#   than a high average.
# - **How much labelled data can you get?** The learning curve shows where a cheap model catches up. If you can
#   label a few hundred examples in an afternoon, that often settles it.
# - **How fast and how often?** `hours_per_1M_messages` turns latency into volume. Multiply it by what an hour of
#   your hardware costs. Latency that is fine for 1,000 messages a day may not be fine for 10 million.
# - **How often do the labels change?** An LLM with a prompt can take a new intent in minutes. A trained classifier
#   needs fresh labelled data and a retrain. This is where an LLM earns its cost.
# - **Do you have no labels at all?** Then zero-shot is the only thing you can run today, and an LLM is a good way
#   to start collecting labels to train a cheaper model later.
#
# An LLM is a good choice when labels are scarce or change often, or the task needs open-ended reading. A small
# trained model is a good choice when labels are stable, you have some data, volume is high, or latency is tight.
# Whichever you pick, the habit to keep is the one you just practised: fix an eval set, measure, and read the
# error analysis before you trust a number.

# %% [markdown]
# ## 13. Go further
#
# No solutions for these: they are yours to explore.
#
# - **All 77 intents.** Our first-token trick breaks when two intents start with the same token. With the Qwen3
#   tokenizer, the 77 readable names have only 43 different first tokens, and 10 of them start with `card`. Score the
#   full label instead: sum the log-probabilities of every token in the option, with the KV cache shared across
#   options. Also, 77 x 8 examples will not fit comfortably in a small prompt. Try retrieving only the nearest few
#   examples for each message using the embeddings you already have.
# - **A bigger model.** Swap `MODEL_ID` for `Qwen/Qwen3-1.7B`, or for `Qwen/Qwen3-4B-Instruct-2507` on a Colab GPU
#   (check whether its chat template accepts `enable_thinking`). Plot accuracy against parameters. Where does the
#   LLM overtake the baseline, and does the latency still make sense?
# - **A newer small model.** `Qwen/Qwen3.5-0.8B` is newer. Its config mixes linear-attention and full-attention layers
#   and its architecture is a multimodal one, so check how its chat template and cache behave before you reuse
#   `LabelScorer` as it is.
# - **An API model.** Send the same messages to a hosted model through its API and run it through `evaluate`. You will
#   need to write a `predict` that parses text replies and decide what to do when the reply is not a valid intent.
#   Track the real cost per thousand messages.
# - **Confidence and fallback.** The scores you computed for free tell you how sure the model is. Add a rule that
#   sends low-confidence messages to a human, and plot accuracy against the share of messages the machine handles.
# - **Calibration.** Small models often prefer some options regardless of the message. Estimate that bias by scoring
#   an empty or meaningless message, subtract it from the scores, and see if accuracy improves.
# - **LLM-as-judge pitfalls.** When answers are free text, people often use a second LLM to grade them. The paper
#   "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" describes three biases: judges favour longer answers,
#   favour whichever answer comes first, and favour answers written by themselves. Before you trust a judge, run it
#   through the same kind of eval you built here: score it against human labels on a held-out set, and swap the order
#   of the options to see if its verdict flips.
