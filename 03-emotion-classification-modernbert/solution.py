# %% [markdown]
# # Emotion Classification: TF-IDF Baseline vs Fine-Tuned ModernBERT
# **Author:** Data Science @ Georgia Tech
#
# **Level:** Intermediate · **Time:** about 3 hours · **Runs on:** free Colab with a T4 GPU (sections 1 to 7 also run on a laptop)
#
# **Dataset:** [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) (20,000 English tweets, each labelled with one of six emotions). We use its `split` version: 16,000 training, 2,000 validation and 2,000 test tweets.
# **Model:** [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), an encoder model from late 2024 that updates BERT with faster attention and a much longer context window.
#
# Welcome! Can a model that reads whole sentences beat one that only counts words? In this project you will find
# out. You will build a fast TF-IDF baseline, fine-tune ModernBERT on the same tweets, and compare the two fairly:
# same split, same metric, same test set. Then you will read the mistakes the model is most sure about and try it on
# sentences you write yourself.
#
# **You will practice:** Polars for loading and wrangling, TF-IDF and logistic regression, macro-F1 and confusion
# matrices, tokenizers, the Hugging Face `Trainer`, error analysis, and inference with a `pipeline`.
#
# **Before you start:** fine-tuning needs a GPU. The Colab link opens this notebook on a T4 GPU. If you opened it
# another way, choose Runtime > Change runtime type > T4 GPU before running anything: changing it later restarts
# the runtime and you lose your variables. No GPU? Sections 1 to 7 still work, and
# section 8 has a `LIMIT` setting that lets you try the whole pipeline on a small slice of the data.
#
# Each exercise has an empty cell for your code. Try it yourself first, then open the solution toggle below it.

# %% [markdown]
# ## 1. Load the data
#
# The dataset sits on the Hugging Face Hub as three Parquet files. Polars can read a Parquet file straight from a URL,
# so we do not need the `datasets` library yet. We will use Polars for all loading and wrangling, and convert to
# another format only where a library asks for it.
#
# Import `plotly.express` as `px` and `polars` as `pl`. Read the three files into `train`, `val` and `test`, print the
# shape of each, and show the first 5 rows of `train`.
#
# The base URL is `https://huggingface.co/datasets/dair-ai/emotion/resolve/main/split`, and the files are
# `train-00000-of-00001.parquet`, `validation-00000-of-00001.parquet` and `test-00000-of-00001.parquet`.

# %% [exercise] Import libraries and read the data
import plotly.express as px
import polars as pl

BASE = "https://huggingface.co/datasets/dair-ai/emotion/resolve/main/split"
train = pl.read_parquet(f"{BASE}/train-00000-of-00001.parquet")
val = pl.read_parquet(f"{BASE}/validation-00000-of-00001.parquet")
test = pl.read_parquet(f"{BASE}/test-00000-of-00001.parquet")

print("train", train.shape, "val", val.shape, "test", test.shape)
train.head()

# %% [markdown]
# ## 2. Name the labels
#
# Each tweet has a `text` and an integer `label` from 0 to 5. Integers are easy for models and hard for people, so
# let's attach names. The dataset card lists them in this order: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`.
# Check the order against the card yourself. A swapped label list would quietly ruin every chart that follows.
#
# Make a list `LABELS` and a dict `ID2LABEL` (id to name). Then add a `label_name` column to all three DataFrames
# with `replace_strict`, and look at 5 random training tweets with `train.sample(5, seed=0)`.
#
# Hint: `pl.col("label").replace_strict(mapping, return_dtype=pl.String)`.

# %% [exercise] Add label names
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
ID2LABEL = dict(enumerate(LABELS))

train, val, test = (
    d.with_columns(pl.col("label").replace_strict(ID2LABEL, return_dtype=pl.String).alias("label_name"))
    for d in (train, val, test)
)
train.sample(5, seed=0)

# %% [markdown]
# ## 3. Class balance
#
# Before modelling, count how many tweets each emotion has in `train`. Build a DataFrame `balance` with one row per
# `label_name`, the count `n` and its `share` of the whole, sorted from most to least common. Draw a bar chart, and
# print the accuracy you would get by always predicting the most common class.

# %% [exercise] How balanced are the labels?
balance = (
    train.group_by("label_name")
    .agg(pl.len().alias("n"))
    .with_columns((pl.col("n") / pl.col("n").sum()).alias("share"))
    .sort("n", descending=True)
)
print(balance)
print("always predicting the biggest class scores:", round(balance["share"].max(), 3))

fig = px.bar(balance, x="label_name", y="n", text_auto=True, title="Training tweets per emotion")
fig.show()

# %% [markdown]
# The classes are far from equal. `joy` and `sadness` together make up about 63% of the tweets, while `surprise`
# has only 3.6%. A model that always answered `joy` would already be right 33.5% of the time, so accuracy alone
# flatters a model that ignores the small classes. That is why we will track macro-F1. The validation and test sets
# have almost the same mix as training. We come back to imbalance in section 12.

# %% [markdown]
# ## 4. How long are the tweets?
#
# Length matters later, when we feed text to a transformer. Add an `n_words` column to all three DataFrames (split
# the text on spaces and count the pieces). Print a summary of `n_words` for `train`, draw a histogram, and draw a box
# plot of `n_words` for each emotion.
#
# Hint: `pl.col("text").str.split(" ").list.len()`.

# %% [exercise] Words per tweet
train, val, test = (
    d.with_columns(pl.col("text").str.split(" ").list.len().alias("n_words"))
    for d in (train, val, test)
)

print(train.select("n_words").describe())
px.histogram(train, x="n_words", nbins=40, title="Words per tweet").show()
px.box(train, x="label_name", y="n_words", title="Words per tweet, by emotion").show()

# %% [markdown]
# Tweets are short: the median has 17 words and the longest has 66. Length also barely changes between emotions
# (the mean runs from about 18 words for `sadness` to about 21 for `love`), so length is not a shortcut the model
# could use to guess the label.

# %% [markdown]
# ## 5. Can we trust the splits?
#
# Two problems quietly inflate scores on text data. **Leakage** means the same tweet appears in both the training and
# the test set, so the model gets credit for remembering it. **Conflicting labels** means one text appears with two
# different labels, so no model can score perfectly.
#
# Check for both. A semi join is the tool for leakage: `a.join(b, on="text", how="semi")` keeps the rows of `a`
# whose `text` also appears in `b`. For the test tweets that do appear in `train`, also count how many have a
# different label there (an inner join with `suffix="_train"` puts both labels side by side). For conflicts inside
# `train`, group by `text` and count how many copies and how many distinct labels each text has.

# %% [exercise] Look for leakage and conflicting labels
print("val tweets that are also in train: ", val.join(train, on="text", how="semi").height)
print("test tweets that are also in train:", test.join(train, on="text", how="semi").height)

shared = test.join(train, on="text", how="inner", suffix="_train")
print("... of those, with a different label in train:", shared.filter(pl.col("label") != pl.col("label_train")).height)

repeated = (
    train.group_by("text")
    .agg(pl.len().alias("copies"), pl.col("label").n_unique().alias("n_labels"))
    .filter(pl.col("copies") > 1)
)
print("texts repeated inside train:", repeated.height)
print("... with conflicting labels:", repeated.filter(pl.col("n_labels") > 1).height)

# %% [markdown]
# Leakage is tiny here: 5 validation tweets and 11 test tweets also sit in `train`, about 0.5% of the test set. The
# interesting part is the last two checks. All 11 shared test tweets have a different label in `train`, and 30 of the
# 31 repeated texts inside `train` carry two labels. That suggests exact duplicates were removed from the dataset
# and only the ones whose labels disagree were kept. Either way, it is a hint that the labels are noisy: the same
# words were given two emotions, and no model can match both. Remember this in section 10.

# %% [markdown]
# ## 6. A baseline: TF-IDF and logistic regression
#
# A fancy model only means something next to a simple one. Our baseline turns each tweet into a long vector with one
# number per word or word pair. That number is **TF-IDF**: high when a word is frequent in this tweet but rare in the
# other tweets, so "furious" counts for more than "the". A **logistic regression** then learns which words push a
# tweet toward which emotion. It cannot read word order beyond pairs, but it trains quickly on a CPU.
#
# We will judge models with **macro-F1**. For each emotion, F1 combines precision and recall into one number. Macro-F1
# is the plain average of those six numbers, so a rare class like `surprise` counts as much as a common one.
# Accuracy alone can look fine while a small class is ignored.
#
# scikit-learn wants plain Python lists of strings, so this is where we convert from Polars: `df["text"].to_list()`.
#
# Build a pipeline `baseline` with `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` followed by
# `LogisticRegression(C=10, max_iter=1000)`. Fit it on the training tweets, predict the validation tweets into
# `val_pred`, and print the accuracy and the macro-F1.
#
# Hint: `f1_score(y_true, y_pred, average="macro")`. `C` is the inverse of the regularization strength: a smaller
# `C` holds the model back more. Try other values and see what happens on the validation set. Newer versions of
# scikit-learn print a `FutureWarning` that `C` will be renamed `alpha` (with `alpha = 1/C`). Your code still runs,
# so you can ignore it.

# %% [exercise] Fit the baseline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

baseline = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    LogisticRegression(C=10, max_iter=1000),
)
baseline.fit(train["text"].to_list(), train["label"].to_numpy())

val_pred = baseline.predict(val["text"].to_list())
print("accuracy:", round(accuracy_score(val["label"], val_pred), 3))
print("macro-F1:", round(f1_score(val["label"], val_pred, average="macro"), 3))

# %% [markdown]
# On the validation set the baseline gets about 0.88 accuracy and 0.845 macro-F1. Macro-F1 is lower than accuracy
# because the rare classes are harder. We picked `C=10` by trying 1, 3, 10 and 30 on the validation set. Macro-F1
# went from 0.755 to 0.825 to 0.845, and then only to 0.848 at 30, so there was little left to gain. That is what a
# validation set is for. The test set stays untouched until section 9.
#
# A single number hides which emotions go wrong. Print `classification_report` for the validation predictions (pass
# `target_names=LABELS`), then draw the **confusion matrix** as a heatmap. Normalise it by rows
# (`normalize="true"`), so each row shows what happened to the tweets of one true emotion and sums to 1.

# %% [exercise] Confusion matrix
from sklearn.metrics import classification_report, confusion_matrix

print(classification_report(val["label"], val_pred, target_names=LABELS, digits=3))

cm = confusion_matrix(val["label"], val_pred, normalize="true")
fig = px.imshow(cm, x=LABELS, y=LABELS, text_auto=".2f", color_continuous_scale="Blues",
                labels={"x": "Predicted", "y": "True", "color": "Share"},
                title="Baseline confusion matrix on validation")
fig.show()

# %% [markdown]
# Read the matrix row by row. The diagonal is the share of tweets the model got right. `sadness` and `joy` are right
# about 95% of the time. The weak rows are `surprise` (about 68% right) and `love` (about 72%), and the other cells
# show where those tweets go: a fifth of the `love` tweets are called `joy`, and the `surprise` tweets are spread over
# `joy`, `fear` and `sadness`. Those emotions sit close together in meaning, so this is the kind of mix-up we expect.
#
# The report shows a second pattern. For every class except `sadness` and `joy`, precision is higher than recall.
# The baseline is careful about predicting the rarer classes, so it misses many of them. We return to this in
# section 12.

# %% [markdown]
# ## 7. Tokenization
#
# A transformer cannot read text. It reads integer ids. A **tokenizer** cuts text into pieces called tokens, which
# are often whole words but can be word fragments, and maps each piece to an id. Every model comes with the tokenizer
# it was trained with, so always load the two together.

# %%
from transformers import AutoTokenizer

MODEL_NAME = "answerdotai/ModernBERT-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

tweet = train["text"][0]
encoded = tokenizer(tweet)
print(tweet)
print(tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
print(encoded["input_ids"])

# %% [markdown]
# Look at the tokens. A leading `Ġ` marks a token that started after a space. A rare word is cut into pieces
# (`humiliated` becomes `hum` and `iliated`), while common words stay whole. The tokenizer also wraps every tweet in
# two special tokens, `[CLS]` at the start and `[SEP]` at the end. The ids are row numbers in the model's embedding
# table.
#
# A GPU processes a batch as one rectangle, so short tweets are padded with empty positions up to the length of the
# longest one. The cost of a transformer grows with that length, so the **maximum length** we allow matters in
# two ways:
# - **Too long** wastes time and memory on padding.
# - **Too short** cuts tweets off (**truncation**), and the model never sees the end.
#
# Count the tokens of every training tweet and add them to `train` as `n_tokens`. Then, for the limits 16, 32, 48,
# 64 and 128, print the share of tweets that would be truncated, and the share of positions that would be padding
# if every tweet were padded to that limit.
#
# Hint: `tokenizer(list_of_texts)["input_ids"]` gives one list of ids per text. The padding share is
# `1 - mean(min(n_tokens, limit)) / limit`; a Series has `.clip(upper_bound=...)`.

# %% [exercise] Token lengths and truncation
train = train.with_columns(
    pl.Series("n_tokens", [len(ids) for ids in tokenizer(train["text"].to_list())["input_ids"]])
)
print(train["n_tokens"].describe())

for limit in [16, 32, 48, 64, 128]:
    truncated = (train["n_tokens"] > limit).mean()
    padding = 1 - train["n_tokens"].clip(upper_bound=limit).mean() / limit
    print(f"max length {limit:3d}: {truncated:6.2%} of tweets truncated, {padding:6.2%} of positions would be padding")

# %% [markdown]
# Tweets are a bit longer in tokens than in words (mean about 22 tokens against 19 words), and the longest has 84.
# A limit of 64 cuts only 0.17% of tweets, and only the last few tokens of each, while 32 would cut the ending
# off nearly one tweet in five. At the other extreme, padding every tweet to 128 would make more than 80% of
# the positions empty. So we use `MAX_LEN = 64`. We also will not pad everything to 64 up front: a
# `DataCollatorWithPadding` pads each batch only to its own longest tweet, which saves some of that work.

# %% [markdown]
# ## 8. Fine-tune ModernBERT
#
# ModernBERT has already read a huge amount of text. **Fine-tuning** takes that model, adds a small untrained layer
# on top with one output per emotion, and keeps training all of the weights on our labelled tweets with a small
# learning rate. The pretrained knowledge is what lets it beat a model that starts from nothing.
#
# First, a few settings. They are at the top so you can change them in one place. On a CPU, or to test your code
# quickly, lower `LIMIT` (the most rows to use from each split) and `EPOCHS`.

# %%
import torch

print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none, so training will be slow. Lower LIMIT.")

MAX_LEN = 64
EPOCHS = 3  # smoke: EPOCHS = 1
BATCH_SIZE = 32  # smoke: BATCH_SIZE = 8
LOG_EVERY = 50  # smoke: LOG_EVERY = 2
LIMIT = 16_000  # smoke: LIMIT = 96

train_s, val_s, test_s = train.head(LIMIT), val.head(LIMIT), test.head(LIMIT)
print(train_s.height, val_s.height, test_s.height)

# %% [markdown]
# The Hugging Face `Trainer` wants a `datasets.Dataset`, so here is the second place we convert from Polars:
# `Dataset.from_polars(df)`.
#
# Write a function `to_dataset(df)` that:
# 1. converts the `text` and `label` columns into a `Dataset`,
# 2. tokenizes the text with `truncation=True` and `max_length=MAX_LEN`, and drops the `text` column,
# 3. renames `label` to `labels`, the name the model expects.
#
# Do **not** pad here. Padding every tweet to `MAX_LEN` would waste work on short tweets. Instead, a
# `DataCollatorWithPadding` pads each batch only to its own longest tweet. Build one, and print the shapes of a
# batch made from the first 4 training examples.

# %% [exercise] Tokenize into datasets
from datasets import Dataset
from transformers import DataCollatorWithPadding


def to_dataset(df):
    ds = Dataset.from_polars(df.select("text", "label"))
    ds = ds.map(lambda batch: tokenizer(batch["text"], truncation=True, max_length=MAX_LEN),
                batched=True, remove_columns=["text"])
    return ds.rename_column("label", "labels")


train_ds, val_ds, test_ds = to_dataset(train_s), to_dataset(val_s), to_dataset(test_s)

collator = DataCollatorWithPadding(tokenizer)
batch = collator([train_ds[i] for i in range(4)])
{name: tuple(t.shape) for name, t in batch.items()}

# %% [markdown]
# `Trainer` only reports the loss unless you give it a metrics function. This one turns the model's raw scores
# (logits) into predicted classes and reports accuracy and macro-F1 after every epoch.

# %%
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }

# %% [markdown]
# Now load the model and set up the trainer.
#
# 1. Load `AutoModelForSequenceClassification` from `MODEL_NAME` with `num_labels=6`. Pass `id2label` and
#    `label2id` too, so predictions come back with emotion names instead of `LABEL_3`.
#    Loading prints a report (older versions print a warning) that `classifier.weight` and `classifier.bias` are
#    missing from the checkpoint. That is expected: they are the untrained output layer. The unexpected
#    `decoder.bias` belongs to the pretraining head, which we do not use.
# 2. Build `TrainingArguments`: learning rate `5e-5`, `warmup_steps=100`, `weight_decay=0.01`, evaluation at the end
#    of every epoch, `fp16` on when a GPU is present, and `report_to="none"` so no experiment tracker asks for a
#    login.
# 3. Build a `Trainer` with the model, arguments, datasets, collator, `compute_metrics` and
#    `processing_class=tokenizer`.
#
# Print the parameter count with `model.num_parameters()`.

# %% [exercise] Model, arguments and Trainer
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(LABELS),
    id2label=ID2LABEL,
    label2id={name: i for i, name in ID2LABEL.items()},
)
print(f"{model.num_parameters() / 1e6:.0f}M parameters")

args = TrainingArguments(
    output_dir="emotion-modernbert",
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=64,
    learning_rate=5e-5,
    warmup_steps=100,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=LOG_EVERY,
    fp16=torch.cuda.is_available(),
    report_to="none",
    seed=42,
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    data_collator=collator,
    compute_metrics=compute_metrics,
    processing_class=tokenizer,
)

# %% [markdown]
# What those settings do:
# - `learning_rate=5e-5` is small on purpose. The pretrained weights are already good, and big steps would wreck them.
# - `warmup_steps=100` raises the learning rate slowly over the first 100 steps, then lowers it again. The first
#   steps are the riskiest, because the new output layer is still random.
# - `weight_decay=0.01` gently pulls the weights toward zero, which limits overfitting.
# - `fp16` does the math in half precision on the GPU, which is faster and uses less memory. A T4 handles fp16 well.
# - `save_strategy="no"` skips saving checkpoints to save time and disk. In a real project you would save one per
#   epoch and keep the best (`load_best_model_at_end=True`).
#
# Train it. Then turn `trainer.state.log_history` into a Polars DataFrame with
# `pl.from_dicts(..., infer_schema_length=None)` and plot the training loss against `step`. Finally, show the
# validation scores logged at the end of each epoch.
#
# Hint: rows with a training loss have a `loss` value, and rows with validation scores have an `eval_loss` value. In
# the other rows that column is null.

# %% [exercise] Train and plot the loss
trainer.train()

logs = pl.from_dicts(trainer.state.log_history, infer_schema_length=None)
px.line(logs.filter(pl.col("loss").is_not_null()), x="step", y="loss", markers=True, title="Training loss").show()
logs.filter(pl.col("eval_loss").is_not_null()).select("epoch", "eval_loss", "eval_accuracy", "eval_macro_f1")

# %% [markdown]
# Read the two signs of a healthy run. The training loss should fall fast at first and then flatten. The validation
# macro-F1 should rise over the epochs and then level off. If validation gets worse while the training loss keeps
# falling, the model is **overfitting**: it is memorising the training tweets instead of learning from them.
#
# On a T4 the full run (16,000 tweets, 3 epochs) should take minutes, not hours. Expect the validation macro-F1 to end
# well above the baseline's 0.845; section 9 gives a published number to compare against. Two runs differ by a point
# or so, because the output layer starts random and the batches are shuffled.

# %% [markdown]
# ## 9. Compare the two models on the test set
#
# So far we tuned and watched things on the validation set. The test set has stayed untouched until now, which is
# what makes its score an honest estimate. We look at it once, for both models.
#
# 1. Get ModernBERT's predictions with `trainer.predict(test_ds)` (keep the output as `test_out`) and the baseline's
#    predictions on the same tweets.
# 2. Make a small DataFrame with one row per model and its accuracy and macro-F1.
# 3. Make a second DataFrame with the F1 of each emotion for both models, and draw a grouped bar chart.
#
# Hint: `f1_score(..., average=None)` returns one F1 per class. Pass `labels=list(range(6))` so you always get six.
# `df.unpivot(index="emotion", variable_name="model", value_name="f1")` turns two columns into one for plotting.

# %% [exercise] Baseline vs ModernBERT
y_true = test_s["label"].to_numpy()
test_out = trainer.predict(test_ds)
models = {
    "TF-IDF + LR": baseline.predict(test_s["text"].to_list()),
    "ModernBERT": test_out.predictions.argmax(axis=-1),
}

print(pl.DataFrame({
    "model": list(models),
    "accuracy": [accuracy_score(y_true, p) for p in models.values()],
    "macro_f1": [f1_score(y_true, p, average="macro") for p in models.values()],
}))

per_class = pl.DataFrame({"emotion": LABELS} | {
    name: f1_score(y_true, p, labels=list(range(len(LABELS))), average=None, zero_division=0)
    for name, p in models.items()
})
fig = px.bar(per_class.unpivot(index="emotion", variable_name="model", value_name="f1"),
             x="emotion", y="f1", color="model", barmode="group", title="F1 per emotion on the test set")
fig.show()

# %% [markdown]
# The baseline scores about 0.87 accuracy and 0.80 macro-F1 on the full test set (the test set is a little harder than
# the validation set). For a reference point, a [published DistilBERT fine-tune](https://huggingface.co/bhadresh-savani/distilbert-base-uncased-emotion)
# on this dataset reports 0.927 test accuracy and 0.888 macro-F1. Expect ModernBERT in that neighbourhood, so it should
# beat the baseline by several points of macro-F1. Your run will move by a point or so. If your numbers are much lower,
# check that `LIMIT` and `EPOCHS` still have their full values.
#
# Do not stop at the table. Look at the chart. Which emotions gain the most? Expect the gap to be widest where the
# baseline was weakest, on the rare classes, because reading the whole sentence matters most when a few keywords
# are not enough.

# %% [markdown]
# ## 10. Error analysis
#
# A score tells you how often the model is wrong. The mistakes tell you why. The most useful ones are the tweets the
# model got wrong while being very sure, because they point to either a model problem or a label problem.
#
# Turn the logits in `test_out.predictions` into probabilities with `scipy.special.softmax`. Add `pred` (the most
# likely class) and `confidence` (its probability) to `test_s`, keep only the wrong predictions, and sort by
# confidence. Print how many mistakes there are, the 10 most confident ones, and the 5 most common
# (true, predicted) pairs.

# %% [exercise] The most confident mistakes
from scipy.special import softmax

probs = softmax(test_out.predictions, axis=-1)
errors = (
    test_s.with_columns(
        pl.Series("pred", probs.argmax(axis=-1)),
        pl.Series("confidence", probs.max(axis=-1)),
    )
    .filter(pl.col("pred") != pl.col("label"))
    .with_columns(pl.col("pred").replace_strict(ID2LABEL, return_dtype=pl.String).alias("predicted"))
    .sort("confidence", descending=True)
    .select("text", pl.col("label_name").alias("true"), "predicted", pl.col("confidence").round(3))
)
print(f"{errors.height} mistakes out of {test_s.height} tweets")

with pl.Config(fmt_str_lengths=110, tbl_width_chars=200):
    print(errors.head(10))
    print(errors.group_by("true", "predicted").len().sort("len", descending=True).head(5))

# %% [markdown]
# Read the ten mistakes slowly. For each one, decide whether the model is wrong, the label is wrong, or both answers
# are defensible. Look for these patterns:
# - **Mixed emotions.** The tweet really contains two feelings, but it has one label.
# - **Doubtful labels.** The dataset card lists the labels as machine-generated, not hand-checked, and section 5
#   already showed the same text with two different labels. A confident "mistake" on a doubtful label is not a
#   model problem.
# - **Neighbouring classes.** Check whether the common pairs are emotions that sit close in meaning, such as `joy`
#   and `love`, or `fear` and `surprise`.
#
# Findings like these belong in a report next to the score. They tell a reader how much of the remaining error a
# better model could still fix.

# %% [markdown]
# ## 11. Try it on your own sentences
#
# A `pipeline` bundles the tokenizer, the model and the softmax into one call. Build a `text-classification`
# pipeline from `trainer.model` and `tokenizer` with `top_k=None`, so it returns the score of every emotion and not
# just the best one. Pass `device=trainer.model.device` so it stays where the model already is.
#
# Run it on at least five sentences you write. Include one easy case, one with two emotions at once, and one sarcastic
# sentence. Show the results as a DataFrame with one column per emotion.

# %% [exercise] Predict with a pipeline
from transformers import pipeline

clf = pipeline("text-classification", model=trainer.model, tokenizer=tokenizer, top_k=None, device=trainer.model.device)

sentences = [
    "i can't stop smiling, today was perfect",
    "i have been staring at the ceiling since three and nothing feels worth doing",
    "someone cut me off and then yelled at me like it was my fault",
    "i heard a noise downstairs and my heart is pounding",
    "wow i did not expect to see you here",
    "i am so proud of you and so sad that you are leaving",
    "oh great, another meeting that could have been an email",
]
rows = [
    {"text": s, **{d["label"]: round(d["score"], 2) for d in scores}}
    for s, scores in zip(sentences, clf(sentences))
]
with pl.Config(fmt_str_lengths=80, tbl_width_chars=200):
    print(pl.DataFrame(rows).select("text", *LABELS))

# %% [markdown]
# Compare the top emotion in each row with what you would say yourself. The two-emotion sentence is the interesting
# one: does the model split its probability between the two, or does it pick one and ignore the other? Also note
# that the model has no "neutral" option. It must put every sentence into one of the six emotions, so try a flat
# sentence like "the meeting is at three" and see what it picks. Sarcasm has no right answer here, because the
# model reads words and was only ever shown these six labels.

# %% [markdown]
# ## 12. A note on class imbalance
#
# In section 3 you saw that `joy` is about 34% of the tweets and `surprise` only 3.6%. There are about nine times
# as many `joy` tweets as `surprise` tweets, and a model that minimises its average error has little reason to get
# the small class right. You saw the effect in the baseline's report: precision above recall for the rare classes.
#
# Three common fixes:
# - **Reweight the loss.** A mistake on a rare class costs more. scikit-learn's `class_weight="balanced"` gives each
#   class the weight `n_tweets / (n_classes * n_in_class)`.
# - **Resample.** Show the rare classes more often (oversample) or the common ones less often (undersample).
# - **Move the decision threshold** after training, so the model says `surprise` on weaker evidence.
#
# Let's try the first one on the baseline, because it is quick. The cell below computes the weights from
# `balance` with Polars, refits the baseline with `class_weight="balanced"`, and compares the two models class
# by class on the validation set.

# %%
from sklearn.metrics import recall_score

weights = balance.with_columns((pl.col("n").sum() / (len(LABELS) * pl.col("n"))).round(2).alias("weight"))
print(weights.select("label_name", "n", "weight"))

balanced = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
    LogisticRegression(C=10, max_iter=1000, class_weight="balanced"),
)
balanced.fit(train["text"].to_list(), train["label"].to_numpy())
balanced_pred = balanced.predict(val["text"].to_list())

y_val = val["label"].to_numpy()
every = list(range(len(LABELS)))
print(pl.DataFrame({
    "emotion": LABELS,
    "recall_plain": recall_score(y_val, val_pred, labels=every, average=None),
    "recall_balanced": recall_score(y_val, balanced_pred, labels=every, average=None),
    "f1_plain": f1_score(y_val, val_pred, labels=every, average=None),
    "f1_balanced": f1_score(y_val, balanced_pred, labels=every, average=None),
}).with_columns(pl.exclude("emotion").round(3)))
print("macro-F1 plain:   ", round(f1_score(y_val, val_pred, average="macro"), 3))
print("macro-F1 balanced:", round(f1_score(y_val, balanced_pred, average="macro"), 3))

# %% [markdown]
# The weights run from about 0.5 for `joy` to about 4.7 for `surprise`, so a `surprise` mistake now counts about nine
# times as much as a `joy` mistake. Recall for `love` and `surprise` rose by about 10 points, recall for `joy` and
# `sadness` fell by two or three points, and macro-F1 went from 0.845 to 0.858. The precision of the rare classes
# dropped a little too, which is the price of saying them more often.
#
# Reweighting did not make the model smarter. It moved the model's trade-off toward the small classes, which is
# what macro-F1 rewards. Whether that is the right trade depends on what each kind of mistake costs in your
# application. The same idea works for ModernBERT as a class-weighted loss, and it is in Go further.

# %% [markdown]
# ## 13. Go further
#
# No solutions for these: they are yours to explore.
#
# - Fine-tune a smaller model, `distilbert/distilbert-base-uncased` (about 66M parameters), with the same code.
#   Change `MODEL_NAME` and nothing else. How close does it get to ModernBERT, and how much faster is it?
# - Train with a **class-weighted loss**. Subclass `Trainer`, override `compute_loss`, and pass the weights from
#   section 12 to `torch.nn.functional.cross_entropy(logits, labels, weight=...)`. Does `surprise` improve, and what
#   happens to the other classes?
# - Take the 20 most confident mistakes from section 10 and relabel them yourself. How many times do you side with
#   the model? That gives you a rough ceiling for this dataset.
# - Try `MAX_LEN` of 32 and 128. Measure macro-F1 and training time, and compare them with what the numbers in
#   section 7 led you to expect.
# - The `unsplit` configuration of the dataset has 416,809 tweets. Train both models on more data and see whether
#   the gap between them grows or shrinks. It may contain tweets from the validation and test sets, so remove them
#   first with an anti join (`how="anti"` keeps only the rows with no match) against the validation and test texts.
# - Write up your best result as a short post with two charts and one table. Clear communication is half of data
#   science.
