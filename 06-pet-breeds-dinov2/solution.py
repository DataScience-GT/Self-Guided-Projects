# %% [markdown]
# # Pet Breed Recognition with Self-Supervised Vision Features
# **Author:** Data Science @ Georgia Tech
#
# **Level:** Intermediate · **Time:** about 3 hours · **Runs on:** free Colab with a GPU (a laptop CPU works if you use a subset)
#
# **Dataset:** [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/), as hosted on the Hugging Face Hub in
# [timm/oxford-iiit-pet](https://huggingface.co/datasets/timm/oxford-iiit-pet) (7,349 photos of cats and dogs in 37 breeds, already split into train and test).
#
# **Model:** [DINOv2 small](https://huggingface.co/facebook/dinov2-small), a vision transformer from Meta trained without any labels ([paper](https://arxiv.org/abs/2304.07193)).
#
# Welcome! Can a computer tell a Birman from a Ragdoll, or a Staffordshire bull terrier from an American pit bull?
# You will find out without training a neural network. Instead you will take a pretrained vision model, freeze it, and
# use it as a feature extractor: every photo becomes a list of 384 numbers (an *embedding*), and ordinary
# scikit-learn models do the rest. Along the way you will use [Polars](https://pola.rs) for every table of results.
#
# **You will practice:** loading an image dataset from the Hugging Face Hub, preprocessing images with a model's
# processor, extracting embeddings in batches, k-nearest neighbours, a linear probe, per-class evaluation with Polars,
# error analysis, and image-to-image search.
#
# Each exercise has an empty cell for your code. Try it yourself first, then open the solution toggle below it.

# %% [markdown]
# ## 1. Load the data
#
# Import `numpy` as `np`, `polars` as `pl`, `torch`, and `load_dataset` from the `datasets` library.
# Load `"timm/oxford-iiit-pet"` into `ds` and print it. Then build a list `BREEDS` of the 37 breed names
# from `ds["train"].features["label"].names`, with underscores replaced by spaces so they read well in titles.
#
# This downloads about 800 MB the first time, so give it a minute.

# %% [exercise] Load the dataset
import numpy as np
import polars as pl
import torch
from datasets import load_dataset

ds = load_dataset("timm/oxford-iiit-pet")
print(ds)

BREEDS = [name.replace("_", " ") for name in ds["train"].features["label"].names]
print(len(BREEDS), BREEDS[:5])

# %% [markdown]
# Each row has an `image`, a `label` (the breed, stored as a number 0 to 36), an `image_id`, and `label_cat_dog` (0 or 1).
# We will use `label` as the main target and `label_cat_dog` for an easier side task later.
#
# The next cell picks how many photos to use. The full set is 3,680 for training and 3,669 for testing. The slow
# step later is running the model over every photo, so on a laptop CPU start with a few hundred of each
# (for example `N_TRAIN = 800` and `N_TEST = 400`) and go up once everything works. With a Colab GPU, use them all.
# We shuffle before cutting so the subset is a random sample of the whole set, not just its first rows.

# %%
N_TRAIN = 3680  # smoke: N_TRAIN = 600
N_TEST = 3669  # smoke: N_TEST = 300

train = ds["train"].shuffle(seed=0).select(range(N_TRAIN))
test = ds["test"].shuffle(seed=0).select(range(N_TEST))
y_train = np.array(train["label"])
y_test = np.array(test["label"])
print(len(train), "train photos,", len(test), "test photos")

# %% [markdown]
# ## 2. Look at the photos
#
# Always look at the data before you model it. This helper draws a grid of images with a title on each:

# %%
import matplotlib.pyplot as plt


def show_grid(images, titles, ncols=4, size=3):
    nrows = -(-len(images) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, image, title in zip(axes.ravel(), images, titles):
        ax.imshow(image)
        ax.set_title(title, fontsize=9)
    plt.tight_layout()
    plt.show()


# %% [markdown]
# Pick 12 random training photos (use `np.random.default_rng(0)` so everyone sees the same ones) and show them with
# their breed as the title. Which breeds would you struggle to tell apart?

# %% [exercise] A grid of random photos
rng = np.random.default_rng(0)
pick = rng.choice(len(train), size=12, replace=False)
show_grid([train[int(i)]["image"] for i in pick], [BREEDS[y_train[i]] for i in pick])

# %% [markdown]
# ## 3. Class balance
#
# If one breed had ten times more photos than another, plain accuracy would hide how badly we do on the small one.
# Check the balance with Polars.
#
# Build a DataFrame `balance` with one row per training photo and two columns: `breed` (the name) and `species`
# (`"cat"` or `"dog"`, from `ds["train"].features["label_cat_dog"].names`). Then:
# 1. count photos per breed with `group_by` and show the 3 smallest and the 3 largest breeds,
# 2. count photos per species with `value_counts()`.
#
# Hint: indexing a NumPy array of names with an array of labels, `np.array(BREEDS)[y_train]`, looks every label up at once.

# %% [exercise] Photos per breed and per species
SPECIES = ds["train"].features["label_cat_dog"].names
balance = pl.DataFrame({
    "breed": np.array(BREEDS)[y_train],
    "species": np.array(SPECIES)[np.array(train["label_cat_dog"])],
})
per_breed = balance.group_by("breed").agg(pl.len().alias("photos")).sort("photos")
print(per_breed.head(3))
print(per_breed.tail(3))
balance["species"].value_counts()

# %% [markdown]
# ## 4. Preprocess an image
#
# A vision model wants a tensor of fixed shape, but photos come in all sizes. Every Hugging Face vision model ships
# with an *image processor* that applies exactly the resizing, cropping and colour scaling the model saw in training.
#
# Set `MODEL = "facebook/dinov2-small"` and load its processor with `AutoImageProcessor.from_pretrained`.
# Then take the first training photo and:
# 1. print its original `size` and `mode`,
# 2. run it through the processor with `return_tensors="pt"` and print the shape and the min and max of `pixel_values`,
# 3. undo the colour scaling (multiply by `processor.image_std`, add `processor.image_mean`) and show the original
#    next to what the model actually sees with `show_grid`.
#
# Notice what the crop does to a wide photo.

# %% [exercise] Run one photo through the processor
from transformers import AutoImageProcessor

MODEL = "facebook/dinov2-small"
processor = AutoImageProcessor.from_pretrained(MODEL)

image = train[0]["image"]
print("original:", image.size, image.mode)
inputs = processor(images=image, return_tensors="pt")
pixels = inputs["pixel_values"]
print("model input:", tuple(pixels.shape), "min", round(pixels.min().item(), 2), "max", round(pixels.max().item(), 2))

mean = torch.tensor(processor.image_mean).view(3, 1, 1)
std = torch.tensor(processor.image_std).view(3, 1, 1)
seen = (pixels[0] * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
show_grid([image, seen], ["original", "what the model sees"], ncols=2)

# %% [markdown]
# ## 5. Load the model
#
# Load the model with `AutoModel.from_pretrained(MODEL)`, move it to the GPU if there is one (`"cuda"`, or `"mps"` on an
# Apple laptop, otherwise `"cpu"`), and call `.eval()` to switch off training-only behaviour.
# Print the device and the number of parameters. Then pass the one photo from the last exercise through it
# inside `torch.no_grad()` (we are not training, so there is no need to keep gradients) and print the shape of
# `last_hidden_state`.

# %% [exercise] Load DINOv2 and run one photo
from transformers import AutoModel

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModel.from_pretrained(MODEL).to(device).eval()
print("device:", device, "| parameters:", sum(p.numel() for p in model.parameters()))

with torch.no_grad():
    out = model(**inputs.to(device))
out.last_hidden_state.shape

# %% [markdown]
# The output has one 384-number vector for every *token*. The model cuts the photo into a grid of small square
# patches and treats each patch as a token. It also adds one extra token, called `CLS`, at position 0, which the model
# trains to summarise the whole image. That CLS vector is our embedding: `last_hidden_state[:, 0]`.

# %% [markdown]
# ## 6. Extract embeddings
#
# Write a function `embed(split, name, batch_size=32)` that turns a whole dataset split into an array of CLS embeddings,
# shape `(number of photos, 384)`:
# 1. loop over the split in slices (`split[start : start + batch_size]["image"]` gives a list of photos),
# 2. preprocess each batch with the processor, send it to the device, run the model under `torch.no_grad()`,
# 3. keep the CLS vectors on the CPU as NumPy and `np.concatenate` them at the end.
#
# Running the model is the slowest part of this project, so **cache** the result: save it with `np.save` to a file whose
# name includes the model, `name` and the number of photos, and load that file instead of recomputing when it exists.
#
# Then embed `train` and `test` into `X_train` and `X_test`. Finally divide every embedding by its length
# (`np.linalg.norm(..., axis=1, keepdims=True)`), so that the dot product of two embeddings is their cosine similarity.

# %% [exercise] Embed every photo, with a cache
import os
import time


def embed(split, name, batch_size=32):
    path = f"emb_{MODEL.split('/')[-1]}_{name}_{len(split)}.npy"
    if os.path.exists(path):
        return np.load(path)
    start_time = time.perf_counter()
    chunks = []
    for start in range(0, len(split), batch_size):
        images = split[start : start + batch_size]["image"]
        batch = processor(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            chunks.append(model(**batch).last_hidden_state[:, 0].cpu().numpy())
    emb = np.concatenate(chunks)
    np.save(path, emb)
    print(f"{name}: {len(split)} photos in {time.perf_counter() - start_time:.0f} s")
    return emb


X_train = embed(train, "train")
X_test = embed(test, "test")
X_train = X_train / np.linalg.norm(X_train, axis=1, keepdims=True)
X_test = X_test / np.linalg.norm(X_test, axis=1, keepdims=True)
print(X_train.shape, X_test.shape)

# %% [markdown]
# ## 7. A nearest-neighbour classifier
#
# The simplest classifier that uses embeddings: to label a new photo, find the `k` training photos whose embeddings are
# closest, and let them vote. There is nothing to train.
#
# `k` is a setting you have to choose, and you must not choose it by looking at the test set (that would leak the answer
# into your score). Use 5-fold cross-validation on the training set instead:
# 1. for `k` in 1, 3, 5, 10 and 20, score a `KNeighborsClassifier(n_neighbors=k, metric="cosine")` with
#    `cross_val_score(..., cv=5)` and collect the mean accuracy per `k` in a Polars DataFrame `knn_cv`,
# 2. take the best `k`, fit on all of `train`, and measure accuracy on `test` as `knn_acc`.

# %% [exercise] k-nearest neighbours with cross-validation
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

rows = []
for k in [1, 3, 5, 10, 20]:
    scores = cross_val_score(KNeighborsClassifier(n_neighbors=k, metric="cosine"), X_train, y_train, cv=5)
    rows.append({"k": k, "cv_accuracy": scores.mean()})
knn_cv = pl.DataFrame(rows)
print(knn_cv)

best_k = knn_cv.sort("cv_accuracy", descending=True)["k"][0]
knn = KNeighborsClassifier(n_neighbors=best_k, metric="cosine").fit(X_train, y_train)
knn_acc = knn.score(X_test, y_test)
print(f"k={best_k}: test accuracy {knn_acc:.3f}")

# %% [markdown]
# ## 8. A linear probe
#
# A *linear probe* is the other classic way to use frozen features: train one linear layer (here, multinomial logistic
# regression) on top of them. Unlike kNN it learns which directions in embedding space matter for telling breeds apart.
#
# Logistic regression has a setting `alpha`, the strength of its regularisation: a higher `alpha` pulls the weights harder
# towards zero, which guards against overfitting but can underfit. (Before scikit-learn 1.10 the same setting was called
# `C`, with `C = 1 / alpha`.) Tune it the same way as `k`: cross-validate `LogisticRegression(alpha=alpha, max_iter=1000)`
# for `alpha` in 0.01, 0.1, 1 and 10, collect the results in `probe_cv`, and fit the best one on `train`.
# Name it `probe`, keep its test accuracy as `probe_acc`, and its test predictions as `pred`.
# Finish with a Polars table `summary` that puts chance level (one over the number of breeds), kNN and the probe side by side.
#
# If the best `alpha` sits at the edge of your grid, the best value may lie beyond it: extend the grid and run again.

# %% [exercise] Logistic regression on embeddings
from sklearn.linear_model import LogisticRegression

rows = []
for alpha in [0.01, 0.1, 1, 10]:
    scores = cross_val_score(LogisticRegression(alpha=alpha, max_iter=1000), X_train, y_train, cv=5)
    rows.append({"alpha": alpha, "cv_accuracy": scores.mean()})
probe_cv = pl.DataFrame(rows)
print(probe_cv)

best_alpha = probe_cv.sort("cv_accuracy", descending=True)["alpha"][0]
probe = LogisticRegression(alpha=best_alpha, max_iter=1000).fit(X_train, y_train)
pred = probe.predict(X_test)
probe_acc = (pred == y_test).mean()

summary = pl.DataFrame({
    "method": ["chance", f"kNN (k={best_k})", f"linear probe (alpha={best_alpha})"],
    "test_accuracy": [1 / len(BREEDS), knn_acc, probe_acc],
})
summary

# %% [markdown]
# ### Why frozen features are a strong, cheap baseline
#
# Everything above ran the big model once per photo and never changed its weights. The alternative, *fine-tuning*,
# updates the whole network on your labels. Compare the two:
#
# - **Cost.** The probe trains one layer of 384 × 37 weights (about 14,000 numbers, against the 22 million inside the
#   model) and needs no GPU. Fine-tuning needs a backward pass through every layer, for every epoch.
# - **Iteration speed.** Embeddings are computed once and cached. Trying a new classifier, a new `k`, or a new task
#   (cat versus dog, image search) costs almost nothing.
# - **Small data.** With around a hundred photos per breed, updating millions of weights can overfit. A frozen model
#   keeps the general features it learned from a very large, varied image collection.
# - **The catch.** Fine-tuning can win when your images look unlike the pretraining data (X-rays, satellite tiles,
#   factory parts) or when you need the last few points of accuracy. It is a good thing to try after the baseline,
#   not before. You will find a pointer in "Go further".

# %% [markdown]
# ## 9. Accuracy per breed
#
# One overall accuracy hides which breeds are hard. Build a Polars DataFrame `results` with one row per test photo:
# `breed` (true name), `pred_breed` (predicted name) and `correct` (a boolean). Then group by `breed` to get each breed's
# accuracy and number of test photos, sorted from worst to best. Show the 8 worst and the 5 best.

# %% [exercise] Per-breed accuracy table
results = pl.DataFrame({
    "breed": np.array(BREEDS)[y_test],
    "pred_breed": np.array(BREEDS)[pred],
    "correct": pred == y_test,
})
per_breed_acc = (
    results.group_by("breed")
    .agg(pl.col("correct").mean().alias("accuracy"), pl.len().alias("n"))
    .sort("accuracy")
)
print(per_breed_acc.head(8))
print(per_breed_acc.tail(5))

# %% [markdown]
# Check the `n` column before you read much into one row: with only 4 or 5 test photos, a single mistake moves a
# breed's accuracy by 20 or 25 points.
#
# ## 10. Which breeds get confused?
#
# Keep only the wrong predictions in `results`, count how often each (true breed, predicted breed) pair occurs, and show
# the 10 most common pairs. Do they match the breeds you would have to squint at yourself?

# %% [exercise] Most common confusions
confusions = (
    results.filter(~pl.col("correct"))
    .group_by("breed", "pred_breed")
    .agg(pl.len().alias("times"))
    .sort("times", descending=True)
)
confusions.head(10)

# %% [markdown]
# Look at the top pairs: do they stay inside one species? When we tested this notebook they did, with pairs such as
# ragdoll and birman, or Staffordshire bull terrier and American bulldog. Your exact pairs depend on your data.
#
# ## 11. Cat or dog?
#
# Telling a cat from a dog should be much easier than telling 37 breeds apart. Test that with the same embeddings.
#
# Train a `LogisticRegression(max_iter=1000)` on `label_cat_dog` and report its test accuracy.
# Then compare it with a free alternative: map each *breed* prediction from the last section to its species
# (every breed is either a cat or a dog, so build the lookup from the training labels) and see how accurate that is.
# Finally, of the photos whose breed was wrong, what fraction still got the right species?
#
# Hint: `lookup = np.zeros(len(BREEDS), dtype=int); lookup[y_train] = c_train` gives a breed-to-species table.

# %% [exercise] Cat versus dog
c_train = np.array(train["label_cat_dog"])
c_test = np.array(test["label_cat_dog"])

species_clf = LogisticRegression(max_iter=1000).fit(X_train, c_train)
direct_acc = species_clf.score(X_test, c_test)

lookup = np.zeros(len(BREEDS), dtype=int)
lookup[y_train] = c_train
via_breed_acc = (lookup[pred] == c_test).mean()

wrong = pred != y_test
same_species = (lookup[pred[wrong]] == c_test[wrong]).mean()
print(f"cat vs dog, trained directly: {direct_acc:.3f}")
print(f"cat vs dog, via the breed prediction: {via_breed_acc:.3f}")
print(f"wrong breed but right species: {same_species:.3f} of {wrong.sum()} mistakes")

# %% [markdown]
# Expect cat versus dog to be close to perfect, and most breed mistakes to keep the right species: the model mixes up
# look-alike breeds, not cats with dogs.
#
# ## 12. The most confident mistakes
#
# The mistakes worth reading are the ones the model was sure about. Get the probe's class probabilities with
# `probe.predict_proba(X_test)` and build a Polars DataFrame `mistakes` with one row per *wrong* test photo:
# its index in `test`, the true breed, the predicted breed, and the probability the model gave its prediction.
# Sort by that probability, and show the 8 most confident mistakes as a photo grid.
#
# Does the model look wrong, or is the label questionable?

# %% [exercise] Look at the confident mistakes
proba = probe.predict_proba(X_test)
mistakes = (
    pl.DataFrame({
        "idx": np.arange(len(y_test)),
        "breed": np.array(BREEDS)[y_test],
        "pred_breed": np.array(BREEDS)[pred],
        "confidence": proba.max(axis=1),
    })
    .filter(pl.col("breed") != pl.col("pred_breed"))
    .sort("confidence", descending=True)
    .head(8)
)
print(mistakes)
show_grid(
    [test[int(i)]["image"] for i in mistakes["idx"]],
    [f"true: {b}\npred: {p} ({c:.2f})" for b, p, c in mistakes.select("breed", "pred_breed", "confidence").iter_rows()],
)

# %% [markdown]
# When we tested this notebook the confident mistakes were look-alikes, not nonsense: a white boxer called an American
# bulldog, and ragdoll cats called birman. Some of these would make a person hesitate too, which is a reminder that a
# score of 100 percent is not a realistic target for this task.
#
# ## 13. Find pets that look like this one
#
# Embeddings are more than classifier input: two photos with close embeddings look alike. That gives you image search
# for free. Because we normalised every embedding, the cosine similarity of a query to the whole gallery is one
# matrix-vector product.
#
# Write `search(query, gallery, k=5)` that returns the indices and similarities of the `k` most similar gallery rows.
# Use it with one test photo as the query and `X_train` as the gallery, and show the query next to its 5 neighbours,
# with the breed and similarity in each title. Then change the query index and try a few more.

# %% [exercise] Image-to-image search
def search(query, gallery, k=5):
    sims = gallery @ query
    best = np.argsort(-sims)[:k]
    return best, sims[best]


q = 0
best, sims = search(X_test[q], X_train)
show_grid(
    [test[q]["image"]] + [train[int(i)]["image"] for i in best],
    [f"query: {BREEDS[y_test[q]]}"] + [f"{BREEDS[y_train[i]]} ({s:.2f})" for i, s in zip(best, sims)],
    ncols=3,
)

# %% [markdown]
# One example proves little. Measure the search with **precision at 5**: for every test photo, what fraction of its
# 5 nearest training photos have the same breed? Average over all test photos. Do it without a Python loop over photos:
# multiply `X_test @ X_train.T` once, take the top 5 per row with `np.argsort`, and compare breeds with `y_train` and `y_test`.

# %% [exercise] Precision at 5
sims_all = X_test @ X_train.T
top5 = np.argsort(-sims_all, axis=1)[:, :5]
precision_at_5 = (y_train[top5] == y_test[:, None]).mean()
print(f"precision at 5: {precision_at_5:.3f}")

# %% [markdown]
# ## 14. Go further
#
# No solutions for these: they are yours to explore. One catch: `embed` reuses its saved file whenever the model, `name`
# and photo count match. When you change *how* embeddings are made (crops, patch tokens), pass a new `name` such as
# `"train_nocrop"`, or delete the `emb_*.npy` files, or you will get the old embeddings back.
#
# - **Fine-tune.** Unfreeze the last block of DINOv2 (or add [LoRA](https://huggingface.co/docs/peft) adapters) and train it
#   with a small learning rate for a few epochs. How much does it beat the probe, and what did it cost in time?
# - **Bigger and newer models.** Swap `MODEL` for `facebook/dinov2-base` and compare accuracy against embedding time.
#   The newer DINOv3 checkpoints (`facebook/dinov3-*`) are gated: you must accept Meta's licence on the model page and log in with a
#   Hugging Face token before they download.
# - **Use more of the output.** Average the patch tokens (`last_hidden_state[:, 1:].mean(1)`) and concatenate them with the CLS
#   vector. Does the probe improve?
# - **Few-shot learning.** Train the probe with only 1, 5 and 20 photos per breed and plot accuracy against photos per breed.
# - **Crops.** The processor center-crops. Set `do_center_crop=False` and resize the whole photo instead, then re-run.
# - **Your own pet.** Embed a photo of your own pet, find its nearest neighbours in the gallery, and see which breed the probe guesses.
# - **Map the embedding space.** Project `X_train` to 2D with UMAP or t-SNE and colour the points by breed.
