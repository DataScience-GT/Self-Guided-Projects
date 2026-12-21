# Self-Guided-Projects

Self-guided data science projects for Data Science @ GT members. Each one is a Jupyter notebook that walks
you through a real dataset step by step: every exercise has an empty cell for your code and a hidden
solution you can open when you are stuck.

**If you are a current DSGT member with access to these projects, please DO NOT share the repository with non-DSGT members.**

## Projects

| # | Project | Level | You will learn | Hardware |
|---|---------|-------|----------------|----------|
| 01 | [Spotify Tracks EDA](01-spotify-eda-polars) | Beginner | Polars, lazy queries, window functions, Plotly, a cosine-similarity recommender | Any laptop |
| 02 | [Kaggle Playground: Predict Customer Churn](02-kaggle-playground-churn) | Intermediate | A full Kaggle workflow: EDA, cross-validation, LightGBM, SHAP values, submitting | Any laptop |
| 03 | [Emotion Classification with ModernBERT](03-emotion-classification-modernbert) | Intermediate | TF-IDF baseline vs fine-tuning a transformer, error analysis | Colab T4 GPU |
| 04 | [Semantic Search over arXiv](04-arxiv-semantic-search) | Intermediate | Pulling fresh papers from the arXiv API, embeddings, semantic vs keyword search, recommendations, topic clusters | Any laptop |
| 05 | [Walmart Demand Forecasting with Chronos-3](05-forecasting-chronos) | Intermediate | Kaggle's M5 sales data, statsforecast baselines vs a zero-shot foundation model, MASE, prediction intervals | Any laptop |
| 06 | [Pet Breed Recognition with DINOv2](06-pet-breeds-dinov2) | Intermediate | Self-supervised image features, linear probes, kNN, image search | Colab GPU (laptop with a subset) |
| 07 | [Should You Use an LLM? Intent Classification Evals](07-llm-intent-evals) | Advanced | Building an eval harness, a small open LLM (Qwen3) vs an 8-examples-per-class baseline | Colab GPU |
| 08 | [Fine-tune a Small LLM to Write SQL](08-lora-text-to-sql) | Advanced | LoRA with TRL and PEFT, execution-based evaluation in SQLite | Colab T4 GPU |

Start with 01 if you are new to Python data work. 02 is the best next step if you want to try Kaggle.

## How to run a project

- **Colab (easiest):** open the project's notebook and click the *Open in Colab* badge at the top. The first code
  cell installs what the notebook needs. GPU projects (03, 06, 07, 08) open on a free T4 GPU runtime by
  themselves; if Colab has no free GPU for you right then, it falls back to CPU and you can switch later with
  *Runtime > Change runtime type > T4 GPU*.
- **Locally:** use Python 3.12 or newer, then `pip install -r <project>/requirements.txt` and open the notebook in
  Jupyter or VS Code.

## For maintainers

Each project folder holds `solution.py` (the answer key, written in "percent" cell format) and
`requirements.txt`. The notebook is generated from them, so edit `solution.py` and never the `.ipynb` by hand.

```
pip install -r tools/requirements.txt         # what build.py needs
pip install -r 03-emotion-classification-modernbert/requirements.txt   # plus a project's own packages for --check
python tools/build.py              # regenerate every notebook
python tools/build.py --check 03   # run project 03's answer key end to end in a fresh kernel
```

`--check` runs the slow steps (training, big samples) in a reduced "smoke" mode so it finishes on a laptop
CPU. The format is documented at the top of `tools/build.py`.
