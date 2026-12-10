# GitHub Issue Triage for Sentence Transformers

The project classifies incoming GitHub issues as bug reports, feature requests, or questions about using the library.

For questions, it searches the documentation and past maintainer replies, then drafts a response with links to its sources. If the available information is insufficient, it leaves the question for a maintainer to answer.

![GitHub issue triage and maintainer review workflow](assets/issue-flow-en.png)

## Example run

**Test question.** How do I implement semantic search manually with
sentence embeddings? Include a minimal Python example.

**Retrieved source.** [Sentence Transformers documentation — Manual Implementation](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html#manual-implementation)

**Draft excerpt.** The system showed how to embed a collection of sentences,
embed a query, and return the closest matches. Here is the part that
scores and ranks the results:

```python
similarity_scores = embedder.similarity(query_embedding, corpus_embeddings)[0]
top_k = min(2, len(corpus))
scores, indices = torch.topk(similarity_scores, k=top_k)
```

## How it works

1. **Classify the issue.** A fine-tuned SetFit encoder turns the issue title
   and body into a vector. A logistic regression model uses that vector to
   classify the issue as a bug report, a feature request, or a question.

2. **Find relevant sources.** For questions, semantic search selects passages
   from the Sentence Transformers documentation and past maintainer replies.
   When a matching documentation section contains a separate code example,
   the system includes that example too.

3. **Draft and check the reply.** When draft generation is enabled, Claude
   drafts a response using the retrieved sources and cites them. A second check looks for unsupported claims and
   details borrowed from unrelated issues. If the sources are insufficient
   or the draft fails the check, the question is left for a maintainer.


## Experiments and Results

### GitHub Issue Classification

I evaluated six classification setups on the same **197 manually labeled
Sentence Transformers issues**. Each issue was classified as a bug report,
a feature request, or a question.

| Approach | Accuracy | Macro-F1 |
|---|---:|---:|
| TF-IDF + logistic regression, trained on NLBSE’24 data | 53.3% | 0.449 |
| TF-IDF + logistic regression, trained on Sentence Transformers issues | 81.2% | 0.724 |
| TF-IDF + logistic regression, trained on both datasets | 82.2% | 0.731 |
| Pretrained MiniLM embeddings + logistic regression | 75.6% | 0.682 |
| MiniLM fine-tuned with SetFit + logistic regression | ~85% | 0.823 ± 0.009 |
| Claude prompted with the labeling guidelines | 91.9% | 0.906 |

For fine-tuned MiniLM, macro-F1 is the mean and standard deviation over
three training seeds. The exported classifier comes from the best of those
runs (macro-F1 0.833, accuracy 86.3% on the same evaluation set). Claude
achieved the highest score. I chose **fine-tuned MiniLM** for the project
because it classifies new issues locally without an API call.

### NLBSE’24 Benchmark

I also evaluated **SetFit with MPNet** on the public NLBSE’24 issue
classification benchmark. I used the same architecture across all five
repositories and trained a separate classifier for each one.

| Approach | Mean macro-F1 across five repositories |
|---|---:|
| SetFit with MPNet | 0.823 |
| Published NLBSE’24 baseline | 0.827 |

The notebook combines three scores from earlier runs with two computed in
the saved run. [NLBSE’24 dataset and baseline](https://github.com/nlbse2024/issue-report-classification#baselines)

### Finding Related Issues

To evaluate search for related older issues, I collected links that
maintainers and users had posted between issues and checked each pair by
hand. The test set has **102 confirmed pairs across 84 issues**. For each
issue, only issues opened earlier are searched.

| Method | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| TF-IDF | 0.167 | 0.405 | 0.500 |
| MiniLM embeddings | 0.226 | 0.488 | 0.571 |
| MPNet embeddings | 0.310 | 0.583 | 0.655 |

Recall@k is the share of issues with at least one confirmed related issue
in the top k results. A hybrid of MPNet and TF-IDF scores added two hits out
of 84 at Recall@5, which is within noise, so it was not adopted. Some misses
are related issues that nobody linked, so these numbers are a lower bound.

### Source Retrieval and Draft Evaluation

I compared three retrieval approaches on three test questions with a
known relevant passage for each question.

| Retrieval approach | Questions with the expected passage in the top five |
|---|---:|
| TF-IDF | 1 of 3 |
| Embedding-based search | 2 of 3 |
| Hybrid search | 2 of 3 |

For the question asking for Python code, the initial search returned five
GitHub discussions and missed the relevant documentation. I changed the
retrieval step to select documentation passages and past maintainer
replies separately. The Python example then appeared among the retrieved
sources, and Claude used it in the draft.

In a separate evaluation, the classifier identified **67 of 75 manually
labeled questions**. In an end-to-end run on ten of those questions, the
system produced no complete drafts that were ready to use as replies.

## Run Locally

Download [the application ZIP](https://github.com/we4rt5/sentence-transformers-issue-triage/releases/download/v0.1.0/issue-triage-local-v3.zip),
extract it, and open a terminal in the `issue-triage` directory. The archive includes the application, the saved classifier,
and the search index for Sentence Transformers. The commands below use
`uv` and were tested on macOS with Python 3.13.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python app.py
```

Open the [local app](http://127.0.0.1:8001/). Enter the number or URL of a
public issue from `huggingface/sentence-transformers` and click **Analyze issue**.

- Try `4426` to see an issue classified as a bug report.
- Try `2991` to see an issue classified as a question, along with its retrieved sources.

The app fetches the current text from GitHub, so newly opened issues can
be analyzed as soon as they are available. Classification and search run
locally and require no Anthropic API key.

### Generate Drafts with Your Own Anthropic API Key

If the app is running, stop it with **Control+C**. Install the optional
dependency:

```bash
uv pip install --python .venv/bin/python -r requirements-drafts.txt
```

In a macOS terminal running `zsh`, execute the following command and enter
your key when prompted. Your input will stay hidden.

```zsh
read -rs 'ANTHROPIC_API_KEY?Enter your Anthropic API key: '
```

Start the app with draft generation enabled:

```bash
export ANTHROPIC_API_KEY
.venv/bin/python app.py --enable-drafts
```

Analyze an issue classified as a question, then click **Prepare draft**.
The app displays a checked draft with source links or **Human review
needed**. Only this action sends requests to Anthropic, billed to your API
account. You can copy a draft and post it on GitHub yourself.

### Use a Different Repository

Build a search index for your public GitHub repository by supplying the
repository name and one or more documentation URLs. The index includes
those pages and maintainer replies from recently closed issues. This
example uses the Click library.

```bash
.venv/bin/python build_index.py \
  --repo pallets/click \
  --docs https://click.palletsprojects.com/en/stable/quickstart/ \
  --issues 6 \
  --output click-index
```

Start the app with the new index:

```bash
.venv/bin/python app.py \
  --repo pallets/click \
  --artifacts click-index \
  --port 8002
```

Open the [Click instance](http://127.0.0.1:8002/) and enter an issue number
or URL from `pallets/click`. Search uses Click’s documentation and issue
history. The classifier uses the model trained on Sentence Transformers
issues, so evaluate its accuracy separately on your repository.

To generate drafts for your repository, set your Anthropic API key as
shown above and add `--enable-drafts` to the launch command.

## Project Structure

| Path | Purpose |
|---|---|
| [`01_download_issue.ipynb`](01_download_issue.ipynb) | Collect issue data and create the manually labeled evaluation set. |
| [`02_llm_classifier.ipynb`](02_llm_classifier.ipynb) | Evaluate Claude and generate training labels. |
| [`03_tfidf_logreg.ipynb`](03_tfidf_logreg.ipynb) | Compare TF-IDF classifiers trained on different datasets. |
| [`04_transformer.ipynb`](04_transformer.ipynb) | Evaluate SetFit classifiers on Sentence Transformers and NLBSE’24 issues. |
| [`05_similar_issues.ipynb`](05_similar_issues.ipynb) | Compare methods for finding related older issues. |
| [`06_rag.ipynb`](06_rag.ipynb) | Compare retrieval methods and evaluate reply drafts. |
| [`07_export.ipynb`](07_export.ipynb) | Export the classifier and search index, then check that they load. |
| [`app.py`](app.py) and [`build_index.py`](build_index.py) | Run the local app and build a search index for another repository. |
| [`demo/`](demo/) | Live issue analysis interface and recorded examples. |

The installation archive contains the exported runtime files in
`artifacts/`. The experiment notebooks use the original snapshot and
labels in `data/`; `07_export.ipynb` also uses the checkpoint from
training. Those research inputs are separate from the source bundle.
Install [`requirements-notebooks.txt`](requirements-notebooks.txt) to work
with the notebooks in a separate Python environment. Cells that use
Claude require an Anthropic API key and may incur charges.
