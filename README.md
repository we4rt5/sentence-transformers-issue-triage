# GitHub Issue Triage for Sentence Transformers

The project classifies incoming GitHub issues as bug reports, feature requests, or questions about using the library.

For questions, it searches indexed documentation pages and past maintainer replies, then drafts a response with links to its sources. If no source is relevant enough, or the draft fails a check, it leaves the question for a maintainer to answer.

**Status.** Classification works and is measured. Search over past maintainer replies works. Drafts are not yet usable: in a manual check, none of them was ready to post without editing. See [Known Limitations](#known-limitations).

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
   from the indexed documentation and past maintainer replies. Sources below
   a minimum cosine similarity (`--min-score`, 0.35 by default) are dropped;
   if nothing passes, the issue goes straight to a maintainer without calling
   Claude. `build_index.py` stores every code block of a documentation section
   as its own fragment, so a matching section can bring its code example along
   (at most two extra fragments per section).

3. **Draft and check the reply.** When draft generation is enabled, Claude
   drafts a response using the retrieved sources and cites them. A second call
   checks the draft for unsupported claims and details borrowed from unrelated
   issues. Set `ANTHROPIC_REVIEW_MODEL` to run this check with a different model
   than the one that wrote the draft. If the sources are insufficient or the
   draft fails the check, the question is left for a maintainer.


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

**How to read these numbers.** They are optimistic:

- There is no separate validation set. The class weights of the MiniLM model
  and the exported seed were chosen on the same 197 issues that are scored.
- The ± 0.009 covers only the variation between seeds. The evaluation set has
  only 17 feature requests, so a bootstrap interval over issues would be much
  wider, roughly ± 0.05.
- The reference labels are not independent of Claude: issues were labeled from
  Claude's translations, which replaced logs and code with short summaries.
  Claude's 91.9% is therefore likely inflated. SetFit was trained on labels
  produced by Claude, so Claude's accuracy is its ceiling.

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

**Drafts are not ready.** In a manual end-to-end check on ten questions, no
draft was ready to post as a reply. The notebook for that check is not
published yet, so this result cannot be reproduced from the repository.

## Run Locally

Download [the application ZIP](https://github.com/we4rt5/sentence-transformers-issue-triage/releases/download/v0.1.0/issue-triage-local-v3.zip),
extract it, and open a terminal in the `issue-triage` directory. The archive includes the application, the saved classifier,
and the search index for Sentence Transformers. It contains the v0.1.0 code;
to run the current code, copy its `artifacts/` folder into a clone of this
repository. The commands below use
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
repository name and documentation pages, either one by one with `--docs` or
all at once with `--sitemap`. The index includes those pages and maintainer
replies from recently closed issues. This example uses the Click library.

Without a token GitHub allows only 60 API requests per hour, and the script
makes one request per closed issue with comments. Set a personal access token
with read-only access to public repositories to raise the limit:

```zsh
read -rs 'GITHUB_TOKEN?Enter your GitHub token: '
export GITHUB_TOKEN
```

```bash
.venv/bin/python build_index.py \
  --repo pallets/click \
  --docs https://click.palletsprojects.com/en/stable/quickstart/ \
  --issues 6 \
  --output click-index
```

To index the whole documentation instead of single pages, pass the URL of
its `sitemap.xml` (sitemap indexes are followed too). `--sitemap-prefix` keeps
only one section or version of the site, and `--max-pages` caps the number of
pages:

```bash
.venv/bin/python build_index.py \
  --repo pallets/click \
  --sitemap https://<documentation-site>/sitemap.xml \
  --sitemap-prefix https://<documentation-site>/en/stable/ \
  --issues 100 \
  --output click-index-full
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

## Known Limitations

- **Documentation coverage.** The search index in the v0.1.0 archive contains
  16 passages from two documentation pages (Computing Embeddings and Semantic
  Search) and about 2,000 maintainer replies. Questions about training, losses,
  CrossEncoder, SparseEncoder or ONNX are not covered by documentation; rebuild
  the index with `build_index.py --sitemap` to fix this.
- **Example run.** The code example in the run above came from a documentation
  section that was split into explanation and code by hand in `06_rag.ipynb`.
  `build_index.py` now does this split for every section, but the index in the
  archive was built before that change.
- **No `skip` class.** `LABELING.md` defines `skip` for spam and empty issues,
  but the classifier only predicts bug, feature or question.
- **Related-issue search** is evaluated in `05_similar_issues.ipynb`, but the app
  does not use it yet.
- **Other repositories.** The search index can be rebuilt for any repository,
  but the classifier is trained only on Sentence Transformers issues.
- **Data.** The issue snapshot and labels in `data/` are not published, so the
  notebooks cannot be rerun from the repository alone.

## Tests

Unit tests cover source selection, the relevance threshold, the analysis
cache, refusal handling, the separate review model, and documentation
parsing. They stub the model libraries, so they run without torch:

```bash
pip install -r requirements-test.txt
pytest -q
```

GitHub Actions runs them on every push.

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
| [`rag_draft.py`](rag_draft.py) | Generate a draft with Claude and check it with a second call. |
| [`tests/`](tests/) | Unit tests that run without the model files. |
| [`demo/`](demo/) | Live issue analysis interface and recorded examples. |

The installation archive contains the exported runtime files in
`artifacts/`. The experiment notebooks use the original snapshot and
labels in `data/`; `07_export.ipynb` also uses the checkpoint from
training. Those research inputs are separate from the source bundle.
Install [`requirements-notebooks.txt`](requirements-notebooks.txt) to work
with the notebooks in a separate Python environment. Cells that use
Claude require an Anthropic API key and may incur charges.
