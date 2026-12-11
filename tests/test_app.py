import pandas as pd
import pytest

import app


def scored_sources():
    return pd.DataFrame([
        {"title": "Semantic search", "text": "explanation", "source": "docs",
         "source_url": "https://sbert.net/search.html#manual", "issue_number": None, "score": 0.80},
        {"title": "Semantic search (code example)", "text": "code 1", "source": "docs",
         "source_url": "https://sbert.net/search.html#manual", "issue_number": None, "score": 0.30},
        {"title": "Semantic search (code example)", "text": "code 2", "source": "docs",
         "source_url": "https://sbert.net/search.html#manual", "issue_number": None, "score": 0.20},
        {"title": "Semantic search (code example)", "text": "code 3", "source": "docs",
         "source_url": "https://sbert.net/search.html#manual", "issue_number": None, "score": 0.10},
        {"title": "Whole page", "text": "page", "source": "docs",
         "source_url": "https://sbert.net/other.html", "issue_number": None, "score": 0.60},
        {"title": "Unanchored neighbour", "text": "page part", "source": "docs",
         "source_url": "https://sbert.net/other.html", "issue_number": None, "score": 0.05},
        {"title": "Reply", "text": "maintainer reply", "source": "github",
         "source_url": "https://github.com/x/y/issues/1#c", "issue_number": 1, "score": 0.70},
        {"title": "Same issue", "text": "own reply", "source": "github",
         "source_url": "https://github.com/x/y/issues/9#c", "issue_number": 9, "score": 0.95},
        {"title": "Weak reply", "text": "unrelated", "source": "github",
         "source_url": "https://github.com/x/y/issues/2#c", "issue_number": 2, "score": 0.10},
    ])


def test_select_sources_drops_weak_matches_and_own_issue():
    titles = [s["title"] for s in app.select_sources(scored_sources(), issue_number=9, min_score=0.35)]
    assert "Weak reply" not in titles
    assert "Same issue" not in titles
    assert titles[:3] == ["Semantic search", "Reply", "Whole page"]


def test_select_sources_limits_neighbours_to_anchored_sections():
    sources = app.select_sources(scored_sources(), issue_number=9, min_score=0.35, max_neighbors=2)
    texts = [s["text"] for s in sources]
    assert "code 1" in texts and "code 2" in texts
    assert "code 3" not in texts          # over the neighbour limit
    assert "page part" not in texts       # page without an anchor: no neighbours


def test_select_sources_empty_when_nothing_relevant():
    assert app.select_sources(scored_sources(), issue_number=9, min_score=0.99) == []


@pytest.fixture
def triage():
    triage = object.__new__(app.Triage)
    triage.repository = "huggingface/sentence-transformers"
    return triage


@pytest.mark.parametrize("value, number", [
    ("4426", 4426),
    (" https://github.com/huggingface/sentence-transformers/issues/2991/ ", 2991),
])
def test_issue_number_accepts_number_or_link(triage, value, number):
    assert triage.issue_number(value) == number


@pytest.mark.parametrize("value", ["0", "abc", "https://github.com/other/repo/issues/5"])
def test_issue_number_rejects_other_input(triage, value):
    with pytest.raises(ValueError):
        triage.issue_number(value)


def test_github_session_uses_token(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    assert app.github_session().headers["Authorization"] == "Bearer test-token"
    monkeypatch.delenv("GITHUB_TOKEN")
    assert "Authorization" not in app.github_session().headers


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeGitHub:
    def __init__(self):
        self.calls = 0

    def get(self, url, timeout):
        self.calls += 1
        return FakeResponse({"title": "Crash", "body": "trace", "html_url": "https://github.com/x/y/issues/5"})


class FakeEncoder:
    def encode(self, texts):
        return [[0.0]]


class FakeHead:
    def predict(self, embedding):
        return ["bug"]


def test_analyze_is_cached_between_analyze_and_draft(triage):
    from threading import Lock

    triage.github = FakeGitHub()
    triage.analysis_cache = {}
    triage.inference_lock = Lock()
    triage.classifier = FakeEncoder()
    triage.head = FakeHead()

    first = triage.analyze("5")
    second = triage.analyze("5")
    assert first is second
    assert triage.github.calls == 1
    assert first["type"] == "bug" and first["sources"] == []
