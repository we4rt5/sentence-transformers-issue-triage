import build_index

PAGE = """
<html><body><main>
<h1>Semantic Search</h1>
<p>Intro paragraph.</p>
<section id="manual-implementation">
  <h2>Manual Implementation</h2>
  <p>Embed the corpus and the query.</p>
  <pre>scores = model.similarity(q, corpus)</pre>
  <p>Then take the top results.</p>
  <pre>torch.topk(scores, k=2)</pre>
</section>
<nav><p>Navigation text</p></nav>
</main></body></html>
"""

SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url><loc>https://sbert.net/docs/a.html</loc></url>
  <url><loc>https://sbert.net/examples/b.html</loc></url>
  <url><loc>https://sbert.net/docs/c.html</loc></url>
</urlset>"""


class FakeResponse:
    def __init__(self, url, content):
        self.url = url
        self.content = content.encode()

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self, pages):
        self.pages = pages

    def get(self, url, params=None, timeout=None):
        return FakeResponse(url, self.pages[url])


def test_code_blocks_become_separate_fragments():
    url = "https://sbert.net/search.html"
    fragments = list(build_index.doc_sources(FakeSession({url: PAGE}), [url]))
    titles = [title for title, _, _ in fragments]
    texts = [text for _, text, _ in fragments]

    assert ("Semantic Search", "Intro paragraph.", url) in fragments
    section = [f for f in fragments if f[2].endswith("#manual-implementation")]
    assert [t for t, _, _ in section] == [
        "Manual Implementation",
        "Manual Implementation (code example)",
        "Manual Implementation (code example)",
    ]
    assert "Embed the corpus and the query.\n\nThen take the top results." in texts
    assert not any("topk" in text and "Embed" in text for text in texts)
    assert not any("Navigation" in text for text in texts)
    assert titles.count("Manual Implementation (code example)") == 2


def test_long_prose_is_chunked_with_overlap():
    words = [f"w{i}" for i in range(400)]
    chunks = build_index.chunk_text(" ".join(words), size=180, overlap=30)
    assert all(len(chunk.split()) <= 180 for chunk in chunks)
    assert chunks[0].split()[-30:] == chunks[1].split()[:30]
    assert chunks[-1].split()[-1] == "w399"
    assert build_index.chunk_text("short text") == ["short text"]
    assert build_index.chunk_text("   ") == []


def test_sitemap_urls_filters_by_prefix():
    url = "https://sbert.net/sitemap.xml"
    session = FakeSession({url: SITEMAP})
    assert build_index.sitemap_urls(session, url, prefix="https://sbert.net/docs/") == [
        "https://sbert.net/docs/a.html",
        "https://sbert.net/docs/c.html",
    ]
    assert len(build_index.sitemap_urls(session, url, limit=2)) == 2


def test_session_uses_github_token(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    assert build_index.make_session().headers["Authorization"] == "Bearer test-token"


def test_sitemap_index_is_followed():
    index = """<?xml version="1.0"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <sitemap><loc>https://sbert.net/sitemap-1.xml</loc></sitemap>
</sitemapindex>"""
    session = FakeSession({
        "https://sbert.net/sitemap.xml": index,
        "https://sbert.net/sitemap-1.xml": SITEMAP,
    })
    assert len(build_index.sitemap_urls(session, "https://sbert.net/sitemap.xml")) == 3
