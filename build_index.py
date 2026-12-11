"""Build a search index for a public GitHub repository."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urljoin
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
MAINTAINERS = {"MEMBER", "COLLABORATOR", "OWNER"}
# all-MiniLM-L6-v2 truncates input at 256 word pieces. About 180 words keeps a
# chunk inside that limit, so the vector describes the whole chunk.
CHUNK_WORDS = 180
CHUNK_OVERLAP = 30


def make_session():
    """Session for docs and the GitHub API, authenticated if GITHUB_TOKEN is set.

    Without a token GitHub allows 60 API requests per hour; with one, 5000.
    """
    session = requests.Session()
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        session.headers["Authorization"] = f"Bearer {token}"
    return session


def chunk_text(text, size=CHUNK_WORDS, overlap=CHUNK_OVERLAP):
    """Split long prose into overlapping word windows."""
    words = text.split()
    if len(words) <= size:
        return [text] if words else []
    step = size - overlap
    return [" ".join(words[start:start + size]) for start in range(0, len(words) - overlap, step)]


def sitemap_urls(session, sitemap, prefix=None, limit=None):
    """Read page URLs from a sitemap.xml, optionally keeping only one URL prefix."""
    root = ET.fromstring(get(session, sitemap).content)
    locations = [node.text.strip() for node in root.iter() if node.tag.endswith("loc") and node.text]
    if root.tag.endswith("sitemapindex"):
        # A sitemap index lists other sitemaps; read each of them.
        urls = [url for child in locations for url in sitemap_urls(session, child)]
    else:
        urls = locations
    if prefix:
        urls = [url for url in urls if url.startswith(prefix)]
    return urls[:limit] if limit else urls


def get(session, url, **params):
    response = session.get(url, params=params, timeout=20)
    response.raise_for_status()
    return response


def doc_sources(session, urls):
    """Yield (title, text, url) fragments for documentation pages.

    Each h2 section is split into prose and code: prose is chunked to fit the
    encoder, and every code block becomes its own fragment, so a search can
    return the example separately from the explanation.
    """
    for url in urls:
        response = get(session, url)
        soup = BeautifulSoup(response.content, "html.parser")
        content = soup.select_one("main, [role=main], article") or soup.body or soup
        for unwanted in content.select("nav, footer, script, style, form, aside"):
            unwanted.decompose()

        page_title = content.find("h1") or soup.title
        title = page_title.get_text(" ", strip=True) if page_title else url
        section_url = response.url
        prose, code = [], []

        def flush():
            for chunk in chunk_text("\n\n".join(prose)):
                yield title, chunk, section_url
            for example in code:
                yield f"{title} (code example)", example, section_url

        for element in content.select("h2, p, pre, li"):
            if element.name == "h2":
                yield from flush()
                prose, code = [], []
                title = element.get_text(" ", strip=True)
                anchor = element.get("id") or element.parent.get("id")
                section_url = urljoin(response.url, f"#{anchor}") if anchor else response.url
            elif element.name == "pre":
                text = element.get_text(strip=False).strip()
                if text:
                    code.append(text)
            elif not element.find_parent("li"):
                text = element.get_text(" ", strip=True)
                if text:
                    prose.append(text)
        yield from flush()


def reply_sources(session, repo, limit):
    url = f"https://api.github.com/repos/{repo}/issues"
    params = {"state": "closed", "sort": "created", "direction": "desc", "per_page": 50}
    remaining = limit
    while url and remaining:
        response = get(session, url, **params)
        for issue in response.json():
            if "pull_request" in issue:
                continue
            remaining -= 1
            if issue["comments"]:
                comments = get(session, issue["comments_url"], per_page=100).json()
                for comment in comments:
                    if comment["author_association"] in MAINTAINERS and comment.get("body"):
                        yield {
                            "title": issue["title"],
                            "text": f"Question:\n{issue['body'] or ''}\n\nMaintainer reply:\n{comment['body']}",
                            "source_url": comment["html_url"],
                            "source": "github",
                            "issue_number": issue["number"],
                        }
            if remaining == 0:
                break
        url = response.links.get("next", {}).get("url")
        params = {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="GitHub owner/repository")
    parser.add_argument("--docs", nargs="+", default=[], help="Public documentation pages")
    parser.add_argument("--sitemap", help="sitemap.xml of the documentation, to index every page")
    parser.add_argument("--sitemap-prefix", help="Only index sitemap URLs that start with this prefix")
    parser.add_argument("--max-pages", type=int, help="Upper limit on pages taken from the sitemap")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--issues", type=int, default=15, help="How many recently closed issues to inspect")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][\w.-]*/[a-zA-Z0-9][\w.-]*", args.repo, re.ASCII):
        parser.error("--repo must be in owner/repository format.")
    if args.issues < 0:
        parser.error("--issues must be zero or larger.")
    if not args.docs and not args.sitemap:
        parser.error("Provide documentation pages with --docs or a --sitemap.")
    destination = args.output.resolve()
    if destination.exists():
        parser.error("Choose a new --output directory.")
    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        with make_session() as session:
            pages = list(args.docs)
            if args.sitemap:
                pages += sitemap_urls(session, args.sitemap, args.sitemap_prefix, args.max_pages)
            pages = list(dict.fromkeys(pages))
            rows = [
                {"title": title, "text": text, "source_url": url, "source": "docs", "issue_number": None}
                for title, text, url in doc_sources(session, pages)
            ]
            rows.extend(reply_sources(session, args.repo, args.issues))

        if not rows:
            parser.error("No text was found in the supplied documentation or issues.")

        assets = ROOT / "artifacts"
        encoder = SentenceTransformer(str(assets / "retrieval_encoder"), local_files_only=True)
        sources = pd.DataFrame(rows)
        sources["issue_number"] = sources["issue_number"].astype("Int64")
        vectors = encoder.encode((sources["title"] + "\n\n" + sources["text"]).tolist(), show_progress_bar=False)

        with TemporaryDirectory(dir=destination.parent) as temp:
            bundle = Path(temp) / "bundle"
            bundle.mkdir()
            for model in ("retrieval_encoder", "sorter_encoder"):
                shutil.copytree(assets / model, bundle / model)
            shutil.copy2(assets / "sorter_head.joblib", bundle / "sorter_head.joblib")
            sources.to_json(bundle / "sources.jsonl", orient="records", lines=True, force_ascii=False)
            np.save(bundle / "source_vectors.npy", vectors, allow_pickle=False)
            (bundle / "repository.json").write_text(json.dumps({"repository": args.repo}) + "\n")
            bundle.rename(destination)
    except (OSError, requests.RequestException, ET.ParseError) as error:
        parser.exit(1, f"Could not build index: {error}\n")

    print(f"Saved {len(sources)} sources for {args.repo} to {destination}")


if __name__ == "__main__":
    main()
