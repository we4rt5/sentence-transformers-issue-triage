"""Test setup: stub heavy model libraries so tests run without torch."""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if "sentence_transformers" not in sys.modules:
    stub = types.ModuleType("sentence_transformers")

    class SentenceTransformer:  # pragma: no cover - never loaded in tests
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Models are not loaded in unit tests.")

    stub.SentenceTransformer = SentenceTransformer
    stub.util = types.SimpleNamespace(cos_sim=None)
    sys.modules["sentence_transformers"] = stub
