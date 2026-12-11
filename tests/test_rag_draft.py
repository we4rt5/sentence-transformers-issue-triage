import json
from types import SimpleNamespace

import pytest

from rag_draft import REFUSAL, generate_draft, is_refusal


@pytest.mark.parametrize("text", [
    "HUMAN_REVIEW_NEEDED",
    "HUMAN_REVIEW_NEEDED.",
    "human review needed",
    "**HUMAN_REVIEW_NEEDED**\nThe sources do not cover ONNX export.",
])
def test_refusal_variants_are_detected(text):
    assert is_refusal(text)


@pytest.mark.parametrize("text", ["", "Use model.encode() [1].", "Human review is optional here."])
def test_normal_text_is_not_a_refusal(text):
    assert not is_refusal(text)


def message(text, stop_reason="end_turn"):
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.models = []
        self.messages = self

    def create(self, **kwargs):
        self.models.append(kwargs["model"])
        return self.replies.pop(0)


SOURCES = [{"title": "Docs", "source_url": "https://sbert.net", "text": "encode()"}]


def test_refusal_with_explanation_goes_to_human():
    client = FakeClient([message("HUMAN_REVIEW_NEEDED\nNot covered by the sources.")])
    result = generate_draft(client, "draft-model", "prompt", "question", SOURCES)
    assert result.status == "insufficient_sources"
    assert result.text == REFUSAL


def test_review_can_use_a_separate_model():
    client = FakeClient([
        message("Call model.encode() [1]."),
        message(json.dumps({"approved": True, "reason": "supported"})),
    ])
    result = generate_draft(client, "draft-model", "prompt", "question", SOURCES, review_model="review-model")
    assert result.status == "approved"
    assert client.models == ["draft-model", "review-model"]


def test_rejected_review_returns_refusal():
    client = FakeClient([
        message("The author uses a GPU [1]."),
        message(json.dumps({"approved": False, "reason": "invented detail"})),
    ])
    result = generate_draft(client, "m", "prompt", "question", SOURCES)
    assert result.status == "review_rejected"
    assert result.text == REFUSAL
