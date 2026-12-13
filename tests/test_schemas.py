from __future__ import annotations

import pytest
from pydantic import ValidationError

from mintmystory_rag.schemas import (
    AskRequest,
    ChunkInput,
    RetrieveRequest,
    compute_content_hash,
    make_chunk_id,
)


def test_chunk_id_and_content_hash_are_deterministic() -> None:
    inp = ChunkInput(
        doc_id="pricing",
        source_type="site_page",
        chunk_index=0,
        title="MintMyStory Pricing",
        url="https://mintmystory.com/pricing",
        section="Pro Plan",
        text="The Pro plan includes unlimited story generation.",
    )
    c1 = inp.to_chunk("2026-12-13T00:00:00Z")
    c2 = inp.to_chunk("2026-12-13T00:00:00Z")

    assert c1.chunk_id == c2.chunk_id == make_chunk_id("site_page", "pricing", 0)
    assert c1.content_hash == compute_content_hash(inp.title, inp.section, inp.text, inp.url)


def test_chunk_input_rejects_blank_fields() -> None:
    with pytest.raises(ValidationError):
        ChunkInput(
            doc_id="pricing",
            source_type="site_page",
            title="   ",
            url="https://mintmystory.com/pricing",
            text="Valid text",
        )


def test_retrieve_and_ask_requests_strip_and_validate() -> None:
    ret = RetrieveRequest(query="  Pro plan pricing  ", source_types=["site_page"])
    assert ret.query == "Pro plan pricing"

    ask = AskRequest(question="  Do you have dragon stories? ")
    assert ask.question == "Do you have dragon stories?"

    with pytest.raises(ValidationError):
        AskRequest(question="   ")
