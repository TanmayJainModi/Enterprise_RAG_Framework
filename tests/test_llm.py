"""Choosing a language model and switching when it is busy. Nothing is sent over the network."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from app.generation import llm


def reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def set_keys(monkeypatch, gemini="", openai="", model=""):
    monkeypatch.setenv("GEMINI_API_KEY", gemini)
    monkeypatch.setenv("OPENAI_API_KEY", openai)
    monkeypatch.setenv("LLM_MODEL", model)


def test_picks_models_from_the_key_that_is_set(monkeypatch):
    set_keys(monkeypatch)
    assert llm.models() == [] and llm.model_name() is None and llm.connect() is None
    set_keys(monkeypatch, openai="k")
    assert llm.models() == llm.OPENAI_MODELS
    set_keys(monkeypatch, gemini="k", openai="k")
    assert llm.models() == llm.GEMINI_MODELS
    set_keys(monkeypatch, gemini="k", model="gemini-other")
    assert llm.models() == ["gemini-other", *llm.GEMINI_MODELS[1:]]


@pytest.mark.parametrize("first", [RuntimeError("busy"), reply(""), reply(None)])
def test_switches_model_when_the_first_is_busy_or_silent(monkeypatch, first):
    set_keys(monkeypatch, gemini="k")
    client = MagicMock()
    client.chat.completions.create.side_effect = [first, reply("Answer [1].")]
    assert llm.ask(client, []).choices[0].message.content == "Answer [1]."
    assert [c.kwargs["model"] for c in client.chat.completions.create.call_args_list] == llm.GEMINI_MODELS[:2]


def test_raises_when_every_model_fails(monkeypatch):
    set_keys(monkeypatch, gemini="k")
    client = MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("down")
    with pytest.raises(RuntimeError, match="down"):
        llm.ask(client, [])
    limits = [c.kwargs["timeout"] for c in client.chat.completions.create.call_args_list]
    assert limits == [llm.QUICK_TIMEOUT, llm.QUICK_TIMEOUT, llm.LAST_TIMEOUT]


def test_lead_in_lines_are_not_claims_but_uncited_facts_are():
    from app.verification.claim_verifier import ClaimVerifier
    split = ClaimVerifier.extract_sentence_claims
    assert len(split("The limits are as follows:\n\n* **Severity 2:** within 60 minutes [1].")) == 1
    assert len(split("Severity 2 has a limit. It is 60 minutes [1].")) == 2
    assert len(split("The credit is 50 percent:")) == 1


def test_a_claim_may_join_facts_from_the_blocks_it_cites():
    from app.generation.context import CitationBlock
    from app.verification.claim_verifier import ClaimVerifier
    blocks = [
        CitationBlock(citation_id=i, parent_id=str(i), filename="f", parent_text=t, highest_score=1)
        for i, t in enumerate(["Priya Nair manages the Payments Team.", "The Payments Team owns the Checkout Service.",
                               "On 4 May the Checkout Service was unavailable."], start=1)
    ]
    check = lambda answer: ClaimVerifier().verify_answer("q", answer, blocks).is_fully_grounded
    claim = "Therefore, Priya Nair manages the team responsible for the 4 May outage"
    assert check(f"{claim} [1][2][3].")
    assert not check(f"{claim} [2].")
    assert not check("Omar Haddad founded the Lisbon office in 2019 [1][2][3].")
