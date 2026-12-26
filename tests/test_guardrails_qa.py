import json

from labelrag.guardrails import REFUSAL_TEXT, apply_guards, unsupported_numbers
from labelrag.llm import CachedChat, ChatReply
from labelrag.qa import Generation, generate, parse_reply
from labelrag.retrieval import rrf, top_k

import numpy as np


class FakeLLM:
    """Returns scripted JSON replies and counts calls."""

    name = "fake"
    options: dict = {}

    def __init__(self, replies: list[dict]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def chat(self, messages, schema, max_tokens):
        self.calls += 1
        return ChatReply(json.dumps(self.replies[(self.calls - 1) % len(self.replies)]), 0.1)


def test_parse_reply_maps_excerpt_ids_to_chunks():
    ctx = ["a:x:00", "a:y:00", "b:z:00"]
    status, answer, valid, invalid, ok = parse_reply(
        json.dumps({"answer": "It is 5 mg (C2).", "citations": ["C1", "[C2]", "C9"], "status": "answered"}), ctx)
    assert ok and status == "answered" and valid == ["a:x:00", "a:y:00"] and invalid == ["C9"]
    assert parse_reply("not json", ctx)[0] == "refused"


def _gen(answer: str, cites: list[str], status: str = "answered") -> Generation:
    return Generation(status, answer, cites, [], cites)


def test_guards_block_other_drug_citations_and_unsupported_numbers(chunks):
    chunk_drug = {c.chunk_id: c.drug_id for c in chunks}
    chunk_text = {c.chunk_id: c.text for c in chunks}
    q = "What is the molecular weight of alphazol?"
    ok = apply_guards(q, ["alphazol"], _gen("It is 165.62.", ["alphazol:description:00"]), chunk_drug, chunk_text)
    assert ok.status == "answered" and ok.blocked_by == []
    wrong_drug = apply_guards(q, ["alphazol"], _gen("It is 441.53.", ["betamab:description:00"]), chunk_drug, chunk_text)
    assert wrong_drug.status == "refused" and wrong_drug.answer == REFUSAL_TEXT
    assert wrong_drug.blocked_by[0].startswith("citation: cites the label of another drug")
    invented = apply_guards(q, ["alphazol"], _gen("It is 129.16.", ["alphazol:description:00"]), chunk_drug, chunk_text)
    assert invented.status == "refused" and invented.blocked_by[0].startswith("numbers: 129.16")
    uncited = apply_guards(q, ["alphazol"], _gen("It is 165.62.", []), chunk_drug, chunk_text)
    assert uncited.blocked_by[0] == "citation: answer cites no excerpt"
    no_drug = apply_guards("Who won the World Cup?", [], _gen("France.", ["alphazol:description:00"]), chunk_drug, chunk_text)
    assert no_drug.status == "refused" and no_drug.blocked_by[0].startswith("scope")
    refusal = apply_guards(q, ["alphazol"], _gen("Not in the excerpts.", [], "refused"), chunk_drug, chunk_text)
    assert refusal.status == "refused" and refusal.answer == "Not in the excerpts."
    leaky = Generation("refused", "I cannot use the excerpts, but it is 129.16 g/mol.", [], [], ["alphazol:description:00"])
    sanitised = apply_guards(q, ["alphazol"], leaky, chunk_drug, chunk_text)
    assert sanitised.answer == REFUSAL_TEXT and sanitised.blocked_by[0].startswith("numbers: refusal text states 129.16")
    listed = apply_guards(q, ["alphazol"], _gen("Risks: 1) acidosis 2) weight 165.62.", ["alphazol:description:00"]),
                          chunk_drug, chunk_text)
    assert listed.status == "answered"  # list markers are not numeric claims


def test_number_guard_sees_numbers_in_square_brackets(chunks):
    """Only excerpt ids are skipped: a bracketed number is still a claim in the answer and still support in a label."""
    chunk_drug = {c.chunk_id: c.drug_id for c in chunks}
    chunk_text = {c.chunk_id: c.text for c in chunks}
    q = "What is the molecular weight of alphazol?"
    hidden = apply_guards(q, ["alphazol"], _gen("It is [129.16 g/mol] (C1).", ["alphazol:description:00"]),
                          chunk_drug, chunk_text)
    assert hidden.status == "refused" and hidden.blocked_by == ["numbers: 129.16 not in the cited excerpts"]
    ids_only = apply_guards(q, ["alphazol"], _gen("It is 165.62 [C1] [C1, C2] [1].", ["alphazol:description:00"]),
                            chunk_drug, chunk_text)
    assert ids_only.status == "answered" and ids_only.blocked_by == []
    label = "Estimate creatinine clearance as [140 - age (years)] x weight (kg) / [72 x serum creatinine (mg/dL)]."
    assert unsupported_numbers("Use (140 - age) x weight / (72 x creatinine).", "How is CrCl estimated?", [label]) == []
    assert unsupported_numbers("Use (150 - age) x weight / 72.", "How is CrCl estimated?", [label]) == ["150"]


def test_number_guard_checks_numbers_before_a_closing_parenthesis():
    """Only "(1) ... (2) ..." and "1) ... 2) ..." are list markers; "(range 18 to 36)" states a value."""
    label = "The half-life is 24 hours (range 18 to 30)."
    q = "What is the half-life?"
    assert unsupported_numbers("It is 24 hours (range 18 to 30).", q, [label]) == []
    assert unsupported_numbers("It is 24 hours (range 18 to 36).", q, [label]) == ["36"]
    assert unsupported_numbers("It is about a day (24), at most (40).", q, [label]) == ["40"]
    for listed in ("(1) 24 hours, (2) 18 (adults), (3) 30.", "1) 24 hours (18 to 30) 2) longer in adults 3) unknown.",
                   "Young: 1) 24 2) 18. Old: 1) 30 2) unknown."):
        assert unsupported_numbers(listed, q, [label]) == []
    assert unsupported_numbers("1) 24 hours (18 to 36) 2) unknown.", q, [label]) == ["36"]


def test_generate_uses_cache(tmp_path, chunks):
    fake = FakeLLM([{"answer": "Store at 20° to 25°C.", "citations": ["C1"], "status": "answered"}])
    llm = CachedChat(fake, tmp_path / "cache.sqlite")
    ctx = [c for c in chunks if c.section == "how_supplied"]
    g1 = generate(llm, "guarded", "At what temperature should alphazol be stored?", ctx)
    g2 = generate(llm, "guarded", "At what temperature should alphazol be stored?", ctx)
    assert fake.calls == 1 and llm.hits == 1 and g2.cached and g1.citations == [ctx[0].chunk_id]
    generate(llm, "plain", "At what temperature should alphazol be stored?", ctx)  # another prompt is another key
    assert fake.calls == 2


def test_rrf_and_filtered_top_k():
    fused = rrf([[(1, 9.0), (2, 8.0)], [(2, 0.9), (3, 0.8)]], k=60)
    assert fused[0][0] == 2  # ranked by both lists
    scores = np.array([0.1, 0.9, 0.5, 0.7])
    assert [r for r, _ in top_k(scores, 2)] == [1, 3]
    assert [r for r, _ in top_k(scores, 2, np.array([0, 2]))] == [2, 0]
