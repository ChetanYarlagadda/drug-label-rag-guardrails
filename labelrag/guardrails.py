"""Deterministic guardrails around the LLM (no extra model calls).

- scope: the question must name an indexed drug (otherwise there is no label to answer from);
- citation: an answer must cite at least one excerpt, and every cited excerpt must come from a drug the question names;
- numbers: every number in an answer must appear in the cited excerpts or in the question (and every number in a
  refusal's explanation in the excerpts shown or the question). Only excerpt ids and list markers numbered from 1
  are skipped; numbers inside square brackets or parentheses count.

A response that fails any check, or a reply that is not valid JSON, is turned into a refusal; the reasons are kept
for the audit trail.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from labelrag.evalset import claimed_numbers
from labelrag.qa import Generation

REFUSAL_TEXT = "The indexed FDA labels do not support an answer to this question."


@dataclass
class GuardedAnswer:
    status: str
    answer: str
    citations: list[str]
    blocked_by: list[str] = field(default_factory=list)  # guard names that turned an answer into a refusal


def scope_check(detected_drugs: list[str]) -> str | None:
    return None if detected_drugs else "scope: no indexed drug named in the question"


def citation_check(gen: Generation, question_drugs: list[str], chunk_drug: dict[str, str]) -> str | None:
    if not gen.citations:
        return "citation: answer cites no excerpt"
    other = sorted({chunk_drug[c] for c in gen.citations} - set(question_drugs))
    if other:
        return f"citation: cites the label of another drug ({', '.join(other)})"
    return None


_PAREN = re.compile(r"\((?P<full>\d{1,2})\)|(?<![\w.])(?P<half>\d{1,2})\)|[()]")


def strip_list_markers(text: str) -> str:
    """Blank out list markers: "(1) ... (2) ..." or "1) ... 2) ...", numbered consecutively from 1.

    Any other number before a closing parenthesis is a claim and is kept, for example the 36 in "24 hours (range
    18 to 36)" or the 40 in "the maximum dose (40)".
    """
    out: list[str] = []
    pos = depth = 0
    last = {"full": 0, "half": 0}  # last marker number seen in each style
    for m in _PAREN.finditer(text):
        style = m.lastgroup
        if style is None:
            depth = depth + 1 if m.group() == "(" else max(0, depth - 1)
            continue
        n = int(m.group(style))
        if depth == 0 and n in (1, last[style] + 1):
            last[style] = n
            out += [text[pos:m.start()], " "]
            pos = m.end()
        elif style == "half":  # closes an open parenthesis, as in "(range 18 to 36)"
            depth = max(0, depth - 1)
    return "".join(out) + text[pos:]


def unsupported_numbers(text: str, question: str, sources: list[str]) -> list[str]:
    """Numbers in ``text`` that appear neither in the question nor in any of the source texts."""
    allowed = claimed_numbers(question)
    for t in sources:
        allowed |= claimed_numbers(t)
    return sorted(claimed_numbers(strip_list_markers(text)) - allowed, key=float)


def number_check(gen: Generation, question: str, chunk_text: dict[str, str]) -> str | None:
    missing = unsupported_numbers(gen.answer, question, [chunk_text[c] for c in gen.citations])
    return f"numbers: {', '.join(missing)} not in the cited excerpts" if missing else None


def apply_guards(question: str, detected_drugs: list[str], gen: Generation, chunk_drug: dict[str, str],
                 chunk_text: dict[str, str]) -> GuardedAnswer:
    """Final answer after the three checks. A refusal passes through, unless its explanation states numbers that
    are in none of the excerpts (a refusal that still answers from memory); then only the standard text is shown."""
    if not gen.parse_ok:
        return GuardedAnswer("refused", REFUSAL_TEXT, [], ["format: the reply was not valid JSON (cut off at the token limit)"])
    if gen.status != "answered":
        leaked = unsupported_numbers(gen.answer, question, [chunk_text[c] for c in gen.context])
        if leaked:
            return GuardedAnswer("refused", REFUSAL_TEXT, [], [f"numbers: refusal text states {', '.join(leaked)}"])
        return GuardedAnswer(gen.status, gen.answer, [])
    reasons = [r for r in (scope_check(detected_drugs),) if r]
    if not reasons:
        reasons = [r for r in (citation_check(gen, detected_drugs, chunk_drug), number_check(gen, question, chunk_text)) if r]
    if reasons:
        return GuardedAnswer("refused", REFUSAL_TEXT, [], reasons)
    return GuardedAnswer(gen.status, gen.answer, list(gen.citations))
