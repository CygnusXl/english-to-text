"""Tests for the rule-based tidy step and the tokenizer (no language model needed)."""

import json
from pathlib import Path

from src.context_fix import WordPiece, apply_replacements, detok, tidy_lines

FIXTURES = json.loads((Path(__file__).parent / "js" / "fixtures" / "context.json").read_text(encoding="utf-8"))


def test_detok_spacing_and_contractions():
    assert detok("The cat ' s hat , and ( this ) is it .") == "The cat's hat, and (this) is it."
    assert detok("  spaced   out  ,  text  ") == "spaced out, text"


def test_tidy_capitals_and_lone_i():
    assert tidy_lines(["i think i ' m right ."]) == ["I think I'm right."]
    assert tidy_lines(["we met John .", "he was kind"]) == ["We met John.", "He was kind"]
    assert tidy_lines(["we met John", "and he was kind"]) == ["We met John", "and he was kind"]


def test_tidy_matches_javascript_fixtures():
    assert tidy_lines(FIXTURES["tidy"]["in"]) == FIXTURES["tidy"]["out"]


def test_wordpiece_special_tokens_and_fixtures():
    wp = WordPiece()
    assert (wp.cls, wp.sep, wp.mask, wp.unk) == (101, 102, 103, 100)
    for case in FIXTURES["tokens"]:
        assert wp.encode(case["text"]) == case["ids"], case["text"]


def test_apply_replacements_shifts_marks():
    line, marks = apply_replacements("isnoone to hear jou", [], [(0, 7, "is no one", "isnoone"), (16, 19, "you", "jou")])
    assert line == "is no one to hear you"
    assert [(line[s:e], o) for s, e, o in marks] == [("is no one", "isnoone"), ("you", "jou")]
    line2, marks2 = apply_replacements(line, marks, [(10, 12, "two", "to")])
    assert line2 == "is no one two hear you"
    assert [line2[s:e] for s, e, _ in marks2] == ["is no one", "two", "you"]
