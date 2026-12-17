"""
Unit tests for `extensions.hybrid_retrieval.query_variants.build_e5_query`.

Covers:
- Input validation, whitespace/None normalization, and malformed gap items.
- All four E5 query modes (`q1_sym`, `q2_q_desc`, `q3_desc_only`, `q4_q_target_desc`)
  including fallback behavior and target deduplication.
- Dataset-specific `max_facts` defaults and explicit overrides.
"""

import pytest

from extensions.hybrid_retrieval.query_variants import (
    VALID_QUERY_MODES,
    build_e5_query,
)

SAMPLE_QUESTION = "In which country was the director of Home Alone born?"
SAMPLE_GAPS = [
    {
        "category": "relation",
        "target": "Home Alone",
        "slot": "director",
        "description": "The director of Home Alone.",
    },
    {
        "category": "attribute",
        "target": "Chris Columbus",
        "slot": "birth_country",
        "description": "Country of birth.",
    },
]


def test_invalid_mode_raises_value_error():
    with pytest.raises(ValueError, match="Invalid query mode"):
        build_e5_query(SAMPLE_QUESTION, SAMPLE_GAPS, mode="unknown_mode")


@pytest.mark.parametrize("mode", VALID_QUERY_MODES)
@pytest.mark.parametrize("missing_facts", [None, []])
def test_empty_or_none_missing_facts_returns_cleaned_question(mode, missing_facts):
    result = build_e5_query(
        f"  {SAMPLE_QUESTION}  ",
        missing_facts,
        mode=mode,
        turn=1,
    )
    assert result == SAMPLE_QUESTION


def test_q1_sym_standard_and_fallback():
    gaps = [
        {"target": "Home Alone", "slot": "director", "description": "Ignored desc"},
        {"target": "Chris Columbus", "slot": "", "description": "Country of birth."},
    ]
    result = build_e5_query(
        SAMPLE_QUESTION,
        gaps,
        mode="q1_sym",
        dataset_name="hotpotqa",
    )
    assert result == f"{SAMPLE_QUESTION} Home Alone director Country of birth."


def test_q2_q_desc_standard_and_fallback():
    gaps = [
        {"target": "Home Alone", "slot": "director", "description": "The director of Home Alone."},
        {"target": "Chris Columbus", "slot": "birth_country", "description": "   "},
    ]
    result = build_e5_query(
        SAMPLE_QUESTION,
        gaps,
        mode="q2_q_desc",
        dataset_name="hotpotqa",
    )
    assert (
        result
        == f"{SAMPLE_QUESTION} The director of Home Alone. Chris Columbus birth_country"
    )


def test_q3_desc_only_turn0_falls_back_to_question():
    result = build_e5_query(
        SAMPLE_QUESTION,
        SAMPLE_GAPS,
        mode="q3_desc_only",
        turn=0,
        dataset_name="hotpotqa",
    )
    assert result == SAMPLE_QUESTION


def test_q3_desc_only_turn1_uses_only_descriptions_and_fallback():
    gaps = [
        {"target": "Home Alone", "slot": "director", "description": "The director of Home Alone."},
        {"target": "Chris Columbus", "slot": "birth_country", "description": ""},
    ]
    result = build_e5_query(
        SAMPLE_QUESTION,
        gaps,
        mode="q3_desc_only",
        turn=1,
        dataset_name="hotpotqa",
    )
    assert result == "The director of Home Alone. Chris Columbus birth_country"


def test_q4_target_deduplication_is_case_insensitive():
    gaps = [
        # "home alone" already in description -> not duplicate
        {"target": "home alone", "slot": "director", "description": "The director of Home Alone."},
        # "Chris Columbus" isn't in description -> it must be placed before
        {"target": "Chris Columbus", "slot": "birth_country", "description": "Country of birth."},
    ]
    result = build_e5_query(
        SAMPLE_QUESTION,
        gaps,
        mode="q4_q_target_desc",
        dataset_name="hotpotqa",
    )
    assert (
        result
        == f"{SAMPLE_QUESTION} The director of Home Alone. Chris Columbus Country of birth."
    )


def test_q4_fallbacks_when_target_or_description_missing():
    gaps = [
        {"target": "", "slot": "director", "description": "Only description here."},
        {"target": "Chris Columbus", "slot": "birth_country", "description": None},
    ]
    result = build_e5_query(
        SAMPLE_QUESTION,
        gaps,
        mode="q4_q_target_desc",
    )
    assert (
        result
        == f"{SAMPLE_QUESTION} Only description here. Chris Columbus birth_country"
    )


def test_max_facts_defaults_by_dataset_and_explicit_override():
    four_gaps = [
        {"target": f"Entity{i}", "slot": f"slot{i}", "description": f"Desc {i}"}
        for i in range(1, 5)
    ]

    # TriviaQA -> default 1
    res_trivia = build_e5_query(
        "Q?", four_gaps, mode="q1_sym", dataset_name="  TriviaQA "
    )
    assert res_trivia == "Q? Entity1 slot1"

    # HotpotQA and None -> default 3
    res_hotpot = build_e5_query(
        "Q?", four_gaps, mode="q1_sym", dataset_name="hotpotqa"
    )
    res_none = build_e5_query("Q?", four_gaps, mode="q1_sym", dataset_name=None)
    assert res_hotpot == "Q? Entity1 slot1 Entity2 slot2 Entity3 slot3"
    assert res_none == "Q? Entity1 slot1 Entity2 slot2 Entity3 slot3"

    # Override -> max_facts=2 even on TriviaQA
    res_override = build_e5_query(
        "Q?", four_gaps, mode="q1_sym", max_facts=2, dataset_name="triviaqa"
    )
    assert res_override == "Q? Entity1 slot1 Entity2 slot2"


def test_malformed_items_and_none_fields_are_handled_safely():
    malformed_gaps = [
        "not_a_dict",
        123,
        {"target": None, "slot": None, "description": "  "},
    ]
    # All elements are unusable -> fallback on question
    assert build_e5_query(SAMPLE_QUESTION, malformed_gaps, mode="q1_sym") == SAMPLE_QUESTION

    mixed_gaps = [
        "not_a_dict",
        {"target": "Chris Columbus", "slot": "birth_country", "description": None},
    ]
    assert (
        build_e5_query(SAMPLE_QUESTION, mixed_gaps, mode="q1_sym")
        == f"{SAMPLE_QUESTION} Chris Columbus birth_country"
    )


def test_blank_or_none_question_produces_no_leading_space():
    result = build_e5_query(
        None,
        [{"target": "Chris Columbus", "slot": "birth_country"}],
        mode="q1_sym",
    )
    assert result == "Chris Columbus birth_country"
    assert build_e5_query("   ", [], mode="q1_sym") == ""