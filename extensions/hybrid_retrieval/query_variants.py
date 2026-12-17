from typing import Any, Optional

VALID_QUERY_MODES = ("q1_sym", "q2_q_desc", "q3_desc_only", "q4_q_target_desc")


def build_e5_query(
    question: str,
    missing_facts: Optional[list[dict[str, Any]]],
    mode: str = "q1_sym",
    turn: int = 0,
    max_facts: Optional[int] = None,
    dataset_name: Optional[str] = None,
) -> str:
    """
    Build the semantic retrieval query passed to the E5 reranker.

    Constructs a query string from the original question and the structured
    gap items (`missing_facts`) emitted by S2G-Judge, decoupling E5's query
    formulation from the lexical query used by BM25. The E5 prefix
    (`"query: "`) is intentionally NOT added here; it is applied later by
    `utils.e5_utils.build_e5_query_text`.

    Args:
        question: Original user question.
        missing_facts: List of structured gap-item dicts predicted by
            S2G-Judge (expected keys: `category`, `target`, `slot`,
            `description`), or None/empty if unavailable.
        mode: Query construction strategy. Must be one of `VALID_QUERY_MODES`:
            - `"q1_sym"`: Symmetric baseline matching BM25
            (`question + target + slot`, falling back to `description`).
            - `"q2_q_desc"`: Appends natural-language `description` fields to
            `question` (falling back to `target + slot`).
            - `"q3_desc_only"`: Uses only `description` fields for turns >= 1
            to avoid drift toward hop-1 entities; falls back to `question`
            at turn 0 or when no valid gap phrase is extracted.
            - `"q4_q_target_desc"`: Appends `target` and `description` to
            `question`, avoiding duplicating `target` if already contained
            in `description`.
        turn: Zero-based retrieval turn index (used by `"q3_desc_only"`).
        max_facts: Maximum number of gap items to incorporate. If None,
            defaults to 1 for `"triviaqa"` and 3 otherwise, matching
            `inference_bm25.build_query_from_missing`.
        dataset_name: Dataset identifier (e.g., `"hotpotqa"`, `"triviaqa"`,
            `"2wikimultihopqa"`), used to infer `max_facts` when None.

    Returns:
        Formatted query string ready to be prefixed and encoded by E5.

    Raises:
        ValueError: If `mode` is not in `VALID_QUERY_MODES`.    
    """

    if mode not in VALID_QUERY_MODES: 
        raise ValueError(f"Invalid query mode '{mode}'. Expected one of {VALID_QUERY_MODES}.")
    
    question_cleaned = str(question or "").strip()

    # Match inference_bm25.build_query_from_missing defaults (single-hop vs multi-hop).
    if max_facts is None: 
        max_facts = 1 if str(dataset_name).strip().lower() == "triviaqa" else 3
    
    # At turn 0 there is no bridge entity yet, so gap-only mode falls back to the question.
    if not missing_facts or (mode == "q3_desc_only" and turn == 0): 
        return question_cleaned

    phrases: list[str] = []
    # First max_facts missing_facts's elements:
    for fact in missing_facts[:max_facts]:
        if not isinstance(fact, dict): 
            continue

        # extract and clean target, slot, description
        target, slot, description = (
            str(fact.get(key) or "").strip()
            for key in ("target", "slot", "description")
        )

        # Build the phrase to join with question based on the passed mode
        phrase = ""
        if mode == "q1_sym":
            if target and slot:
                phrase = f"{target} {slot}"
            elif description:
                phrase = description

        elif mode in  ("q2_q_desc", "q3_desc_only"):
            if description:
                phrase = description
            elif target and slot:
                phrase = f"{target} {slot}"
 
        elif mode == "q4_q_target_desc":
            if target and description:
                phrase = ( 
                    description if target.lower() in description.lower() 
                    else f"{target} {description}"
                )
            elif description:
                phrase = description
            elif target and slot:
                phrase = f"{target} {slot}"

        if phrase: 
            phrases.append(phrase)

    if not phrases:
        return question_cleaned
    
    if mode == "q3_desc_only": 
        return " ".join(phrases)

    return f"{question_cleaned} {' '.join(phrases)}".strip()