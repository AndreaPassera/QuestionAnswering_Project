import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.multiquery_rrf import (
    bm25_multiquery_rrf_search_batch,
    build_anchor_query,
    build_queries_batch,
    build_queries_batch_v2,
    build_structured_aux_queries_v2,
    build_structured_queries,
    clean_gap_description,
    dedupe_queries,
    expand_abbreviations_in_query,
    extract_question_entities,
    parse_llm_queries_output,
    reciprocal_rank_fusion,
    rescore_rrf_by_title,
)
from utils.sbert_sentence_filter import (
    DEFAULT_SBERT_MODEL,
    build_sbert_query_views,
    filter_and_order_sentences_sbert,
)


@dataclass
class _FakeHit:
    docid: str
    score: float = 1.0


class _FakeSearcher:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []

    def search(self, query, k=50):
        self.calls.append((query, k))
        hits = self.mapping.get(query, [])
        return [_FakeHit(docid=d) for d in hits[:k]]


class TestMultiQueryRRF(unittest.TestCase):
    def test_dedupe_queries_preserves_order_and_caps(self):
        out = dedupe_queries(
            ["  Jason   DeLucia  nationality ", "jason delucia nationality", "UFC fight", "Extra"],
            max_queries=2,
            fallback="fallback",
        )
        self.assertEqual(out, ["Jason DeLucia nationality", "UFC fight"])

    def test_dedupe_queries_uses_fallback_when_empty(self):
        self.assertEqual(dedupe_queries(["", "   "], fallback="My question"), ["My question"])

    def test_structured_queries_turn_zero_empty_gaps(self):
        q = "What is the nationality of the director of Inception?"
        queries = build_structured_queries(q, missing_facts=[], max_queries=4)
        self.assertEqual(queries[0], q)
        self.assertEqual(len(queries), 2)
        self.assertIn("Inception", queries[1])
        self.assertNotIn("What", queries[1])

    def test_structured_queries_single_gap(self):
        q = "What was the nationality of the mixed martial artist who defeated Trent Jenkins?"
        gaps = [
            {
                "category": "attribute",
                "target": "Jason DeLucia",
                "slot": "nationality",
                "description": "Find the nationality of Jason DeLucia, who defeated Trent Jenkins.",
            }
        ]
        queries = build_structured_queries(q, gaps, max_queries=4, dataset_name="hotpotqa")
        self.assertEqual(len(queries), 4)
        self.assertEqual(queries[0], "Jason DeLucia nationality")
        self.assertIn("Jason DeLucia nationality", queries[1])
        self.assertEqual(queries[2], "Find the nationality of Jason DeLucia, who defeated Trent Jenkins.")
        self.assertEqual(queries[3], q)

    def test_structured_queries_multi_gap_comparison(self):
        q = "Were Scott Derrickson and Ed Wood of the same nationality?"
        gaps = [
            {"category": "attribute", "target": "Scott Derrickson", "slot": "nationality", "description": "Scott Derrickson nationality"},
            {"category": "attribute", "target": "Ed Wood", "slot": "nationality", "description": "Ed Wood nationality"},
        ]
        queries = build_structured_queries(q, gaps, max_queries=4, dataset_name="hotpotqa")
        self.assertEqual(queries[0], "Scott Derrickson nationality")
        self.assertEqual(queries[1], "Ed Wood nationality")
        self.assertIn("Scott Derrickson nationality Ed Wood nationality", queries[2])
        self.assertEqual(queries[3], q)

    def test_parse_llm_queries_json_fenced_and_fallback(self):
        raw_fenced = '```json\n{"queries": ["Jason DeLucia nationality", "Jason DeLucia UFC"]}\n```'
        self.assertEqual(
            parse_llm_queries_output(raw_fenced, max_queries=4),
            ["Jason DeLucia nationality", "Jason DeLucia UFC"],
        )

        raw_bullets = "- Query One\n2. Query Two\n- query one"
        self.assertEqual(parse_llm_queries_output(raw_bullets, max_queries=4), ["Query One", "Query Two"])

    def test_build_queries_batch_llm_and_fallback_and_hybrid(self):
        questions = ["Q1?", "Q2?"]
        gaps = [
            [{"target": "Alpha", "slot": "birthplace", "description": "Birthplace of Alpha"}],
            [{"target": "Beta", "slot": "founded", "description": "Year Beta founded"}],
        ]

        def fake_reasoner(**kwargs):
            self.assertEqual(len(kwargs["task_contents"]), 2)
            return [
                '{"queries": ["Alpha birthplace", "Alpha born city"]}',
                "not valid json at all\n{}\n",  # triggers fallback to structured
            ]

        llm_out = build_queries_batch(
            questions,
            gaps,
            mode="llm",
            max_queries=3,
            call_reasoner_fn=fake_reasoner,
        )
        self.assertEqual(llm_out[0], ["Alpha birthplace", "Alpha born city"])
        # Q2 fell back to structured
        self.assertEqual(llm_out[1][0], "Beta founded")

        hybrid_out = build_queries_batch(
            questions,
            gaps,
            mode="hybrid",
            max_queries=3,
            call_reasoner_fn=fake_reasoner,
        )
        self.assertEqual(hybrid_out[0][0], "Alpha birthplace")
        self.assertIn("Alpha born city", hybrid_out[0])
        self.assertEqual(len(hybrid_out[0]), 3)

    def test_reciprocal_rank_fusion_exact_math_and_tiebreak(self):
        # d2 appears at rank 2 in list1 and rank 1 in list2 -> 1/62 + 1/61
        # d1 appears at rank 1 in list1 only -> 1/61
        # d3 appears at rank 3 in list1 and rank 2 in list2 -> 1/63 + 1/62
        fused = reciprocal_rank_fusion(
            ranked_doc_id_lists=[["d1", "d2", "d3"], ["d2", "d3", "d4"]],
            rrf_k=60,
            top_k=3,
        )
        doc_ids = [d for d, _ in fused]
        self.assertEqual(doc_ids, ["d2", "d3", "d1"])
        self.assertAlmostEqual(fused[0][1], 1.0 / 62 + 1.0 / 61, places=10)
        self.assertAlmostEqual(fused[1][1], 1.0 / 63 + 1.0 / 62, places=10)
        self.assertAlmostEqual(fused[2][1], 1.0 / 61, places=10)

    def test_bm25_multiquery_rrf_search_batch_alignment_and_dedup(self):
        corpus = {
            "d1": {"title": "Doc 1", "text": "Text 1"},
            "d2": {"title": "Doc 2", "text": "Text 2"},
            "d3": {"title": "Doc 3", "text": "Text 3"},
            "d4": {"title": "Doc 4", "text": "Text 4"},
        }
        searcher = _FakeSearcher(
            {
                "q1a": ["d1", "d2", "missing_doc"],
                "q1b": ["d2", "d3"],
                "q2a": ["d4"],
            }
        )
        titles, texts, doc_ids = bm25_multiquery_rrf_search_batch(
            searcher=searcher,
            corpus=corpus,
            query_lists_batch=[["q1a", "q1b"], ["q2a"]],
            all_past_doc_ids=[["d1"], ["d4"]],
            k=2,
            remove_repeat_docs=True,
            rrf_k=60,
            rrf_candidate_k=10,
        )
        # Item 0: d1 excluded by past_doc_ids, missing_doc excluded by corpus -> d2 ranks #1 in both lists!
        self.assertEqual(doc_ids[0], ["d2", "d3"])
        self.assertEqual(titles[0], ["Doc 2", "Doc 3"])
        self.assertEqual(texts[0], ["Text 2", "Text 3"])

        # Item 1: d4 excluded -> sentinel returned
        self.assertEqual(doc_ids[1], [""])
        self.assertEqual(titles[1], ["No results found."])
        self.assertEqual(texts[1], ["No results found."])


class TestMultiQueryRRFv2(unittest.TestCase):
    def test_clean_gap_description_strips_boilerplate_and_purpose_clause(self):
        raw1 = "Find the ancestry of the Manchester Terrier to test the Gordon-Irish Setter link."
        self.assertEqual(clean_gap_description(raw1), "the ancestry of the Manchester Terrier")

        raw2 = "The nationality of Henry Roth is needed to determine if he was from England."
        self.assertEqual(clean_gap_description(raw2), "The nationality of Henry Roth")

        raw3 = "The name of the university in Lawrence, Kansas."
        self.assertEqual(clean_gap_description(raw3), "university in Lawrence, Kansas")

        raw4 = "The specific screenwriter who co-wrote 'Evolution'."
        self.assertEqual(clean_gap_description(raw4), "screenwriter who co-wrote Evolution")

    def test_extract_question_entities_handles_comparison_and_quotes(self):
        q1 = "Were Henry Roth and Robert Erskine Childers both from England?"
        ents1 = extract_question_entities(q1)
        self.assertIn("Henry Roth", ents1)
        self.assertIn("Robert Erskine Childers", ents1)

        q2 = "Are the Scotch Collie and the Manchester Terrier both breeds with Gordon Setter ancestry?"
        ents2 = extract_question_entities(q2)
        self.assertIn("Scotch Collie", ents2)
        self.assertIn("Manchester Terrier", ents2)

        q3 = "Which screenwriter of 'Evolution' also co-wrote 'The Family Man'?"
        ents3 = extract_question_entities(q3)
        self.assertIn("Evolution", ents3)
        self.assertIn("The Family Man", ents3)

    def test_v2_structured_aux_recovers_uncovered_comparison_entity_and_filters_noise(self):
        # Case 1: Henry Roth / Robert Erskine Childers
        q_roth = "Were Henry Roth and Robert Erskine Childers both from England?"
        gaps_roth = [
            {
                "category": "attribute",
                "target": "Henry Roth",
                "slot": "nationality",
                "description": "The nationality of Henry Roth is needed to determine if he was from England.",
            }
        ]
        aux_roth = build_structured_aux_queries_v2(q_roth, gaps_roth, max_aux=3)
        self.assertIn("Henry Roth nationality", aux_roth)
        self.assertIn("Robert Erskine Childers", aux_roth)

        # Case 2: Manchester Terrier / Scotch Collie -> NO Gordon-Irish Setter leak!
        q_dog = "Do the Scotch Collie and the Manchester Terrier share Gordon Setter ancestry?"
        gaps_dog = [
            {
                "category": "attribute",
                "target": "Manchester Terrier",
                "slot": "ancestry",
                "description": "Find the ancestry of the Manchester Terrier to test the Gordon-Irish Setter link.",
            }
        ]
        aux_dog = build_structured_aux_queries_v2(q_dog, gaps_dog, max_aux=3)
        self.assertIn("Manchester Terrier ancestry", aux_dog)
        self.assertIn("Scotch Collie", aux_dog)
        for q_item in aux_dog:
            self.assertNotIn("Irish", q_item)

        # Case 3: Generic slot 'name' -> skips 'target + name', uses cleaned description
        q_ku = "What is the fight song of the university in Lawrence, Kansas?"
        gaps_ku = [
            {
                "category": "bridge_entity",
                "target": "university in Lawrence, Kansas",
                "slot": "name",
                "description": "The name of the university in Lawrence, Kansas.",
            }
        ]
        aux_ku = build_structured_aux_queries_v2(q_ku, gaps_ku, max_aux=3)
        for q_item in aux_ku:
            self.assertFalse(q_item.lower().endswith(" name"))

        # Case 4: Single-token ambiguous target 'Evolution' -> skips bare 'Evolution screenwriter'
        q_ev = "Which screenwriter of 'Evolution' also co-wrote 'The Family Man'?"
        gaps_ev = [
            {
                "category": "bridge_entity",
                "target": "Evolution",
                "slot": "screenwriter",
                "description": "The specific screenwriter who co-wrote 'Evolution'.",
            }
        ]
        aux_ev = build_structured_aux_queries_v2(q_ev, gaps_ev, max_aux=3)
        self.assertNotIn("Evolution screenwriter", aux_ev)
        self.assertIn("The Family Man", aux_ev)

    def test_build_queries_batch_v2_anchor_weights_and_llm_drift_filter(self):
        questions = ["Were Henry Roth and Robert Erskine Childers from England?"]
        gaps = [[{"target": "Henry Roth", "slot": "nationality", "description": "Nationality of Henry Roth"}]]

        def fake_reasoner(**kwargs):
            # First query is grounded, second query is completely ungrounded drift
            return ['{"queries": ["Robert Erskine Childers nationality", "completely unrelated quantum physics"]}']

        q_lists, w_lists = build_queries_batch_v2(
            questions,
            gaps,
            mode="hybrid",
            max_queries=4,
            call_reasoner_fn=fake_reasoner,
            anchor_weight=2.5,
        )
        expected_anchor = build_anchor_query(questions[0], gaps[0])
        self.assertEqual(q_lists[0][0], expected_anchor)
        self.assertEqual(w_lists[0][0], 2.5)
        self.assertTrue(all(w == 1.0 for w in w_lists[0][1:]))
        self.assertEqual(len(q_lists[0]), len(w_lists[0]))
        self.assertIn("Robert Erskine Childers nationality", q_lists[0])
        for q_item in q_lists[0]:
            self.assertNotIn("quantum", q_item)

    def test_v2_weighted_selective_rrf_protects_anchor_top_hit_against_low_rank_distractors(self):
        # Anchor puts gold_1 at rank #1; two aux queries both put distractor_low at rank #15
        anchor_hits = ["gold_1", "d2", "d3", "d4", "d5", "d6"]
        aux1_hits = [f"x{i}" for i in range(1, 15)] + ["distractor_low", "gold_2"]
        aux2_hits = [f"y{i}" for i in range(1, 15)] + ["distractor_low"]

        corpus = {doc_id: {"title": doc_id, "text": doc_id} for doc_id in set(anchor_hits + aux1_hits + aux2_hits)}
        searcher = _FakeSearcher({"anchor": anchor_hits, "aux1": aux1_hits, "aux2": aux2_hits})

        _, _, doc_ids = bm25_multiquery_rrf_search_batch(
            searcher=searcher,
            corpus=corpus,
            query_lists_batch=[["anchor", "aux1", "aux2"]],
            all_past_doc_ids=[[]],
            k=2,
            remove_repeat_docs=True,
            rrf_k=10,
            rrf_candidate_k=20,
            query_weights_batch=[[2.0, 1.0, 1.0]],
            anchor_protect=1,
            filter_aware_depth=True,
        )
        # gold_1 (2.0/11 = 0.1818) easily beats distractor_low (1/25 + 1/25 = 0.08)
        self.assertEqual(doc_ids[0][0], "gold_1")
        self.assertNotIn("distractor_low", doc_ids[0])

    def test_mq_gap_only_cli_flag_and_turn_gating(self):
        import ast

        src = (REPO_ROOT / "inference" / "inference_bm25_multiquery_rrf.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        ns = {
            "__builtins__": __builtins__,
            "argparse": __import__("argparse"),
            "DEFAULT_SBERT_MODEL": DEFAULT_SBERT_MODEL,
        }
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") in ("MQ_VERSION_DEFAULTS", "MQ_VERSION_ALIASES") for t in node.targets
            ):
                exec(compile(ast.Module([node], []), "<ast>", "exec"), ns)
            elif isinstance(node, ast.FunctionDef) and node.name == "parse_args":
                exec(compile(ast.Module([node], []), "<ast>", "exec"), ns)

        old_argv = sys.argv
        try:
            sys.argv = ["inference_bm25_multiquery_rrf.py", "--experiment_name", "t", "--dataset_name", "hotpotqa"]
            a_default = ns["parse_args"]()
            self.assertFalse(a_default.mq_gap_only)
            self.assertFalse(a_default.rrf_title_rescore)
            self.assertFalse(a_default.mq_abbrev_expand)
            self.assertFalse(a_default.use_sbert_sent_filter)
            self.assertEqual(a_default.sbert_top_sentences, 36)
            self.assertEqual(a_default.sbert_order, "doc_max")

            sys.argv = [
                "inference_bm25_multiquery_rrf.py",
                "--experiment_name", "t",
                "--dataset_name", "hotpotqa",
                "--use_multiquery_rrf",
                "--mq_version", "v2",
                "--mq_gap_only",
                "--rrf_title_rescore",
                "--mq_abbrev_expand",
                "--use_sbert_sent_filter",
                "--sbert_top_sentences", "30",
                "--sbert_order", "sentence",
            ]
            a_go = ns["parse_args"]()
            self.assertTrue(a_go.mq_gap_only)
            self.assertTrue(a_go.rrf_title_rescore)
            self.assertTrue(a_go.mq_abbrev_expand)
            self.assertTrue(a_go.use_sbert_sent_filter)
            self.assertEqual(a_go.sbert_top_sentences, 30)
            self.assertEqual(a_go.sbert_order, "sentence")
            self.assertEqual(a_go.mq_version, "anchor_weighted")

            sys.argv = [
                "inference_bm25_multiquery_rrf.py",
                "--experiment_name", "t",
                "--dataset_name", "hotpotqa",
                "--use_multiquery_rrf",
                "--mq_version", "consensus_gated",
                "--multiquery_mode", "hybrid",
            ]
            a_v3 = ns["parse_args"]()
            self.assertEqual(a_v3.mq_version, "consensus_gated")
            self.assertTrue(a_v3.mq_gap_only)
            self.assertEqual(a_v3.rrf_anchor_protect, 5)
            self.assertEqual(a_v3.rrf_k, 10)
            self.assertEqual(a_v3.rrf_candidate_k, 20)
            self.assertEqual(a_v3.rrf_anchor_weight, 2.0)
        finally:
            sys.argv = old_argv

    def test_v3_rejects_uncorroborated_llm_noise_and_falls_back_to_exact_anchor(self):
        anchor_hits = ["a1", "a2", "a3", "a4", "a5", "a6", "a7"]
        # Uncorroborated LLM sibling query hits 'alltel_stadium' only in that single untrusted query
        llm_noise_hits = ["alltel_stadium", "wolves_movie"]
        all_docs = set(anchor_hits + llm_noise_hits)
        corpus = {d: {"title": d, "text": d} for d in all_docs}
        searcher = _FakeSearcher({"anchor": anchor_hits, "llm_q": llm_noise_hits})

        _, _, doc_ids = bm25_multiquery_rrf_search_batch(
            searcher=searcher,
            corpus=corpus,
            query_lists_batch=[["anchor", "llm_q"]],
            all_past_doc_ids=[[]],
            k=6,
            remove_repeat_docs=True,
            rrf_k=10,
            rrf_candidate_k=20,
            query_weights_batch=[[2.0, 1.0]],
            anchor_protect=5,
            filter_aware_depth=True,
            require_consensus_or_trusted_rank1=True,
            trusted_rank1_mask_batch=[[False, False]],
            rescued_insert_pos=1,
        )
        # Falls back cleanly to exact Baseline top-6!
        self.assertEqual(doc_ids[0], ["a1", "a2", "a3", "a4", "a5", "a6"])

    def test_v3_places_consensus_or_trusted_rank1_rescue_at_doc_slot_2(self):
        anchor_hits = ["a1", "a2", "a3", "a4", "a5", "a6", "a7", "gold_consensus"]
        struct_hits = ["gold_trusted_rank1", "s2"]
        llm_hits = ["gold_consensus", "noise_only_once"]
        all_docs = set(anchor_hits + struct_hits + llm_hits)
        corpus = {d: {"title": d, "text": d} for d in all_docs}
        searcher = _FakeSearcher({"anchor": anchor_hits, "struct_q": struct_hits, "llm_q": llm_hits})

        # Case A: consensus between anchor (rank 8) and untrusted LLM query (rank 1) -> placed at index 1 (Doc #2)!
        _, _, doc_ids_consensus = bm25_multiquery_rrf_search_batch(
            searcher=searcher,
            corpus=corpus,
            query_lists_batch=[["anchor", "llm_q"]],
            all_past_doc_ids=[[]],
            k=6,
            remove_repeat_docs=True,
            rrf_k=10,
            rrf_candidate_k=20,
            query_weights_batch=[[2.0, 1.0]],
            anchor_protect=5,
            filter_aware_depth=True,
            require_consensus_or_trusted_rank1=True,
            trusted_rank1_mask_batch=[[False, False]],
            rescued_insert_pos=1,
        )
        self.assertEqual(doc_ids_consensus[0], ["a1", "gold_consensus", "a2", "a3", "a4", "a5"])

        # Case B: rank #1 of deterministic structured query (trusted_mask=True) -> placed at index 1 (Doc #2)!
        _, _, doc_ids_trusted = bm25_multiquery_rrf_search_batch(
            searcher=searcher,
            corpus=corpus,
            query_lists_batch=[["anchor", "struct_q"]],
            all_past_doc_ids=[[]],
            k=6,
            remove_repeat_docs=True,
            rrf_k=10,
            rrf_candidate_k=20,
            query_weights_batch=[[2.0, 1.0]],
            anchor_protect=5,
            filter_aware_depth=True,
            require_consensus_or_trusted_rank1=True,
            trusted_rank1_mask_batch=[[False, True]],
            rescued_insert_pos=1,
        )
        self.assertEqual(doc_ids_trusted[0], ["a1", "gold_trusted_rank1", "a2", "a3", "a4", "a5"])

    def test_abbreviation_expansion_and_pronoun_safety(self):
        self.assertEqual(expand_abbreviations_in_query("U.S. Senator from Ohio"), "United States Senator from Ohio")
        self.assertEqual(expand_abbreviations_in_query("WWII battle in France"), "World War II battle in France")
        self.assertEqual(expand_abbreviations_in_query("United States Senator"), "US Senator")
        # Lowercase pronoun 'us' must NOT be expanded to United States
        self.assertIsNone(expand_abbreviations_in_query("Tell us about the movie"))

        aux = build_structured_aux_queries_v2(
            question="Which U.S. Senator served as Chief of Protocol?",
            missing_facts=[{"target": "Shirley Temple", "slot": "U.S. government position"}],
            max_aux=3,
            abbrev_expand=True,
        )
        self.assertTrue(any("United States" in q for q in aux))

    def test_title_rescoring_demotes_disambig_list_and_boosts_entity_title(self):
        corpus = {
            "d_disambig": {"title": "Henry Roth (disambiguation)", "text": "..."},
            "d_list": {"title": "List of University of Kansas people", "text": "..."},
            "d_cousin": {"title": "Henry Ling Roth", "text": "..."},
            "d_gold": {"title": "Henry Roth", "text": "..."},
            "d_gold2": {"title": "Robert Erskine Childers", "text": "..."},
        }
        fused = [
            ("d_disambig", 0.20),
            ("d_list", 0.19),
            ("d_cousin", 0.18),
            ("d_gold", 0.16),
            ("d_gold2", 0.15),
        ]
        rescored = rescore_rrf_by_title(
            fused,
            corpus=corpus,
            question="Were Henry Roth and Robert Erskine Childers both from England?",
            missing_facts=[{"target": "Henry Roth", "slot": "nationality"}],
        )
        ordered_ids = [d for d, _ in rescored]
        # Exact entity title matches leap above cousin, list, and disambiguation noise!
        self.assertEqual(ordered_ids[0], "d_gold")
        self.assertEqual(ordered_ids[1], "d_gold2")
        self.assertEqual(ordered_ids[-1], "d_disambig")

        # Also verify demotion of disambiguation out of protected anchor slots in search_batch
        searcher = _FakeSearcher({"anchor": ["d_disambig", "d_gold", "d_cousin", "d_list", "d_gold2"]})
        titles, _, doc_ids = bm25_multiquery_rrf_search_batch(
            searcher=searcher,
            corpus=corpus,
            query_lists_batch=[["anchor"]],
            all_past_doc_ids=[[]],
            k=3,
            remove_repeat_docs=True,
            rrf_k=10,
            rrf_candidate_k=20,
            anchor_protect=2,
            filter_aware_depth=True,
            title_rescore=True,
            questions_batch=["Were Henry Roth and Robert Erskine Childers both from England?"],
            missing_facts_batch=[[{"target": "Henry Roth", "slot": "nationality"}]],
        )
        self.assertNotEqual(doc_ids[0][0], "d_disambig")
        self.assertIn("Henry Roth", titles[0])

    def test_sbert_sentence_filter_promotes_doc6_and_preserves_intra_doc_order(self):
        # Simulate Retrieval-Reader Gap: Doc #0..#4 are cousin distractors; Doc #5 (slot #6) holds the gold answer!
        sentences = [
            (0, 1, "Alltel Stadium", "Alltel Stadium is a football stadium in Jacksonville."),
            (0, 2, "Alltel Stadium", "It opened in 1995."),
            (1, 1, "Wolves (film)", "Wolves is a 2014 action horror film."),
            (1, 2, "Wolves (film)", "It was directed by David Hayter."),
            (5, 1, "Shirley Temple", "Shirley Temple was an American actress and diplomat."),
            (5, 2, "Shirley Temple", "She served as Chief of Protocol of the United States in 1976."),
            (5, 3, "Shirley Temple", "She also served as ambassador to Ghana."),
        ]

        # Deterministic mock embedding function aligned with topic dimensions:
        # dim 0 = Chief of Protocol (exact answer), dim 1 = general diplomat/bio, dim 2 = stadium, dim 3 = film
        def fake_embed(texts):
            vecs = []
            for t in texts:
                low = t.lower()
                if "chief of protocol" in low:
                    vecs.append([1.0, 0.0, 0.0, 0.0])
                elif "government position" in low:
                    vecs.append([0.95, 0.31, 0.0, 0.0])
                elif "diplomat" in low or "shirley temple" in low:
                    vecs.append([0.60, 0.80, 0.0, 0.0])
                elif "stadium" in low or "1995" in low:
                    vecs.append([0.0, 0.0, 1.0, 0.0])
                else:
                    vecs.append([0.0, 0.0, 0.0, 1.0])
            return vecs

        views = build_sbert_query_views(
            question="What government position was held by the woman who portrayed Corliss Archer?",
            missing_facts=[{"target": "Shirley Temple", "slot": "Chief of Protocol"}],
        )
        self.assertGreaterEqual(len(views), 2)

        # doc_max mode: Doc #5 (slot #6!) MUST jump to the very front, AND keep s#1 -> s#2 -> s#3 order!
        filtered_doc_max = filter_and_order_sentences_sbert(
            question="What government position did Shirley Temple hold?",
            missing_facts=[{"target": "Shirley Temple", "slot": "Chief of Protocol"}],
            sentences=sentences,
            top_k=5,
            min_per_doc=1,
            order="doc_max",
            embed_fn=fake_embed,
        )
        self.assertEqual(len(filtered_doc_max), 5)
        # First 3 entries belong to Doc #5 in natural ascending sentence order 1, 2, 3
        self.assertEqual([(d, sid) for d, sid, _, _ in filtered_doc_max[:3]], [(5, 1), (5, 2), (5, 3)])
        # min_per_doc=1 guarantees Docs #0 and #1 still retain 1 sentence each
        kept_docs = {d for d, _, _, _ in filtered_doc_max}
        self.assertEqual(kept_docs, {0, 1, 5})

        # sentence mode: the single highest-scoring sentence (Doc #5, s#2) MUST be at index 0 ([1])!
        filtered_sent = filter_and_order_sentences_sbert(
            question="What government position did Shirley Temple hold?",
            missing_facts=[{"target": "Shirley Temple", "slot": "Chief of Protocol"}],
            sentences=sentences,
            top_k=4,
            min_per_doc=1,
            order="sentence",
            embed_fn=fake_embed,
        )
        self.assertEqual(len(filtered_sent), 4)
        self.assertEqual((filtered_sent[0][0], filtered_sent[0][1]), (5, 2))

    def test_triviaqa_streaming_low_ram_dedup_and_sqlite_roundtrip(self):
        import os
        import tempfile
        from unittest import mock

        bm25_dir = str(REPO_ROOT / "bm25_search")
        if bm25_dir not in sys.path:
            sys.path.insert(0, bm25_dir)
        import bm25_init_triviaqa as tqa
        from utils.corpus_store import SQLiteCorpus, build_sqlite_and_pyserini_from_iter

        fake_examples = [
            {
                "entity_pages": {
                    "title": ["Paris", "Paris"],
                    "wiki_context": ["Paris is the capital of France.", "Paris is the capital of France."],
                },
                "search_results": {"title": [], "search_context": []},
            },
            {
                "entity_pages": {
                    "title": ["Paris", "Lyon"],
                    "wiki_context": ["Paris is the capital of France.", "Lyon is a city in France."],
                },
                "search_results": {"title": [], "search_context": []},
            },
        ]

        def fake_load_dataset(*args, **kwargs):
            return iter(fake_examples)

        with mock.patch.object(tqa, "load_dataset_modules", return_value=(fake_load_dataset, None)):
            rows = list(
                tqa.iter_triviaqa_union_chunks(
                    config_name="rc.wikipedia",
                    splits=["validation"],
                    chunk_max_chars=800,
                    chunk_overlap_sentences=0,
                    streaming=True,
                    log_every=0,
                )
            )

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0][0], tqa.make_doc_id("Paris", "Paris is the capital of France."))
        self.assertEqual(rows[1][0], tqa.make_doc_id("Lyon", "Lyon is a city in France."))

        with tempfile.TemporaryDirectory() as tmpdir:
            sqlite_path = os.path.join(tmpdir, "triviaqa_corpus.sqlite")
            jsonl_path = os.path.join(tmpdir, "corpus.jsonl")
            count = build_sqlite_and_pyserini_from_iter(rows, sqlite_path, jsonl_path)
            self.assertEqual(count, 2)
            store = SQLiteCorpus(sqlite_path)
            try:
                self.assertEqual(len(store), 2)
                self.assertEqual(store[rows[0][0]]["title"], "Paris")
                self.assertEqual(store[rows[1][0]]["text"], "Lyon is a city in France.")
            finally:
                store.close()

    def test_dmqr_evidence_aware_par_expansion_diversity_and_fallback(self):
        from utils.multiquery_rrf import parse_dmqr_output

        # 1. Verify parser handles JSON strategy keys and fenced output
        parsed = parse_dmqr_output(
            '```json\n{"kwr": "University of Kansas fight song", '
            '"par": "Kansas Song Jayhawk fight song", "cce": "University of Kansas fight song"}\n```'
        )
        self.assertEqual(parsed["kwr"], "University of Kansas fight song")
        self.assertEqual(parsed["par"], "Kansas Song Jayhawk fight song")

        # 2. Verify build_queries_batch_v2(mode="dmqr"):
        #    - receives accumulated evidence in the prompt
        #    - accepts KWR grounded in evidence ("University of Kansas") even when not in question
        #    - accepts PAR introducing new parametric terms ("Kansas Song Jayhawk")
        #    - drops near-duplicate CCE ("University of Kansas fight song") via Jaccard diversity check
        #    - respects adaptive count (1 anchor + 2 diverse DMQR queries, NOT padded back to 4!)
        captured_prompts = []

        def fake_reasoner(system_prefixes, task_contents, **kwargs):
            captured_prompts.extend(task_contents)
            return [
                '{"kwr": "University of Kansas fight song", '
                '"par": "Kansas Song Jayhawk marching band", '
                '"cce": "University of Kansas fight song"}',
                '{"kwr": "Not enough information", "par": "Cannot determine"}',
            ]

        q_lists, w_lists, trusted_masks = build_queries_batch_v2(
            questions=[
                "What is the fight song of the university in Lawrence, Kansas?",
                "Who co-wrote The Family Man with David Diamond?",
            ],
            missing_facts_batch=[
                [{"category": "bridge_entity", "target": "university in Lawrence, Kansas", "slot": "fight song"}],
                [{"category": "attribute", "target": "The Family Man", "slot": "screenwriter"}],
            ],
            mode="dmqr",
            max_queries=4,
            dataset_name="hotpotqa",
            call_reasoner_fn=fake_reasoner,
            anchor_weight=2.0,
            return_trusted_mask=True,
            evidence_contexts_batch=[
                "[Title: University of Kansas] The University of Kansas is in Lawrence, Kansas.",
                "",
            ],
        )

        # Prompt #0 must contain accumulated evidence
        self.assertIn("University of Kansas is in Lawrence, Kansas", captured_prompts[0])
        # Item 0: anchor + KWR (evidence-grounded) + PAR (parametric expansion), duplicate CCE dropped -> len 3
        self.assertEqual(len(q_lists[0]), 3)
        self.assertEqual(w_lists[0], [2.0, 1.0, 1.0])
        self.assertIn("University of Kansas fight song", q_lists[0])
        self.assertIn("Kansas Song Jayhawk marching band", q_lists[0])
        # PAR and LLM KWR are untrusted for single-query bypass in consensus_gated (require consensus >= 2)
        self.assertEqual(trusted_masks[0], [False, False, False])

        # Item 1: refusal phrases filtered out -> clean fallback to structured_aux
        self.assertGreaterEqual(len(q_lists[1]), 2)
        self.assertTrue(any("The Family Man screenwriter" in q for q in q_lists[1][1:]))


if __name__ == "__main__":
    unittest.main()
