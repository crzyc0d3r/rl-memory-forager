"""Unit, validation, determinism, and benchmark verification tests for use_cases & benchmarks."""

from __future__ import annotations

import io
import json
import math
import os
import subprocess
import sys
import tracemalloc
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from benchmarks import (
    benchmark_adaptive_support_grpo_calibration,
    benchmark_compliance_audit_reward_shaping,
    benchmark_incident_postmortem_foraging,
    evaluate_compliance_rubric_oracle,
    evaluate_postmortem_oracle,
    evaluate_support_routing_oracle,
    main as bench_cli_main,
    run_all_benchmarks,
)
from benchmarks.bench_use_cases import _clear_store_query_caches, _measure_peak_memory_kb
from rl_memory_forager import (
    ACTION_SEARCH,
    ActionPolicy,
    BenchmarkQuery,
    ForagingAction,
    GRPOConfig,
    GRPOTrainer,
    HierarchicalMemoryStore,
    HybridVectorizer,
    RewardConfig,
    TrainingIterationStats,
    consolidation_indicator,
)
from rl_memory_forager.trainer import _AdamMatrixState
from use_cases import (
    ADAPTIVE_SUPPORT_SLUG,
    COMPLIANCE_AUDIT_SLUG,
    DEFAULT_SUPPORT_SPECS,
    INCIDENT_POSTMORTEM_SLUG,
    RUBRIC_ORDER,
    RUNNERS,
    USE_CASE_REGISTRY,
    ComplianceAuditCase,
    IncidentPostmortemQuery,
    SupportDeskDataset,
    SupportRoutingSpec,
    build_compliance_audit_transcript,
    build_incident_postmortem_log,
    build_postmortem_foraging_policy,
    build_support_desk_dataset,
    evaluate_support_desk_routing,
    run_adaptive_support_grpo_calibration,
    run_all_use_cases,
    run_compliance_audit_reward_shaping,
    run_incident_postmortem_foraging,
    train_adaptive_support_policy,
)
from use_cases.__main__ import main as use_cases_cli_main

REPO_ROOT = Path(__file__).resolve().parent.parent


def _offline_env(hash_seed: str = "42") -> dict[str, str]:
    """Return a clean offline subprocess environment with warnings and API keys stripped."""
    env = dict(os.environ)
    env.pop("PYTHONWARNINGS", None)
    env.pop("PYTHONPATH", None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = hash_seed
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        env[key] = ""
    return env


class TestIncidentPostmortemForaging(unittest.TestCase):
    """End-to-end and behavioral invariant tests for Use Case 1."""

    def test_end_to_end_exact_domain_outcomes_and_provenance(self) -> None:
        out = run_incident_postmortem_foraging()
        self.assertEqual(out["slug"], INCIDENT_POSTMORTEM_SLUG)
        m = out["metrics"]

        self.assertEqual(m["multiturn_overall_f1"], 1.0)
        self.assertEqual(m["multiturn_overall_reward"], 1.0)
        self.assertEqual(m["single_turn_boundary_f1"], 0.3333)
        self.assertEqual(m["single_turn_flat_f1"], 0.0)
        self.assertEqual(m["f1_gain_over_single_turn_boundary"], 0.6667)
        self.assertEqual(m["f1_gain_over_single_turn_flat"], 1.0)
        self.assertEqual(m["multiturn_vs_single_turn_gain"], 0.6667)
        self.assertEqual(m["single_turn_boundary_1hop_f1"], 1.0)
        self.assertEqual(m["single_turn_flat_1hop_f1"], 0.0)
        self.assertEqual(m["boundary_coref_recovery_rate"], 1.0)
        self.assertEqual(m["flat_boundary_recovery_rate"], 0.0)
        self.assertEqual(m["boundary_duplication_gain"], 1.0)
        self.assertEqual(m["multiturn_boundary_1hop_f1"], 1.0)
        self.assertEqual(m["multiturn_flat_1hop_f1"], 0.0)
        self.assertEqual(m["multiturn_boundary_duplication_gain"], 1.0)
        self.assertEqual(m["multihop_f1"], 1.0)
        self.assertEqual(m["single_turn_multihop_f1"], 0.0)
        self.assertEqual(m["mean_searches"], 2.0)
        self.assertEqual(m["mean_redundant_searches"], 0.0)
        self.assertEqual(m["multiturn_chain_entity_recall"], 1.0)
        self.assertEqual(m["provenance_integrity_rate"], 1.0)
        self.assertEqual(m["num_episodes"], 4)
        self.assertEqual(m["num_cross_chunk_episodes"], 4)

        # Every episode must be a real entity-grounded cross-chunk cluster above rho=0.35
        valid_chunk_ids = {f"chunk_{i}" for i in range(m["num_chunks"])}
        episode_prov = out["result"]["episode_provenance"]
        self.assertEqual(len(episode_prov), 4)
        for ep in episode_prov:
            self.assertGreaterEqual(len(ep["entities"]), 1)
            self.assertGreaterEqual(len(ep["chunk_ids"]), 2)
            self.assertGreaterEqual(ep["mean_similarity"], 0.35)
            self.assertTrue(set(ep["chunk_ids"]).issubset(valid_chunk_ids))

        by_hop = out["result"]["by_hop"]
        self.assertEqual(by_hop["1"]["mean_searches"], 1.0)
        self.assertEqual(by_hop["2"]["mean_searches"], 2.0)
        self.assertEqual(by_hop["3"]["mean_searches"], 3.0)

        expected_answers = {
            "postmortem_402_1hop": "Checkout-API",
            "postmortem_518_1hop": "Billing-Worker",
            "postmortem_634_1hop": "Auth-Gateway",
            "postmortem_749_1hop": "Search-Indexer",
            "postmortem_402_2hop": "Runbook-Ledger",
            "postmortem_518_2hop": "Runbook-Invoice",
            "postmortem_634_2hop": "Runbook-Token",
            "postmortem_749_2hop": "Runbook-Shard",
            "postmortem_402_3hop": "c9a4f2c",
            "postmortem_518_3hop": "c3d7e1b",
            "postmortem_634_3hop": "c6c2b8f",
            "postmortem_749_3hop": "c1f8a5d",
        }
        got_answers: dict[str, str] = {}
        for row in out["result"]["investigations"]:
            got_answers[row["query_id"]] = row["multiturn_answer"]
            self.assertEqual(row["chain_entity_recall"], 1.0)
            self.assertGreaterEqual(len(row["expected_chain"]), row["hops"] + 1)
            # Verify every search trajectory links back to real source chunks in M_chunk
            gchunks = row["grounded_chunk_ids"]
            self.assertGreaterEqual(len(gchunks), 1)
            self.assertTrue(set(gchunks).issubset(valid_chunk_ids))
            if row["hops"] >= 2:
                self.assertGreaterEqual(len(set(gchunks)), 2)
        self.assertEqual(got_answers, expected_answers)

    def test_expected_chain_is_actively_scored_in_chain_entity_recall(self) -> None:
        turns, queries = build_incident_postmortem_log()
        altered = [
            IncidentPostmortemQuery(
                query_id=q.query_id,
                incident_id=q.incident_id,
                hops=q.hops,
                question=q.question,
                expected_answer=q.expected_answer,
                expected_chain=("UNSEEN-PHANTOM-ENTITY",),
                crosses_boundary=q.crosses_boundary,
            )
            for q in queries
        ]
        out = run_incident_postmortem_foraging(turns=turns, queries=altered)
        self.assertEqual(out["metrics"]["multiturn_chain_entity_recall"], 0.0)
        for row in out["result"]["investigations"]:
            self.assertEqual(row["expected_chain"], ["UNSEEN-PHANTOM-ENTITY"])
            self.assertEqual(row["chain_entity_recall"], 0.0)

    def test_apples_to_apples_boundary_duplication_invariant_under_zero_policy(self) -> None:
        # Holding single-turn retrieval fixed, boundary_duplication_gain stays 1.0 even with zero policy
        degraded = run_incident_postmortem_foraging(policy=ActionPolicy())
        self.assertEqual(degraded["metrics"]["multiturn_overall_f1"], 0.0)
        self.assertLess(degraded["metrics"]["multiturn_overall_reward"], 0.0)
        self.assertEqual(degraded["metrics"]["single_turn_boundary_1hop_f1"], 1.0)
        self.assertEqual(degraded["metrics"]["single_turn_flat_1hop_f1"], 0.0)
        self.assertEqual(degraded["metrics"]["boundary_duplication_gain"], 1.0)

    def test_truncating_max_turns_degrades_multihop(self) -> None:
        truncated = run_incident_postmortem_foraging(max_turns=2)
        self.assertLess(truncated["metrics"]["multihop_f1"], 0.05)
        self.assertLess(truncated["metrics"]["multiturn_overall_f1"], 0.15)

    def test_disabling_boundary_duplication_destroys_coref_recovery(self) -> None:
        orig_from_dialogue = HierarchicalMemoryStore.from_dialogue

        def _force_no_dup(cls, *args, **kwargs):
            kwargs["duplicate_boundary"] = False
            return orig_from_dialogue(*args, **kwargs)

        with mock.patch.object(
            HierarchicalMemoryStore, "from_dialogue", classmethod(_force_no_dup)
        ):
            mutated = run_incident_postmortem_foraging()
        self.assertEqual(mutated["metrics"]["boundary_coref_recovery_rate"], 0.0)
        self.assertEqual(mutated["metrics"]["boundary_duplication_gain"], 0.0)
        self.assertEqual(mutated["metrics"]["single_turn_boundary_f1"], 0.0)

    def test_token_budget_mode_and_baseline_top_k_wired(self) -> None:
        token_out = run_incident_postmortem_foraging(
            chunk_budget=34, budget_mode="tokens", baseline_top_k=3
        )
        self.assertEqual(token_out["result"]["config"]["budget_mode"], "tokens")
        self.assertEqual(token_out["result"]["config"]["baseline_top_k"], 3)
        self.assertGreaterEqual(token_out["metrics"]["num_chunks"], 6)
        self.assertEqual(token_out["metrics"]["provenance_integrity_rate"], 1.0)

        with mock.patch(
            "use_cases.incident_postmortem_foraging.run_single_turn_baseline",
            wraps=__import__("rl_memory_forager").run_single_turn_baseline,
        ) as spy_rag:
            run_incident_postmortem_foraging(baseline_top_k=4)
            self.assertGreater(spy_rag.call_count, 0)
            for call in spy_rag.call_args_list:
                self.assertEqual(call.kwargs["top_k"], 4)

    def test_single_hop_and_three_hop_only_subsets_report_zero_for_absent_tiers(self) -> None:
        turns, queries = build_incident_postmortem_log()
        one_hop_only = [q for q in queries if q.hops == 1]
        out1 = run_incident_postmortem_foraging(turns=turns, queries=one_hop_only)
        self.assertEqual(out1["metrics"]["multihop_f1"], 0.0)
        self.assertEqual(out1["metrics"]["single_turn_multihop_f1"], 0.0)

        preds1 = {
            row["query_id"]: row["multiturn_answer"]
            for row in out1["result"]["investigations"]
        }
        oracle1 = evaluate_postmortem_oracle(preds1, one_hop_only)
        self.assertEqual(oracle1["overall_f1"], 1.0)
        self.assertEqual(oracle1["multihop_f1"], 0.0)

        # 3-hop-only queries have zero 1-hop boundary items -> boundary_1hop metrics must return 0.0
        three_hop_only = [q for q in queries if q.hops == 3]
        out3 = run_incident_postmortem_foraging(turns=turns, queries=three_hop_only)
        self.assertEqual(out3["metrics"]["multiturn_overall_f1"], 1.0)
        self.assertEqual(out3["metrics"]["multiturn_boundary_1hop_f1"], 0.0)
        self.assertEqual(out3["metrics"]["multiturn_flat_1hop_f1"], 0.0)
        self.assertEqual(out3["metrics"]["single_turn_boundary_1hop_f1"], 0.0)
        self.assertEqual(out3["metrics"]["single_turn_flat_1hop_f1"], 0.0)
        self.assertEqual(out3["metrics"]["boundary_duplication_gain"], 0.0)
        self.assertEqual(out3["metrics"]["multiturn_boundary_duplication_gain"], 0.0)

        preds3 = {
            row["query_id"]: row["multiturn_answer"]
            for row in out3["result"]["investigations"]
        }
        oracle3 = evaluate_postmortem_oracle(preds3, three_hop_only)
        self.assertEqual(oracle3["overall_f1"], 1.0)
        self.assertEqual(oracle3["boundary_1hop_f1"], 0.0)
        self.assertEqual(oracle3["multihop_f1"], 1.0)


class TestComplianceAuditRewardShaping(unittest.TestCase):
    """End-to-end and reward-shaping behavioral tests for Use Case 2."""

    def test_end_to_end_exact_shaped_vs_unshaped_scoring_and_negative_control(self) -> None:
        out = run_compliance_audit_reward_shaping()
        self.assertEqual(out["slug"], COMPLIANCE_AUDIT_SLUG)
        m = out["metrics"]

        self.assertEqual(m["shaped_rubric_concordance"], 1.0)
        self.assertEqual(m["terminal_f1_rubric_concordance"], 0.6)
        self.assertEqual(m["concordance_gain_over_terminal_f1"], 0.4)
        self.assertEqual(m["shaped_ties"], 0)
        self.assertEqual(m["terminal_f1_ties"], 12)
        self.assertEqual(m["shaped_inversions"], 0)

        self.assertAlmostEqual(m["efficient_mean_reward"], 1.0, places=4)
        self.assertAlmostEqual(m["redundant_mean_reward"], 0.6, places=4)
        self.assertAlmostEqual(m["consolidated_draft_mean_reward"], 0.3, places=4)
        self.assertAlmostEqual(m["unverified_memory_mean_reward"], 0.0, places=4)
        self.assertAlmostEqual(m["abstaining_mean_reward"], -0.4, places=4)

        self.assertAlmostEqual(m["mean_redundancy_separation"], 0.4, places=4)
        self.assertAlmostEqual(m["mean_consolidation_separation"], 0.3, places=4)
        self.assertAlmostEqual(m["mean_abstention_separation"], 0.4, places=4)

        valid_chunk_ids = {f"chunk_{i}" for i in range(m["num_chunks"])}
        expected = {"Case-301": "reg8810", "Case-402": "psd7725", "Case-503": "aml6640"}
        for row in out["result"]["cases"]:
            cid = row["case_id"]
            profs = row["profiles"]
            self.assertEqual(profs["efficient_forager"]["predicted_answer"], expected[cid])
            self.assertEqual(profs["redundant_loop_forager"]["num_redundant_searches"], 2)
            self.assertEqual(profs["consolidated_draft_forager"]["r_mem"], 1)
            self.assertEqual(profs["consolidated_draft_forager"]["r_f1"], 0.0)

            # Negative control: non-empty <memory> lacking ground-truth filing tokens must score
            # r_mem=0 and consolidation_bonus=0.0
            unv = profs["unverified_memory_forager"]
            self.assertGreaterEqual(len(unv["consolidated_memories"]), 1)
            self.assertEqual(unv["r_f1"], 0.0)
            self.assertEqual(unv["r_mem"], 0)
            self.assertEqual(unv["consolidation_bonus"], 0.0)
            self.assertEqual(unv["shaped_reward"], 0.0)

            self.assertEqual(profs["abstaining_auditor"]["num_searches"], 0)

            # Grounded chunk provenance across all search-issuing profiles
            for pname in (
                "efficient_forager",
                "redundant_loop_forager",
                "consolidated_draft_forager",
                "unverified_memory_forager",
            ):
                gchunks = profs[pname]["grounded_chunk_ids"]
                self.assertGreaterEqual(len(gchunks), 1)
                self.assertTrue(set(gchunks).issubset(valid_chunk_ids))
            self.assertGreaterEqual(len(set(profs["efficient_forager"]["grounded_chunk_ids"])), 2)

    def test_consolidation_indicator_verifies_tokens_and_multiplicities(self) -> None:
        # Verify consolidation_indicator requires all ground-truth tokens with full multiplicity
        self.assertEqual(
            consolidation_indicator(["Compliance intake memorandum without code."], "reg8810"),
            0,
        )
        self.assertEqual(consolidation_indicator(["only reg present"], "reg 8810"), 0)
        self.assertEqual(consolidation_indicator(["reg 8810 once"], "reg 8810 8810"), 0)
        self.assertEqual(
            consolidation_indicator(["reg 8810", "confirmed 8810"], "reg 8810 8810"),
            1,
        )

    def test_custom_pending_review_filing_code_does_not_collide_with_draft_placeholder(self) -> None:
        turns = [
            ("A", "We logged Case-902 for account Acct-Beta."),
            ("B", "The account Acct-Beta is governed by policy Policy-Beta."),
            ("C", "The policy Policy-Beta requires filing code pending_review."),
        ]
        cases = [
            ComplianceAuditCase(
                "Case-902",
                "Acct-Beta",
                "Policy-Beta",
                "pending_review",
                "What filing code is required by the policy of the account in Case-902?",
            )
        ]
        out = run_compliance_audit_reward_shaping(turns=turns, cases=cases)
        draft = out["result"]["cases"][0]["profiles"]["consolidated_draft_forager"]
        unv = out["result"]["cases"][0]["profiles"]["unverified_memory_forager"]
        self.assertEqual(draft["r_f1"], 0.0)
        self.assertEqual(unv["r_f1"], 0.0)
        self.assertEqual(unv["r_mem"], 0)

    def test_placeholder_and_base_word_collision_filing_codes_terminate_fast(self) -> None:
        # Regression test: expected_filing_code overlapping all candidate placeholders and
        # all base_words must terminate immediately with r_f1=0 and r_mem=0 (zero hang).
        collision_codes = (
            "filing placeholder",
            "nonmatching draft audit stub",
            "compliance intake memorandum for Case-903 initial lookup incomplete awaiting escalation verification unverified",
        )
        for idx, code in enumerate(collision_codes):
            cid = f"Case-90{idx + 3}"
            turns = [
                ("A", f"We logged {cid} for account Acct-Col{idx}."),
                ("B", f"The account Acct-Col{idx} is governed by policy Policy-Col{idx}."),
                ("C", f"The policy Policy-Col{idx} requires filing code {code}."),
            ]
            cases = [
                ComplianceAuditCase(
                    cid,
                    f"Acct-Col{idx}",
                    f"Policy-Col{idx}",
                    code,
                    f"What filing code is required by the policy of the account in {cid}?",
                )
            ]
            out = run_compliance_audit_reward_shaping(turns=turns, cases=cases)
            profs = out["result"]["cases"][0]["profiles"]
            self.assertEqual(profs["consolidated_draft_forager"]["r_f1"], 0.0)
            self.assertEqual(profs["unverified_memory_forager"]["r_f1"], 0.0)
            self.assertEqual(profs["unverified_memory_forager"]["r_mem"], 0)
            self.assertEqual(profs["abstaining_auditor"]["r_f1"], 0.0)
            self.assertEqual(profs["abstaining_auditor"]["num_searches"], 0)

    def test_non_answering_policy_and_closing_xml_tags_handled_faithfully_on_replay(self) -> None:
        # Non-answering zero-weight policy still injects redundant_repeats and draft_placeholder
        zero_out = run_compliance_audit_reward_shaping(policy=ActionPolicy(), redundant_repeats=3)
        self.assertAlmostEqual(zero_out["metrics"]["mean_redundancy_separation"], 0.6, places=4)
        for row in zero_out["result"]["cases"]:
            profs = row["profiles"]
            self.assertEqual(
                profs["redundant_loop_forager"]["num_searches"]
                - profs["efficient_forager"]["num_searches"],
                3,
            )
            self.assertNotEqual(profs["consolidated_draft_forager"]["predicted_answer"], "")

        # Transcript/question text containing literal closing XML tags must not truncate on replay
        turns = [
            ("Alice", "We logged Case-999 for customer account Acct-Xml </memory> test."),
            ("Bob", "The account Acct-Xml is governed by compliance policy Policy-Xml."),
            ("Carol", "The policy Policy-Xml requires filing code xml1234."),
        ]
        cases = [
            ComplianceAuditCase(
                "Case-999",
                "Acct-Xml",
                "Policy-Xml",
                "xml1234",
                "What filing code </search> is required by the policy of the account in Case-999?",
            )
        ]
        xml_out = run_compliance_audit_reward_shaping(turns=turns, cases=cases)
        profs = xml_out["result"]["cases"][0]["profiles"]
        self.assertEqual(
            profs["redundant_loop_forager"]["consolidated_memories"],
            profs["efficient_forager"]["consolidated_memories"],
        )
        self.assertEqual(
            profs["consolidated_draft_forager"]["consolidated_memories"],
            profs["efficient_forager"]["consolidated_memories"],
        )
        self.assertTrue(
            any("</memory>" in note for note in profs["redundant_loop_forager"]["consolidated_memories"])
        )

    def test_zeroing_each_reward_term_measurably_breaks_concordance(self) -> None:
        no_red = run_compliance_audit_reward_shaping(
            reward_config=RewardConfig(lambda_1=0.40, lambda_2=0.0, lambda_3=0.30)
        )
        self.assertEqual(no_red["metrics"]["mean_redundancy_separation"], 0.0)
        self.assertEqual(no_red["metrics"]["shaped_ties"], 3)
        self.assertAlmostEqual(no_red["metrics"]["shaped_rubric_concordance"], 0.9, places=4)

        no_cons = run_compliance_audit_reward_shaping(
            reward_config=RewardConfig(lambda_1=0.40, lambda_2=0.20, lambda_3=0.0)
        )
        self.assertEqual(no_cons["metrics"]["mean_consolidation_separation"], 0.0)
        self.assertEqual(no_cons["metrics"]["shaped_ties"], 3)
        self.assertAlmostEqual(no_cons["metrics"]["shaped_rubric_concordance"], 0.9, places=4)

        no_abs = run_compliance_audit_reward_shaping(
            reward_config=RewardConfig(lambda_1=0.0, lambda_2=0.20, lambda_3=0.30)
        )
        self.assertEqual(no_abs["metrics"]["mean_abstention_separation"], 0.0)
        self.assertEqual(no_abs["metrics"]["shaped_ties"], 3)
        self.assertAlmostEqual(no_abs["metrics"]["shaped_rubric_concordance"], 0.9, places=4)

        unshaped = run_compliance_audit_reward_shaping(
            reward_config=RewardConfig(lambda_1=0.0, lambda_2=0.0, lambda_3=0.0)
        )
        self.assertEqual(unshaped["metrics"]["shaped_rubric_concordance"], 0.6)
        self.assertEqual(unshaped["metrics"]["shaped_ties"], 12)

    def test_redundant_repeats_parameter_scales_penalty_linearly(self) -> None:
        out3 = run_compliance_audit_reward_shaping(
            redundant_repeats=3,
            reward_config=RewardConfig(lambda_1=0.40, lambda_2=0.20, lambda_3=0.30),
        )
        self.assertAlmostEqual(out3["metrics"]["redundant_mean_reward"], 0.4, places=4)
        self.assertAlmostEqual(out3["metrics"]["mean_redundancy_separation"], 0.6, places=4)


class TestAdaptiveSupportGRPOCalibration(unittest.TestCase):
    """End-to-end, two-wave warm-start, regime-ablation, and cross-seed tests for UC3."""

    def test_end_to_end_two_wave_warm_start_sla_regimes_and_exact_123_depth(self) -> None:
        out = run_adaptive_support_grpo_calibration(seed=42)
        self.assertEqual(out["slug"], ADAPTIVE_SUPPORT_SLUG)
        m = out["metrics"]

        self.assertGreater(m["train_final_reward"], m["train_initial_reward"])
        self.assertEqual(m["grpo_overall_f1"], 1.0)
        self.assertEqual(m["grpo_multihop_f1"], 1.0)
        self.assertEqual(m["grpo_overall_reward"], 1.0)
        self.assertEqual(m["grpo_redundant_searches"], 0.0)
        self.assertEqual(m["grpo_abstention_rate"], 0.0)

        # Genuine Wave-1 -> Wave-2 distribution shift: pre-warm Wave-1 policy stops after 1 hop,
        # while Wave-2 warm-start adapts to 2/3-hop escalations with zero Wave-1 forgetting.
        self.assertEqual(m["pre_warm_eval_f1"], 0.3333)
        self.assertEqual(m["pre_warm_eval_3hop_f1"], 0.0)
        self.assertEqual(m["pre_warm_wave2_f1"], 0.0)
        self.assertEqual(m["warm_start_eval_f1"], 1.0)
        self.assertEqual(m["warm_start_overall_f1"], 1.0)
        self.assertEqual(m["warm_start_wave1_retention_f1"], 1.0)
        self.assertEqual(m["warm_start_wave2_f1"], 1.0)
        self.assertAlmostEqual(m["warm_start_eval_f1_gain"], 0.6667, places=4)
        self.assertAlmostEqual(m["warm_start_3hop_f1_gain"], 1.0, places=4)
        self.assertAlmostEqual(m["warm_start_wave2_f1_gain"], 1.0, places=4)
        self.assertGreater(len(out["result"]["warm_start_progression"]), 0)

        # Strict SLA shaping must reduce training redundancy vs unshaped terminal-F1 GRPO
        self.assertIn("unshaped_terminal_grpo", out["result"]["systems"])
        self.assertLess(
            m["strict_train_mean_redundancy_rate"],
            m["unshaped_train_mean_redundancy_rate"],
        )
        self.assertGreater(m["train_redundancy_reduction_vs_unshaped"], 0.0)

        # Baselines
        self.assertEqual(m["rag_overall_f1"], 0.3333)
        self.assertEqual(m["rag_multihop_f1"], 0.0)
        self.assertGreater(m["grpo_overall_f1"], m["rag_overall_f1"])
        self.assertGreater(m["grpo_overall_f1"], m["untrained_overall_f1"])
        self.assertGreater(m["reward_gain_over_untrained"], 0.8)

        # Exact hop-matched depth scaling: 1.0 / 2.0 / 3.0
        self.assertTrue(m["depth_monotonic"])
        self.assertEqual(m["searches_1hop"], 1.0)
        self.assertEqual(m["searches_2hop"], 2.0)
        self.assertEqual(m["searches_3hop"], 3.0)
        self.assertEqual(m["adaptive_depth_gap"], 2.0)

        # Verify exact unseen held-out predictions and grounded chunk provenance
        expected_heldout = {
            "eval_6_1hop": "cobalt-ent",
            "eval_6_2hop": "Anvil-Bridge",
            "eval_6_3hop": "9364",
            "eval_7_1hop": "crimson-gov",
            "eval_7_2hop": "Loom-Watch",
            "eval_7_3hop": "9455",
            "eval_8_1hop": "emerald-sec",
            "eval_8_2hop": "Forge-Signal",
            "eval_8_3hop": "9546",
        }
        valid_chunk_ids = {f"chunk_{i}" for i in range(m["num_chunks"])}
        got_heldout: dict[str, str] = {}
        for row in out["result"]["held_out_predictions"]:
            got_heldout[row["query_id"]] = row["grpo_answer"]
            gchunks = row["grounded_chunk_ids"]
            self.assertGreaterEqual(len(gchunks), 1)
            self.assertTrue(set(gchunks).issubset(valid_chunk_ids))
            if row["hops"] >= 2:
                self.assertGreaterEqual(len(set(gchunks)), 2)
        self.assertEqual(got_heldout, expected_heldout)

    def test_warm_start_updates_parameters_and_beats_prewarm_frozen_and_cold_start(self) -> None:
        dataset = build_support_desk_dataset()
        cfg = RewardConfig(lambda_1=0.40, lambda_2=0.20, lambda_3=0.30)

        strict_pol, strict_hist = train_adaptive_support_policy(
            dataset,
            iterations=14,
            group_size=12,
            inner_epochs=3,
            learning_rate=0.08,
            kl_beta=0.008,
            max_turns=4,
            seed=42,
            reward_config=cfg,
        )
        warm_pol, warm_hist = train_adaptive_support_policy(
            dataset,
            queries=dataset.wave2_queries,
            initial_policy=strict_pol,
            iterations=14,
            group_size=12,
            inner_epochs=3,
            learning_rate=0.08,
            kl_beta=0.004,
            max_turns=9,
            seed=42,
            reward_config=cfg,
        )
        # Warm-start must actually update both policy weight matrices relative to Wave 1
        self.assertNotEqual(warm_pol.action_weights, strict_pol.action_weights)
        self.assertNotEqual(warm_pol.query_weights, strict_pol.query_weights)

        warm_rep = evaluate_support_desk_routing(
            dataset,
            strict_pol,
            seed=42,
            reward_config=cfg,
            training_history=strict_hist,
            warm_start_policy=warm_pol,
            warm_start_history=warm_hist,
        )
        self.assertLess(warm_rep["metrics"]["pre_warm_eval_f1"], warm_rep["metrics"]["warm_start_eval_f1"])
        self.assertGreater(warm_rep["metrics"]["warm_start_eval_f1_gain"], 0.5)
        self.assertGreater(warm_rep["metrics"]["warm_start_wave2_f1_gain"], 0.5)

        # Same-budget cold-start (initial_policy=None) on Wave 2 underperforms warm-start
        cold_pol, cold_hist = train_adaptive_support_policy(
            dataset,
            queries=dataset.wave2_queries,
            initial_policy=None,
            iterations=14,
            group_size=12,
            inner_epochs=3,
            learning_rate=0.08,
            kl_beta=0.004,
            max_turns=9,
            seed=42,
            reward_config=cfg,
        )
        cold_rep = evaluate_support_desk_routing(
            dataset,
            strict_pol,
            seed=42,
            reward_config=cfg,
            training_history=strict_hist,
            warm_start_policy=cold_pol,
            warm_start_history=cold_hist,
        )
        self.assertLess(
            cold_rep["metrics"]["warm_start_eval_f1"],
            warm_rep["metrics"]["warm_start_eval_f1"],
        )

        # Freezing Wave-2 parameter updates collapses warm-start gain to zero
        orig_train = GRPOTrainer.train

        def _freeze_warm_start_updates(self_trainer, queries, initial_policy=None):
            if initial_policy is None:
                return orig_train(self_trainer, queries, initial_policy=None)
            with mock.patch.object(_AdamMatrixState, "step_ascent", lambda *a, **kw: None):
                return orig_train(self_trainer, queries, initial_policy=initial_policy)

        with mock.patch.object(GRPOTrainer, "train", _freeze_warm_start_updates):
            frozen = run_adaptive_support_grpo_calibration(
                seed=42, include_unshaped_ablation=False
            )
        self.assertEqual(frozen["metrics"]["warm_start_eval_f1_gain"], 0.0)
        self.assertEqual(frozen["metrics"]["warm_start_wave2_f1_gain"], 0.0)
        self.assertLess(frozen["metrics"]["warm_start_eval_f1"], 0.5)

    def test_cross_seed_stability_across_representative_seeds(self) -> None:
        dataset = build_support_desk_dataset()
        # Verify all episodes are real cross-chunk entity episodes >= threshold
        self.assertEqual(len(dataset.memory_store.episodes), 9)
        for ep in dataset.memory_store.episodes:
            self.assertGreaterEqual(len(ep.entities), 1)
            self.assertGreaterEqual(len(ep.chunk_ids), 2)
            self.assertGreaterEqual(ep.mean_similarity, 0.34)

        for seed in (1, 2, 7, 13, 42, 123):
            rep = run_adaptive_support_grpo_calibration(seed=seed, include_unshaped_ablation=True)
            m = rep["metrics"]
            self.assertLess(m["pre_warm_eval_f1"], 1.0, f"seed={seed} had no pre-warm gap")
            self.assertLess(m["pre_warm_wave2_f1"], 1.0, f"seed={seed} solved wave2 pre-warm")
            self.assertEqual(m["warm_start_eval_f1"], 1.0, f"seed={seed} failed overall F1")
            self.assertEqual(m["grpo_multihop_f1"], 1.0, f"seed={seed} failed multihop F1")
            self.assertGreater(m["warm_start_eval_f1_gain"], 0.0, f"seed={seed} no eval gain")
            self.assertGreater(m["warm_start_wave2_f1_gain"], 0.0, f"seed={seed} no wave2 gain")
            self.assertEqual(m["warm_start_wave1_retention_f1"], 1.0, f"seed={seed} forgot wave1")
            self.assertEqual(m["warm_start_wave2_f1"], 1.0, f"seed={seed} failed wave2")
            self.assertTrue(m["depth_monotonic"], f"seed={seed} failed depth monotonicity")
            self.assertEqual(m["grpo_redundant_searches"], 0.0, f"seed={seed} had redundancy")
            self.assertLess(
                m["strict_train_mean_redundancy_rate"],
                m["unshaped_train_mean_redundancy_rate"],
                f"seed={seed} strict did not beat unshaped train redundancy",
            )
            if seed in (1, 2, 42, 123):
                self.assertEqual(m["searches_1hop"], 1.0, f"seed={seed} failed 1-hop depth")
                self.assertEqual(m["searches_2hop"], 2.0, f"seed={seed} failed 2-hop depth")
                self.assertEqual(m["searches_3hop"], 3.0, f"seed={seed} failed 3-hop depth")

    def test_noop_grpo_trainer_collapses_heldout_metrics(self) -> None:
        with mock.patch(
            "use_cases.adaptive_support_grpo_calibration.GRPOTrainer.train",
            return_value=(ActionPolicy(), []),
        ):
            mutated = run_adaptive_support_grpo_calibration(
                seed=42, include_unshaped_ablation=False
            )
        self.assertEqual(mutated["metrics"]["grpo_overall_f1"], 0.0)
        self.assertFalse(mutated["metrics"]["depth_monotonic"])

    def test_custom_specs_and_single_tier_subset_consistency(self) -> None:
        subset = DEFAULT_SUPPORT_SPECS[:4]
        dataset = build_support_desk_dataset(specs=subset, train_count=2)
        self.assertEqual(len(dataset.train_queries), 6)
        self.assertEqual(len(dataset.wave2_queries), 0)
        self.assertEqual(len(dataset.eval_queries), 6)
        pol, hist = train_adaptive_support_policy(dataset, iterations=2, group_size=3, seed=42)
        self.assertEqual(len(hist), 2)
        rep = evaluate_support_desk_routing(dataset, pol, seed=42, training_history=hist)
        self.assertEqual(rep["metrics"]["num_train_queries"], 6)
        self.assertEqual(rep["metrics"]["num_eval_queries"], 6)

        # 1-hop-only consistency between evaluator and independent oracle (both return 0.0)
        q1_only = [q for q in dataset.eval_queries if q.hops == 1]
        ds1 = SupportDeskDataset(
            dataset.specs,
            dataset.dialogue_turns,
            dataset.memory_store,
            dataset.train_queries,
            q1_only,
        )
        ev1 = evaluate_support_desk_routing(ds1, build_postmortem_foraging_policy())
        preds1 = {
            r["query_id"]: r["grpo_answer"] for r in ev1["result"]["held_out_predictions"]
        }
        oracle1 = evaluate_support_routing_oracle(preds1, q1_only)
        self.assertEqual(ev1["metrics"]["grpo_multihop_f1"], 0.0)
        self.assertFalse(ev1["metrics"]["depth_monotonic"])
        self.assertEqual(ev1["metrics"]["adaptive_depth_gap"], 0.0)
        self.assertEqual(oracle1["multihop_f1"], 0.0)
        self.assertEqual(oracle1["overall_f1"], 1.0)

        # 3-hop-only eval subset must return depth_monotonic=False and adaptive_depth_gap=0.0
        q3_only = [q for q in dataset.eval_queries if q.hops == 3]
        ds3 = SupportDeskDataset(
            dataset.specs,
            dataset.dialogue_turns,
            dataset.memory_store,
            dataset.train_queries,
            q3_only,
        )
        ev3 = evaluate_support_desk_routing(ds3, build_postmortem_foraging_policy())
        self.assertEqual(ev3["metrics"]["grpo_overall_f1"], 1.0)
        self.assertEqual(ev3["metrics"]["searches_3hop"], 3.0)
        self.assertFalse(ev3["metrics"]["depth_monotonic"])
        self.assertEqual(ev3["metrics"]["adaptive_depth_gap"], 0.0)

        # 2+3-hop eval subset computes adaptive_depth_gap across present hops (3.0 - 2.0 == 1.0)
        q23_only = [q for q in dataset.eval_queries if q.hops in (2, 3)]
        ds23 = SupportDeskDataset(
            dataset.specs,
            dataset.dialogue_turns,
            dataset.memory_store,
            dataset.train_queries,
            q23_only,
        )
        ev23 = evaluate_support_desk_routing(ds23, build_postmortem_foraging_policy())
        self.assertTrue(ev23["metrics"]["depth_monotonic"])
        self.assertEqual(ev23["metrics"]["adaptive_depth_gap"], 1.0)


class TestInputValidationAndDefensiveIsolation(unittest.TestCase):
    """Exhaustive edge/invalid input validation, immutability, and core safety checks."""

    def test_rejects_empty_and_wrong_container_sequences(self) -> None:
        bad_sequences: list[object] = ["not-a-seq", b"bytes", bytearray(b"abc"), {"a": 1}, 123]
        for bad in bad_sequences:
            with self.assertRaises(TypeError):
                run_incident_postmortem_foraging(turns=bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                run_incident_postmortem_foraging(queries=bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                run_compliance_audit_reward_shaping(turns=bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                run_compliance_audit_reward_shaping(cases=bad)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                build_support_desk_dataset(specs=bad, train_count=1)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            run_incident_postmortem_foraging(turns=[])
        with self.assertRaises(ValueError):
            run_incident_postmortem_foraging(queries=[])
        with self.assertRaises(ValueError):
            run_compliance_audit_reward_shaping(turns=[])
        with self.assertRaises(ValueError):
            run_compliance_audit_reward_shaping(cases=[])
        with self.assertRaises(ValueError):
            build_support_desk_dataset(specs=[], train_count=1)

    def test_rejects_bools_where_numbers_expected(self) -> None:
        with self.assertRaises(TypeError):
            run_incident_postmortem_foraging(chunk_budget=True)
        with self.assertRaises(TypeError):
            run_incident_postmortem_foraging(max_turns=False)
        with self.assertRaises(TypeError):
            run_incident_postmortem_foraging(baseline_top_k=True)
        with self.assertRaises(TypeError):
            run_incident_postmortem_foraging(episode_similarity_threshold=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            run_compliance_audit_reward_shaping(redundant_repeats=True)
        with self.assertRaises(TypeError):
            run_compliance_audit_reward_shaping(
                reward_config=RewardConfig(lambda_1=True, lambda_2=0.2, lambda_3=0.3)  # type: ignore[arg-type]
            )
        with self.assertRaises(TypeError):
            run_adaptive_support_grpo_calibration(iterations=True)
        with self.assertRaises(TypeError):
            run_adaptive_support_grpo_calibration(group_size=True)
        with self.assertRaises(TypeError):
            run_adaptive_support_grpo_calibration(seed=False)
        with self.assertRaises(TypeError):
            run_all_use_cases(seed=True)
        with self.assertRaises(TypeError):
            run_all_benchmarks(runs=True)
        with self.assertRaises(TypeError):
            run_all_benchmarks(seed=False)

    def test_rejects_duplicates_case_variants_extreme_floats_and_malformed_dataclasses(self) -> None:
        # Whitespace-padded and case-variant duplicates across all 3 use cases
        _, q1 = build_incident_postmortem_log()
        q0 = q1[0]
        q_ws = IncidentPostmortemQuery(
            f"  {q0.query_id.upper()}  ",
            q0.incident_id,
            q0.hops,
            q0.question,
            q0.expected_answer,
            q0.expected_chain,
            q0.crosses_boundary,
        )
        with self.assertRaises(ValueError):
            run_incident_postmortem_foraging(queries=[q0, q_ws])
        with self.assertRaises(ValueError):
            evaluate_postmortem_oracle({}, [q0, q0])
        with self.assertRaises(ValueError):
            evaluate_postmortem_oracle({}, [q0, q_ws])

        _, c2 = build_compliance_audit_transcript()
        c0 = c2[0]
        c_ws = ComplianceAuditCase(
            f" {c0.case_id.lower()} ",
            c0.account_id,
            c0.policy_id,
            c0.expected_filing_code,
            c0.question,
        )
        with self.assertRaises(ValueError):
            run_compliance_audit_reward_shaping(cases=[c0, c_ws])

        # Case-variant duplicate entities rejected by _validate_specs
        s0 = SupportRoutingSpec("Tenant-Alpha", "gold-sla", "Cluster-A", "Queue-A", "9001")
        for dup_spec in (
            SupportRoutingSpec("tenant-alpha", "silver-sla", "Cluster-B", "Queue-B", "9002"),
            SupportRoutingSpec("Tenant-Beta", "silver-sla", "cluster-a", "Queue-B", "9002"),
            SupportRoutingSpec("Tenant-Beta", "silver-sla", "Cluster-B", "queue-a", "9002"),
            SupportRoutingSpec("Tenant-Beta", "silver-sla", "Cluster-B", "Queue-B", "9001"),
        ):
            with self.assertRaises(ValueError):
                build_support_desk_dataset(specs=[s0, dup_spec], train_count=1)

        # Malformed BenchmarkQuery fields rejected in UC3 APIs and support oracle
        ds = build_support_desk_dataset(specs=DEFAULT_SUPPORT_SPECS[:3], train_count=1)
        malformed_queries = [
            BenchmarkQuery("q1", 1, None, "ans", "s", ("s",)),  # type: ignore[arg-type]
            BenchmarkQuery("q1", 1, "  ", "ans", "s", ("s",)),
            BenchmarkQuery("q1", 1, "What?", None, "s", ("s",)),  # type: ignore[arg-type]
            BenchmarkQuery("q1", 1, "What?", "  ", "s", ("s",)),
            BenchmarkQuery("q1", True, "What?", "ans", "s", ("s",)),  # type: ignore[arg-type]
            BenchmarkQuery("q1", 0, "What?", "ans", "s", ("s",)),
            BenchmarkQuery("  ", 1, "What?", "ans", "s", ("s",)),
        ]
        for bad_bq in malformed_queries:
            bad_ds = SupportDeskDataset(
                ds.specs, ds.dialogue_turns, ds.memory_store, [bad_bq], [bad_bq]
            )
            with self.assertRaises((TypeError, ValueError)):
                train_adaptive_support_policy(bad_ds, iterations=1, group_size=2)
            with self.assertRaises((TypeError, ValueError)):
                evaluate_support_desk_routing(bad_ds, ActionPolicy())

        for bad_oracle_q in (
            BenchmarkQuery("q1", 1, "Q?", None, "s", ("s",)),  # type: ignore[arg-type]
            BenchmarkQuery("q1", 1, "Q?", "  ", "s", ("s",)),
            BenchmarkQuery("q1", True, "Q?", "ans", "s", ("s",)),  # type: ignore[arg-type]
            BenchmarkQuery("q1", 0, "Q?", "ans", "s", ("s",)),
            BenchmarkQuery("  ", 1, "Q?", "ans", "s", ("s",)),
        ):
            with self.assertRaises((TypeError, ValueError)):
                evaluate_support_routing_oracle({"q1": "ans"}, [bad_oracle_q])

        dup_bq_a = BenchmarkQuery("Q-1", 1, "What?", "ans", "s", ("s",))
        dup_bq_b = BenchmarkQuery(" q-1 ", 1, "What?", "ans", "s", ("s",))
        with self.assertRaises(ValueError):
            evaluate_support_routing_oracle({"Q-1": "ans"}, [dup_bq_a, dup_bq_b])
        with self.assertRaises(ValueError):
            train_adaptive_support_policy(ds, queries=[dup_bq_a, dup_bq_b], iterations=1, group_size=2)

        # Malformed or out-of-range TrainingIterationStats rejected cleanly
        # (NaN/Inf/str/iteration<=0/bool/1e308/-1e308/negative/>1.0 rates)
        bad_stats = [
            TrainingIterationStats(1, float("nan"), 0.5, 1.0, 0.0, 0.0, 0.0),
            TrainingIterationStats(1, 0.5, 0.5, 1.0, 0.0, float("inf"), 0.0),
            TrainingIterationStats(1, "bad", 0.5, 1.0, 0.0, 0.0, 0.0),  # type: ignore[arg-type]
            TrainingIterationStats(0, 0.5, 0.5, 1.0, 0.0, 0.0, 0.0),
            TrainingIterationStats(True, 0.5, 0.5, 1.0, 0.0, 0.0, 0.0),  # type: ignore[arg-type]
            TrainingIterationStats(1, 1e308, 0.5, 1.0, 0.0, 0.0, 0.0),
            TrainingIterationStats(1, -1e308, 0.5, 1.0, 0.0, 0.0, 0.0),
            TrainingIterationStats(1, 0.5, -0.1, 1.0, 0.0, 0.0, 0.0),
            TrainingIterationStats(1, 0.5, 1.5, 1.0, 0.0, 0.0, 0.0),
            TrainingIterationStats(1, 0.5, 0.5, -1.0, 0.0, 0.0, 0.0),
            TrainingIterationStats(1, 0.5, 0.5, 1e308, 0.0, 0.0, 0.0),
            TrainingIterationStats(1, 0.5, 0.5, 1.0, -0.1, 0.0, 0.0),
            TrainingIterationStats(1, 0.5, 0.5, 1.0, 1.1, 0.0, 0.0),
            TrainingIterationStats(1, 0.5, 0.5, 1.0, 0.0, 1e308, 0.0),
            TrainingIterationStats(1, 0.5, 0.5, 1.0, 0.0, 99.0, 0.0),
            TrainingIterationStats(1, 0.5, 0.5, 1.0, 0.0, -0.5, 0.0),
            TrainingIterationStats(1, 0.5, 0.5, 1.0, 0.0, 0.0, 1.2),
        ]
        for bad_st in bad_stats:
            with self.assertRaises((TypeError, ValueError)):
                evaluate_support_desk_routing(ds, ActionPolicy(), training_history=[bad_st])
            with self.assertRaises((TypeError, ValueError)):
                evaluate_support_desk_routing(ds, ActionPolicy(), unshaped_history=[bad_st])

        # Boundary-valid extreme mean_reward (-1e6 -> +1e6) remains strictly finite JSON
        bounded_hist = [
            TrainingIterationStats(1, -1e6, 0.0, 0.0, 1.0, 0.0, 0.0),
            TrainingIterationStats(2, 1e6, 1.0, 3.0, 0.0, 1.0, 1.0),
        ]
        bounded_rep = evaluate_support_desk_routing(
            ds, ActionPolicy(), training_history=bounded_hist, unshaped_history=bounded_hist
        )
        self.assertEqual(bounded_rep["metrics"]["train_reward_gain"], 2e6)
        json.dumps(bounded_rep, allow_nan=False)

        # Extreme learning_rate / kl_beta / warm_start_* rejected upfront before training
        for bad_lr in (1e308, 1e6, 100.01):
            with self.assertRaises(ValueError):
                train_adaptive_support_policy(ds, iterations=1, group_size=2, learning_rate=bad_lr)
            with self.assertRaises(ValueError):
                run_adaptive_support_grpo_calibration(
                    specs=DEFAULT_SUPPORT_SPECS[:3],
                    train_count=1,
                    iterations=1,
                    group_size=2,
                    learning_rate=bad_lr,
                )
            with self.assertRaises(ValueError):
                run_adaptive_support_grpo_calibration(
                    specs=DEFAULT_SUPPORT_SPECS[:3],
                    train_count=1,
                    iterations=1,
                    group_size=2,
                    warm_start_learning_rate=bad_lr,
                )
            with self.assertRaises(ValueError):
                GRPOConfig(learning_rate=bad_lr)

        for bad_kl in (1e308, 1e5, 10000.1):
            with self.assertRaises(ValueError):
                train_adaptive_support_policy(ds, iterations=1, group_size=2, kl_beta=bad_kl)
            with self.assertRaises(ValueError):
                run_adaptive_support_grpo_calibration(
                    specs=DEFAULT_SUPPORT_SPECS[:3],
                    train_count=1,
                    iterations=1,
                    group_size=2,
                    kl_beta=bad_kl,
                )
            with self.assertRaises(ValueError):
                run_adaptive_support_grpo_calibration(
                    specs=DEFAULT_SUPPORT_SPECS[:3],
                    train_count=1,
                    iterations=1,
                    group_size=2,
                    warm_start_kl_beta=bad_kl,
                )
            with self.assertRaises(ValueError):
                GRPOConfig(kl_beta=bad_kl)

        # Extreme float magnitudes (1e308) rejected cleanly in RewardConfig and ActionPolicy
        huge_cfg = RewardConfig(lambda_1=1e308, lambda_2=1e308, lambda_3=0.3)
        with self.assertRaises(ValueError):
            run_incident_postmortem_foraging(reward_config=huge_cfg)
        with self.assertRaises(ValueError):
            run_compliance_audit_reward_shaping(reward_config=huge_cfg)
        with self.assertRaises(ValueError):
            evaluate_support_desk_routing(ds, ActionPolicy(), reward_config=huge_cfg)

        huge_pol = ActionPolicy(
            action_weights=[[1e308] * 12, [0.0] * 12, [0.0] * 12],
            query_weights=[[0.0] * 6] * 3,
        )
        # Direct core softmax must remain finite without NaN even under huge weights
        probs_huge = huge_pol.action_probs([1.0] * 12)
        self.assertTrue(all(math.isfinite(p) for p in probs_huge))
        self.assertAlmostEqual(sum(probs_huge), 1.0, places=6)

        bad_policies = [
            huge_pol,
            ActionPolicy(action_weights=[[float("nan")] * 12] * 3, query_weights=[[0.0] * 6] * 3),
            ActionPolicy(action_weights=[[float("inf")] * 12] * 3, query_weights=[[0.0] * 6] * 3),
            ActionPolicy(action_weights=[[True] * 12] * 3, query_weights=[[0.0] * 6] * 3),  # type: ignore[list-item]
            ActionPolicy(action_weights=[[0.0] * 12], query_weights=[[0.0] * 6] * 3),
            ActionPolicy(action_weights=[[0.0] * 3] * 3, query_weights=[[0.0] * 6] * 3),
            ActionPolicy(action_weights=[], query_weights=[]),
        ]
        for bad_pol in bad_policies:
            with self.assertRaises((TypeError, ValueError)):
                run_incident_postmortem_foraging(policy=bad_pol)
            with self.assertRaises((TypeError, ValueError)):
                run_compliance_audit_reward_shaping(policy=bad_pol)
            with self.assertRaises((TypeError, ValueError)):
                evaluate_support_desk_routing(ds, bad_pol)

        # Malformed training_history container and SupportDeskDataset fields raise TypeError
        for bad_hist in ("abc", b"abc", {"a": 1}, [object()]):
            with self.assertRaises(TypeError):
                evaluate_support_desk_routing(
                    ds, ActionPolicy(), training_history=bad_hist  # type: ignore[arg-type]
                )

        bad_store_ds = SupportDeskDataset(
            ds.specs, ds.dialogue_turns, "not-a-store", ds.train_queries, ds.eval_queries  # type: ignore[arg-type]
        )
        with self.assertRaises(TypeError):
            train_adaptive_support_policy(bad_store_ds)
        with self.assertRaises(TypeError):
            evaluate_support_desk_routing(bad_store_ds, ActionPolicy())

        bad_queries_ds = SupportDeskDataset(
            ds.specs, ds.dialogue_turns, ds.memory_store, ["not-a-query"], ["not-a-query"]  # type: ignore[list-item]
        )
        with self.assertRaises(TypeError):
            train_adaptive_support_policy(bad_queries_ds)
        with self.assertRaises(TypeError):
            evaluate_support_desk_routing(bad_queries_ds, ActionPolicy())

    def test_oracle_input_validation_rejects_degenerate_and_malformed_inputs(self) -> None:
        # evaluate_compliance_rubric_oracle
        for bad_order in ((), ("a",), "ab", ("a", "a"), ("a", " a "), {"a": 1}):
            with self.assertRaises((TypeError, ValueError)):
                evaluate_compliance_rubric_oracle([{"a": 1.0, "b": 0.5}], rubric_order=bad_order)  # type: ignore[arg-type]
        for bad_scores in (
            [{"a": float("nan"), "b": 1.0}],
            [{"a": float("inf"), "b": float("inf")}],
            [{"a": float("-inf"), "b": 1.0}],
            [{"a": True, "b": False}],
            [{"a": 1.0}],
            ["not-a-mapping"],
            "not-a-seq",
        ):
            with self.assertRaises((TypeError, ValueError)):
                evaluate_compliance_rubric_oracle(bad_scores, rubric_order=("a", "b"))  # type: ignore[arg-type]

        # evaluate_postmortem_oracle & evaluate_support_routing_oracle
        for bad_q in ("abc", b"abc", {"a": 1}, ["not-a-query"], []):
            with self.assertRaises((TypeError, ValueError)):
                evaluate_postmortem_oracle({}, bad_q)  # type: ignore[arg-type]
            with self.assertRaises((TypeError, ValueError)):
                evaluate_support_routing_oracle({}, bad_q)  # type: ignore[arg-type]

        _, q1 = build_incident_postmortem_log()
        ds = build_support_desk_dataset(specs=DEFAULT_SUPPORT_SPECS[:3], train_count=1)
        for bad_preds in (["bad"], None, "bad"):
            with self.assertRaises(TypeError):
                evaluate_postmortem_oracle(bad_preds, q1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                evaluate_support_routing_oracle(bad_preds, ds.eval_queries)  # type: ignore[arg-type]

    def test_immutability_defensive_copying_and_core_validation(self) -> None:
        # IncidentPostmortemQuery.expected_chain coerced to immutable tuple
        caller_chain = ["Incident-402", "Checkout-API"]
        q = IncidentPostmortemQuery("q1", "Incident-402", 1, "What?", "Checkout-API", caller_chain)  # type: ignore[arg-type]
        caller_chain.append("MUTATED")
        self.assertIsInstance(q.expected_chain, tuple)
        self.assertEqual(q.expected_chain, ("Incident-402", "Checkout-API"))

        # USE_CASE_REGISTRY and RUNNERS are immutable
        with self.assertRaises(TypeError):
            USE_CASE_REGISTRY[0]["slug"] = "corrupted"  # type: ignore[index]
        with self.assertRaises(TypeError):
            RUNNERS["extra"] = run_incident_postmortem_foraging  # type: ignore[index]

        # Mutating returned payloads does not affect subsequent runs
        first = run_incident_postmortem_foraging()
        first["metrics"]["multiturn_overall_f1"] = -999.0
        first["result"]["investigations"].clear()
        second = run_incident_postmortem_foraging()
        self.assertEqual(second["metrics"]["multiturn_overall_f1"], 1.0)
        self.assertEqual(len(second["result"]["investigations"]), 12)

        # HybridVectorizer score_query returns defensive copy
        vec = HybridVectorizer().fit(["Service-Alpha in us-east-9", "Vault-Emerald uses ChaCha20"])
        scores_a = vec.score_query("Service-Alpha")
        expected_first = scores_a[0]
        scores_a[0] = -999.0
        self.assertEqual(vec.score_query("Service-Alpha")[0], expected_first)

        # ForagingAction validates tier/top_k and preserves attributes across XML tag roundtrip
        act = ForagingAction(kind=ACTION_SEARCH, content="Service-Alpha", tier="episode", top_k=5)
        roundtrip = ForagingAction.from_tag(act.to_tag())
        self.assertEqual(roundtrip.top_k, 5)
        self.assertEqual(roundtrip.tier, "episode")
        self.assertEqual(roundtrip.content, "Service-Alpha")

        with self.assertRaises(ValueError):
            ForagingAction(kind=ACTION_SEARCH, content="x", tier="invalid")
        with self.assertRaises(ValueError):
            ForagingAction(kind=ACTION_SEARCH, content="x", top_k=0)
        with self.assertRaises(TypeError):
            ForagingAction(kind=ACTION_SEARCH, content="x", top_k=True)
        with self.assertRaises(TypeError):
            ForagingAction(kind=ACTION_SEARCH, content=None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ForagingAction(kind=ACTION_SEARCH, content=123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ForagingAction(kind=ACTION_SEARCH, content="x", query_mode=True)
        with self.assertRaises(ValueError):
            ForagingAction(kind=ACTION_SEARCH, content="x", query_mode=99)
        with self.assertRaises(TypeError):
            ForagingAction.from_tag(None)  # type: ignore[arg-type]
        for bad_tag in (
            '<search tier="bogus" top_k="0">q</search>',
            '<search tier="bogus">q</search>',
            '<search tier="">q</search>',
            '<search top_k="0">q</search>',
            '<search top_k="-2">q</search>',
            '<search top_k="abc">q</search>',
        ):
            with self.assertRaises(ValueError):
                ForagingAction.from_tag(bad_tag)

        with self.assertRaises(ValueError):
            GRPOConfig(group_size=0)
        with self.assertRaises(ValueError):
            GRPOConfig(iterations=0)
        with self.assertRaises(TypeError):
            GRPOConfig(group_size=True)

        for bad_args in (
            ["--group-size", "0"],
            ["--iterations", "0"],
            ["--chunk-budget", "0"],
            ["--rho", "2.0"],
        ):
            proc = subprocess.run(
                [sys.executable, "-B", "-W", "error", "-m", "rl_memory_forager", *bad_args],
                cwd=REPO_ROOT,
                env=_offline_env("42"),
                capture_output=True,
                text=True,
                encoding="utf-8",
            )
            self.assertEqual(
                proc.returncode,
                2,
                f"Expected argparse rc=2 for {bad_args}, got {proc.returncode}: {proc.stderr}",
            )


class TestBenchmarksOraclesAndTracemalloc(unittest.TestCase):
    """Unmocked benchmark quality assertions, oracle sensitivity, cold-cache, and tracemalloc tests."""

    def test_unmocked_run_all_benchmarks_exact_quality_metrics(self) -> None:
        # Completely unmocked end-to-end execution verifying concrete quality outcomes for all 3 UCs
        payload = run_all_benchmarks(runs=1, seed=42)
        by_slug = {item["slug"]: item for item in payload["benchmarks"]}
        self.assertEqual(
            set(by_slug.keys()),
            {INCIDENT_POSTMORTEM_SLUG, COMPLIANCE_AUDIT_SLUG, ADAPTIVE_SUPPORT_SLUG},
        )

        # UC1 unmocked benchmark quality metrics
        q1 = by_slug[INCIDENT_POSTMORTEM_SLUG]["quality_metrics"]
        self.assertEqual(q1["multiturn_overall_f1"], 1.0)
        self.assertEqual(q1["multiturn_multihop_f1"], 1.0)
        self.assertEqual(q1["single_turn_boundary_f1"], 0.3333)
        self.assertEqual(q1["single_turn_flat_f1"], 0.0)
        self.assertEqual(q1["boundary_duplication_gain"], 1.0)
        self.assertEqual(q1["oracle_multiturn_overall_f1"], 1.0)
        self.assertEqual(q1["oracle_single_turn_boundary_f1"], 0.3333)
        self.assertEqual(q1["oracle_single_turn_flat_f1"], 0.0)
        self.assertEqual(q1["multiturn_chain_entity_recall"], 1.0)
        self.assertEqual(q1["provenance_integrity_rate"], 1.0)

        # UC2 unmocked benchmark quality metrics
        q2 = by_slug[COMPLIANCE_AUDIT_SLUG]["quality_metrics"]
        self.assertEqual(q2["shaped_rubric_concordance"], 1.0)
        self.assertEqual(q2["terminal_f1_rubric_concordance"], 0.6)
        self.assertEqual(q2["concordance_gain_over_terminal_f1"], 0.4)
        self.assertEqual(q2["shaped_ties"], 0)
        self.assertEqual(q2["terminal_f1_ties"], 12)
        self.assertEqual(q2["shaped_inversions"], 0)
        self.assertTrue(q2["oracle_exact_match"])
        self.assertAlmostEqual(q2["mean_redundancy_separation"], 0.4, places=4)
        self.assertAlmostEqual(q2["mean_consolidation_separation"], 0.3, places=4)
        self.assertAlmostEqual(q2["mean_abstention_separation"], 0.4, places=4)

        # UC3 unmocked benchmark quality metrics
        q3 = by_slug[ADAPTIVE_SUPPORT_SLUG]["quality_metrics"]
        self.assertEqual(q3["warm_start_eval_f1"], 1.0)
        self.assertEqual(q3["grpo_overall_f1"], 1.0)
        self.assertEqual(q3["grpo_multihop_f1"], 1.0)
        self.assertEqual(q3["pre_warm_eval_f1"], 0.3333)
        self.assertLess(q3["pre_warm_eval_f1"], q3["grpo_overall_f1"])
        self.assertGreater(q3["warm_start_eval_f1_gain"], 0.0)
        self.assertEqual(q3["pre_warm_wave2_f1"], 0.0)
        self.assertEqual(q3["warm_start_wave2_f1"], 1.0)
        self.assertGreater(q3["warm_start_wave2_f1_gain"], 0.0)
        self.assertGreater(q3["warm_start_3hop_f1_gain"], 0.0)
        self.assertEqual(q3["warm_start_wave1_retention_f1"], 1.0)
        self.assertEqual(q3["rag_overall_f1"], 0.3333)
        self.assertEqual(q3["rag_multihop_f1"], 0.0)
        self.assertEqual(q3["searches_1hop"], 1.0)
        self.assertEqual(q3["searches_2hop"], 2.0)
        self.assertEqual(q3["searches_3hop"], 3.0)
        self.assertTrue(q3["depth_monotonic"])
        self.assertEqual(q3["grpo_redundant_searches"], 0.0)
        self.assertLess(
            q3["strict_train_mean_redundancy_rate"],
            q3["unshaped_train_mean_redundancy_rate"],
        )

    def test_independent_oracles_detect_corrupted_predictions(self) -> None:
        _, queries = build_incident_postmortem_log()
        good_preds = {q.query_id: q.expected_answer for q in queries}
        bad_preds = {q.query_id: "zzzz-invalid" for q in queries}
        self.assertEqual(evaluate_postmortem_oracle(good_preds, queries)["overall_f1"], 1.0)
        self.assertEqual(evaluate_postmortem_oracle(bad_preds, queries)["overall_f1"], 0.0)

        perfect_scores = [{name: float(5 - i) for i, name in enumerate(RUBRIC_ORDER)}]
        inverted_scores = [{name: float(i) for i, name in enumerate(RUBRIC_ORDER)}]
        self.assertEqual(evaluate_compliance_rubric_oracle(perfect_scores)["concordance"], 1.0)
        inv_res = evaluate_compliance_rubric_oracle(inverted_scores)
        self.assertEqual(inv_res["concordance"], 0.0)
        self.assertEqual(inv_res["inversions"], 10)

        dataset = build_support_desk_dataset()
        good_sup = {q.query_id: q.answer for q in dataset.eval_queries}
        bad_sup = {q.query_id: "bogus" for q in dataset.eval_queries}
        self.assertEqual(
            evaluate_support_routing_oracle(good_sup, dataset.eval_queries)["overall_f1"], 1.0
        )
        self.assertEqual(
            evaluate_support_routing_oracle(bad_sup, dataset.eval_queries)["overall_f1"], 0.0
        )

    def test_benchmark_oracle_sensitivity_to_degraded_solvers_and_baselines(self) -> None:
        # Degrading the postmortem policy must drop benchmark multiturn_overall_f1 to 0.0
        with mock.patch(
            "benchmarks.bench_use_cases.build_postmortem_foraging_policy",
            return_value=ActionPolicy(),
        ):
            b1_mut, _ = benchmark_incident_postmortem_foraging(runs=1, seed=42)
        self.assertEqual(b1_mut["quality_metrics"]["multiturn_overall_f1"], 0.0)
        self.assertEqual(b1_mut["quality_metrics"]["boundary_duplication_gain"], 1.0)

        # Removing reward shaping in compliance benchmark must degrade concordance to 0.6
        orig_compliance = run_compliance_audit_reward_shaping

        def _unshaped_compliance(*args, **kwargs):
            kwargs["reward_config"] = RewardConfig(lambda_1=0.0, lambda_2=0.0, lambda_3=0.0)
            return orig_compliance(*args, **kwargs)

        with mock.patch(
            "benchmarks.bench_use_cases.run_compliance_audit_reward_shaping",
            side_effect=_unshaped_compliance,
        ):
            b2_mut, _ = benchmark_compliance_audit_reward_shaping(runs=1, seed=42)
        self.assertEqual(b2_mut["quality_metrics"]["shaped_rubric_concordance"], 0.6)
        self.assertEqual(b2_mut["quality_metrics"]["shaped_ties"], 12)

        # Corrupting the compliance baseline scorer must be reflected in terminal_f1_rubric_concordance
        with mock.patch(
            "benchmarks.bench_use_cases._score_terminal_f1_only_baseline",
            return_value=[{name: 1.0 for name in RUBRIC_ORDER} for _ in range(3)],
        ):
            b2_base_mut, _ = benchmark_compliance_audit_reward_shaping(runs=1, seed=42)
        self.assertEqual(b2_base_mut["quality_metrics"]["terminal_f1_rubric_concordance"], 0.0)
        self.assertEqual(b2_base_mut["quality_metrics"]["terminal_f1_ties"], 30)

        # Tampering with pre-rounded shaped_reward must be caught by first-principles recomputation
        def _tampered_compliance(*args, **kwargs):
            res = orig_compliance(*args, **kwargs)
            res["result"]["cases"][0]["profiles"]["abstaining_auditor"]["shaped_reward"] = 9.99
            return res

        with mock.patch(
            "benchmarks.bench_use_cases.run_compliance_audit_reward_shaping",
            side_effect=_tampered_compliance,
        ):
            with self.assertRaises(ValueError):
                benchmark_compliance_audit_reward_shaping(runs=1, seed=42)

        # Returning an untrained policy from the GRPO trainer must collapse benchmark quality metrics
        with mock.patch(
            "benchmarks.bench_use_cases.train_adaptive_support_policy",
            return_value=(ActionPolicy(), []),
        ):
            b3_mut, base3 = benchmark_adaptive_support_grpo_calibration(runs=1, seed=42)
        self.assertEqual(b3_mut["quality_metrics"]["grpo_overall_f1"], 0.0)
        self.assertFalse(b3_mut["quality_metrics"]["depth_monotonic"])
        self.assertEqual(base3["serving_cache_mode"], "cold_per_pass")

    def test_cold_cache_symmetry_and_caller_safe_tracemalloc_no_spike_leak(self) -> None:
        # Verify _clear_store_query_caches clears both vectorizers
        ds = build_support_desk_dataset(specs=DEFAULT_SUPPORT_SPECS[:3], train_count=1)
        ds.memory_store.search("Tenant-Kestrel", tier="both", top_k=2)
        self.assertGreater(len(ds.memory_store.trace_vectorizer._query_cache), 0)
        _clear_store_query_caches(ds.memory_store)
        self.assertEqual(len(ds.memory_store.trace_vectorizer._query_cache), 0)
        self.assertEqual(len(ds.memory_store.episode_vectorizer._query_cache), 0)

        # Verify cold-cache clearing runs before every offline training block and serving pass
        with mock.patch(
            "benchmarks.bench_use_cases._clear_store_query_caches",
            wraps=_clear_store_query_caches,
        ) as spy_clear:
            benchmark_adaptive_support_grpo_calibration(
                runs=1, seed=42, iterations=2, group_size=2, warm_start_iterations=2, warm_start_group_size=2
            )
        # 3 offline training blocks + 1 memory pass + 1 inner serving + 4 timed serving passes = 9 calls
        self.assertGreaterEqual(spy_clear.call_count, 9)

        # Case A: tracemalloc starts inactive and remains inactive
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        b1, _ = benchmark_incident_postmortem_foraging(runs=2, seed=42)
        self.assertFalse(tracemalloc.is_tracing())
        self.assertGreater(b1["peak_memory_kb"], 0.0)

        # Case B: tracemalloc already active after a 5 MB caller spike -> must not leak 5 MB
        tracemalloc.start()
        try:
            spike = bytearray(5 * 1024 * 1024)
            self.assertEqual(len(spike), 5 * 1024 * 1024)
            del spike

            # Zero-alloc callable stays <= 1.0 KB without Snapshot overhead or 5 MB spike
            _, zero_kb = _measure_peak_memory_kb(lambda: 42)
            self.assertGreater(zero_kb, 0.0)
            self.assertLessEqual(zero_kb, 1.0)

            b1_active, _ = benchmark_incident_postmortem_foraging(runs=2, seed=42)
            self.assertTrue(tracemalloc.is_tracing())
            b2_active, base2 = benchmark_compliance_audit_reward_shaping(runs=2, seed=42)
            self.assertTrue(tracemalloc.is_tracing())
            self.assertIn("pure_scoring_latency_ratio", base2)
            b3_active, base3 = benchmark_adaptive_support_grpo_calibration(
                runs=2,
                seed=42,
                iterations=2,
                group_size=3,
                warm_start_iterations=2,
                warm_start_group_size=3,
            )
            self.assertTrue(tracemalloc.is_tracing())
            self.assertEqual(base3["serving_cache_mode"], "cold_per_pass")
            for entry in (b1_active, b2_active, b3_active):
                self.assertGreater(entry["peak_memory_kb"], 0.0)
                self.assertLess(entry["peak_memory_kb"], 2048.0)
                self.assertTrue(math.isfinite(entry["peak_memory_kb"]))
                self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])
                self.assertGreater(entry["p50_ms"], 0.0)
                self.assertGreater(entry["ops_per_sec"], 0.0)
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()


class TestCLIAndDeterminismAndAssets(unittest.TestCase):
    """CLI execution, zero-warning clean-env behavior, determinism, registry, and SVG tests."""

    def test_registry_matches_runners(self) -> None:
        self.assertEqual(len(USE_CASE_REGISTRY), 3)
        self.assertEqual([item["slug"] for item in USE_CASE_REGISTRY], list(RUNNERS.keys()))

    def test_benchmarks_cli_help_zero_warnings_clean_env(self) -> None:
        # Clean environment without ambient PYTHONWARNINGS must emit zero runpy RuntimeWarnings
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "benchmarks.bench_use_cases", "--help"],
            cwd=REPO_ROOT,
            env=_offline_env("42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, "")
        self.assertIn("benchmarks.bench_use_cases", proc.stdout)

    def test_use_cases_cli_determinism_across_pythonhashseed(self) -> None:
        proc1 = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json"],
            cwd=REPO_ROOT,
            env=_offline_env("1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
            check=True,
        )
        proc42 = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-m", "use_cases", "--json"],
            cwd=REPO_ROOT,
            env=_offline_env("42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
            check=True,
        )
        self.assertEqual(proc1.stderr, "")
        self.assertEqual(proc42.stderr, "")
        self.assertEqual(proc1.stdout, proc42.stdout)
        parsed = json.loads(proc1.stdout)
        self.assertIn("use_cases", parsed)
        self.assertEqual(len(parsed["use_cases"]), 3)
        for item in parsed["use_cases"]:
            for key in ("slug", "title", "summary", "metrics", "result"):
                self.assertIn(key, item)

    def test_benchmarks_cli_schema_and_hashseed_invariant_quality_metrics(self) -> None:
        proc1 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "2",
                "--seed",
                "42",
            ],
            cwd=REPO_ROOT,
            env=_offline_env("1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
            check=True,
        )
        proc42 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "2",
                "--seed",
                "42",
            ],
            cwd=REPO_ROOT,
            env=_offline_env("42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="strict",
            check=True,
        )
        self.assertEqual(proc1.stderr, "")
        self.assertEqual(proc42.stderr, "")
        p1 = json.loads(proc1.stdout)
        p42 = json.loads(proc42.stdout)

        self.assertIn("benchmarks", p1)
        self.assertIn("baseline", p1)
        self.assertEqual(len(p1["benchmarks"]), 3)
        for b in p1["benchmarks"]:
            self.assertEqual(b["runs"], 2)
            self.assertGreater(b["mean_ms"], 0.0)
            self.assertGreater(b["p50_ms"], 0.0)
            self.assertGreaterEqual(b["p95_ms"], b["p50_ms"])
            self.assertGreater(b["ops_per_sec"], 0.0)
            self.assertGreater(b["peak_memory_kb"], 0.0)
            self.assertIsInstance(b["quality_metrics"], dict)

        # quality_metrics must be strictly identical across PYTHONHASHSEED values
        self.assertEqual(
            [b["quality_metrics"] for b in p1["benchmarks"]],
            [b["quality_metrics"] for b in p42["benchmarks"]],
        )

    def test_human_readable_cli_modes_and_invalid_cli_args(self) -> None:
        buf_uc = io.StringIO()
        with redirect_stdout(buf_uc):
            rc_uc = use_cases_cli_main(["--case", INCIDENT_POSTMORTEM_SLUG])
        self.assertEqual(rc_uc, 0)
        self.assertIn(INCIDENT_POSTMORTEM_SLUG, buf_uc.getvalue())

        buf_b = io.StringIO()
        with redirect_stdout(buf_b):
            rc_b = bench_cli_main(["--runs", "1", "--seed", "42"])
        self.assertEqual(rc_b, 0)
        self.assertIn(ADAPTIVE_SUPPORT_SLUG, buf_b.getvalue())

        with self.assertRaises(SystemExit) as cm:
            with mock.patch("sys.stderr", new_callable=io.StringIO):
                bench_cli_main(["--runs", "0"])
        self.assertNotEqual(cm.exception.code, 0)

    def test_architecture_svg_is_valid_accessible_xml(self) -> None:
        svg_path = REPO_ROOT / "docs" / "architecture.svg"
        raw = svg_path.read_text(encoding="utf-8")
        root = ET.fromstring(raw)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertEqual(root.attrib.get("role"), "img")
        self.assertIn("viewBox", root.attrib)
        self.assertIn("<title", raw)
        self.assertIn("<desc", raw)
        self.assertNotIn("<script", raw.lower())


if __name__ == "__main__":
    unittest.main()
