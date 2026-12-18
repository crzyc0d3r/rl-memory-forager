"""Unit and benchmark tests for Adaptive Multi-Turn Foraging Over Hierarchical Episodic Memory."""

from __future__ import annotations

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest import mock

from rl_memory_forager import (
    ACTION_ANSWER,
    ACTION_MEMORY,
    ACTION_SEARCH,
    ActionPolicy,
    ForagingAction,
    ForagingEnvironment,
    GRPOConfig,
    GRPOTrainer,
    HierarchicalMemoryStore,
    LLMAdapter,
    RewardConfig,
    build_multihop_benchmark,
    compute_trajectory_reward,
    consolidation_indicator,
    evaluate_policy,
    exact_token_f1,
    run_single_turn_baseline,
)
from rl_memory_forager.cli import main as cli_main


def _build_12_turn_coref_dialogue() -> list[tuple[str, str]]:
    """Construct a 12-turn dialogue with pronoun co-references across every 4-turn chunk boundary."""
    return [
        ("Alice", "Good morning, here is the infrastructure change log."),
        ("Bob", "Service-Alpha operates in cloud region us-east-9."),
        ("Alice", "Legacy-Proxy uses emergency port 9001 in staging."),
        # Turn 3: final utterance of chunk_0 -> duplicated as leading boundary utterance of chunk_1
        ("Bob", "Project-Nebula was migrated to the isolated enclave."),
        # Turn 4: first new utterance of chunk_1 -> anaphoric 'Its' refers to Project-Nebula in Turn 3
        ("Alice", "Its emergency port was updated to 8443."),
        ("Bob", "Its audit retention interval is 90-days."),
        # Turn 6: final utterance of chunk_1 -> duplicated as leading boundary utterance of chunk_2
        ("Alice", "Gateway-Delta manages external ingress traffic."),
        # Turn 7: first new utterance of chunk_2 -> anaphoric 'It' refers to Gateway-Delta in Turn 6
        ("Bob", "It forwards rejected packets to Sink-Omega."),
        ("Alice", "Sink-Omega archives payloads in cold-bucket-7."),
        # Turn 9: final utterance of chunk_2 -> duplicated as leading boundary utterance of chunk_3
        ("Bob", "Cluster-Titan coordinates cryptographic key rotation."),
        # Turn 10: first new utterance of chunk_3 -> anaphoric 'Its' refers to Cluster-Titan in Turn 9
        ("Alice", "Its rotation interval is 24-hours."),
        ("Bob", "Thanks, all updates are verified."),
    ]


class TestHierarchicalMemoryAndForager(unittest.TestCase):
    """Verification suite covering memory tiers, reward shaping, and GRPO multi-hop foraging."""

    def test_boundary_utterance_duplication_preserves_cross_chunk_coreference(self) -> None:
        """1. Split a 12-turn dialogue across chunks and verify boundary duplication preserves co-reference."""
        turns = _build_12_turn_coref_dialogue()
        self.assertEqual(len(turns), 12)

        store_with_dup = HierarchicalMemoryStore.from_dialogue(
            turns=turns,
            chunk_budget=4,
            budget_mode="utterances",
            duplicate_boundary=True,
            episode_similarity_threshold=0.30,
        )
        # 12 turns with budget 4 + 1-turn boundary overlap -> chunks [0..3], [3..6], [6..9], [9..11]
        self.assertEqual(len(store_with_dup.chunks), 4)
        for idx in range(1, len(store_with_dup.chunks)):
            prev_chunk = store_with_dup.chunks[idx - 1]
            curr_chunk = store_with_dup.chunks[idx]
            self.assertLessEqual(len(curr_chunk.utterances), 4)
            self.assertEqual(curr_chunk.utterances[0].turn_id, prev_chunk.utterances[-1].turn_id)
            self.assertTrue(curr_chunk.utterances[0].is_boundary_duplicate)
            self.assertEqual(curr_chunk.boundary_turn_id, prev_chunk.utterances[-1].turn_id)

        # Verify provenance links link(d_{i,j}) = c_i resolve accurately
        for trace in store_with_dup.traces:
            linked_chunk = store_with_dup.link(trace)
            self.assertEqual(linked_chunk.chunk_id, trace.chunk_id)

        # Verify cross-chunk pronoun co-references resolved in extracted traces
        all_trace_texts_dup = " ".join(t.text for t in store_with_dup.traces)
        self.assertIn("Project-Nebula's emergency port was updated to 8443.", all_trace_texts_dup)
        self.assertIn("Gateway-Delta forwards rejected packets to Sink-Omega.", all_trace_texts_dup)
        self.assertIn("Cluster-Titan's rotation interval is 24-hours.", all_trace_texts_dup)

        # Contrast against store WITHOUT boundary duplication
        store_no_dup = HierarchicalMemoryStore.from_dialogue(
            turns=turns,
            chunk_budget=4,
            budget_mode="utterances",
            duplicate_boundary=False,
            episode_similarity_threshold=0.30,
        )
        all_trace_texts_no_dup = " ".join(t.text for t in store_no_dup.traces)
        self.assertNotIn("Project-Nebula's emergency port", all_trace_texts_no_dup)

        # Answering a cross-boundary question succeeds with boundary duplication and fails without
        question = "What emergency port was Project-Nebula updated to?"
        res_dup = run_single_turn_baseline(store_with_dup, question, ground_truth="8443")
        res_no_dup = run_single_turn_baseline(store_no_dup, question, ground_truth="8443")

        self.assertIsNotNone(res_dup.reward)
        self.assertIsNotNone(res_no_dup.reward)
        assert res_dup.reward is not None and res_no_dup.reward is not None
        self.assertAlmostEqual(res_dup.reward.r_f1, 1.0, places=5)
        self.assertEqual(res_no_dup.reward.r_f1, 0.0)

    def test_token_budget_chunking_and_episode_clustering(self) -> None:
        """Verify token-budget segmentation and cross-chunk M_episode clustering above rho."""
        turns = _build_12_turn_coref_dialogue()
        token_store = HierarchicalMemoryStore.from_dialogue(
            turns=turns,
            chunk_budget=26,
            budget_mode="tokens",
            duplicate_boundary=True,
            episode_similarity_threshold=0.28,
        )
        self.assertGreaterEqual(len(token_store.chunks), 4)
        for idx in range(1, len(token_store.chunks)):
            self.assertEqual(
                token_store.chunks[idx].utterances[0].turn_id,
                token_store.chunks[idx - 1].utterances[-1].turn_id,
            )

        #Sink-Omega spans chunk boundaries -> verify M_episode clusters cross-chunk traces
        self.assertGreaterEqual(len(token_store.episodes), 1)
        for ep in token_store.episodes:
            self.assertGreaterEqual(len(ep.chunk_ids), 2)
            self.assertGreaterEqual(ep.mean_similarity, 0.28)
            for tid in ep.trace_ids:
                self.assertIn(token_store.trace_by_id[tid].chunk_id, ep.chunk_ids)

    def test_redundancy_penalty_deducts_lambda2_per_empty_delta_search(self) -> None:
        """2. Issue duplicate <search> queries yielding Delta_t = empty and verify lambda_2 deduction."""
        turns = _build_12_turn_coref_dialogue()
        store = HierarchicalMemoryStore.from_dialogue(turns=turns, chunk_budget=4)
        reward_cfg = RewardConfig(lambda_1=0.45, lambda_2=0.20, lambda_3=0.30)

        # Clean trajectory: 1 unique <search>, <memory>, <answer>
        env_clean = ForagingEnvironment(memory_store=store, max_turns=8)
        env_clean.reset("What cloud region operates Service-Alpha?")
        s1 = env_clean.step('<search tier="trace">Service-Alpha cloud region</search>')
        self.assertGreater(len(s1.new_evidence_ids), 0)
        env_clean.step(ForagingAction(kind=ACTION_MEMORY))
        env_clean.step("<answer>us-east-9</answer>")
        clean_res = env_clean.build_result(ground_truth="us-east-9", reward_config=reward_cfg)

        # Redundant trajectory: 1 unique <search> followed by 2 duplicate <search> steps (Delta_2=Delta_3=empty)
        env_dup = ForagingEnvironment(memory_store=store, max_turns=8)
        env_dup.reset("What cloud region operates Service-Alpha?")
        first_step = env_dup.step('<search tier="trace">Service-Alpha cloud region</search>')
        dup_step_1 = env_dup.step('<search tier="trace">Service-Alpha cloud region</search>')
        dup_step_2 = env_dup.step('<search tier="trace">Service-Alpha cloud region</search>')
        self.assertGreater(len(first_step.new_evidence_ids), 0)
        self.assertEqual(len(dup_step_1.new_evidence_ids), 0)
        self.assertEqual(len(dup_step_2.new_evidence_ids), 0)

        env_dup.step(ForagingAction(kind=ACTION_MEMORY))
        env_dup.step("<answer>us-east-9</answer>")
        dup_res = env_dup.build_result(ground_truth="us-east-9", reward_config=reward_cfg)

        assert clean_res.reward is not None and dup_res.reward is not None
        self.assertEqual(clean_res.reward.num_redundant_searches, 0)
        self.assertEqual(dup_res.reward.num_redundant_searches, 2)
        self.assertAlmostEqual(dup_res.reward.redundancy_penalty, 2.0 * reward_cfg.lambda_2, places=6)
        self.assertAlmostEqual(
            clean_res.reward.total_reward - dup_res.reward.total_reward,
            2.0 * reward_cfg.lambda_2,
            places=6,
        )

    def test_consolidation_bonus_and_abstention_penalty(self) -> None:
        """3. Verify R_F1=0 with ground-truth tokens in <memory> earns lambda_3, and n_s=0 incurs lambda_1."""
        turns = _build_12_turn_coref_dialogue()
        store = HierarchicalMemoryStore.from_dialogue(turns=turns, chunk_budget=4)
        reward_cfg = RewardConfig(lambda_1=0.40, lambda_2=0.20, lambda_3=0.35)

        # Case A: R_F1 == 0 on terminal <answer>, but ground-truth '8443' is consolidated inside <memory>
        env_mem = ForagingEnvironment(memory_store=store, max_turns=6)
        env_mem.reset("What emergency port was Project-Nebula updated to?")
        env_mem.step('<search tier="trace">Project-Nebula emergency port</search>')
        env_mem.step("<memory>Project-Nebula emergency port was updated to 8443.</memory>")
        env_mem.step("<answer>unverified</answer>")
        mem_res = env_mem.build_result(ground_truth="8443", reward_config=reward_cfg)

        assert mem_res.reward is not None
        self.assertEqual(mem_res.reward.r_f1, 0.0)
        self.assertEqual(mem_res.reward.r_mem, 1)
        self.assertAlmostEqual(mem_res.reward.consolidation_bonus, reward_cfg.lambda_3, places=6)
        self.assertAlmostEqual(mem_res.reward.total_reward, reward_cfg.lambda_3, places=6)
        self.assertGreater(mem_res.reward.total_reward, 0.0)

        # Case B: When R_F1 > 0, exact token-F1 is used instead of consolidation fallback lambda_3
        direct_breakdown = compute_trajectory_reward(
            predicted_answer="port 8443",
            ground_truth_answer="8443",
            consolidated_memories=["Project-Nebula emergency port was updated to 8443."],
            search_deltas=[{"trace_1_0"}],
            config=reward_cfg,
        )
        expected_f1 = exact_token_f1("port 8443", "8443")
        self.assertGreater(expected_f1, 0.0)
        self.assertEqual(direct_breakdown.consolidation_bonus, 0.0)
        self.assertAlmostEqual(direct_breakdown.r_ans, expected_f1, places=6)

        # Case C: Abstention (n_s == 0) incurs lambda_1 penalty
        env_abstain = ForagingEnvironment(memory_store=store, max_turns=6)
        env_abstain.reset("What emergency port was Project-Nebula updated to?")
        env_abstain.step("<answer>unknown</answer>")
        abstain_res = env_abstain.build_result(ground_truth="8443", reward_config=reward_cfg)

        assert abstain_res.reward is not None
        self.assertEqual(abstain_res.num_searches, 0)
        self.assertAlmostEqual(abstain_res.reward.abstention_penalty, reward_cfg.lambda_1, places=6)
        self.assertAlmostEqual(abstain_res.reward.total_reward, -reward_cfg.lambda_1, places=6)

    def test_multihop_foraging_benchmark_adaptive_depth_and_f1_gain(self) -> None:
        """4. Train GRPO policy on 1/2/3-hop benchmark; verify adaptive search depth and F1 > single-turn."""
        dataset = build_multihop_benchmark(chunk_budget=4, episode_similarity_threshold=0.30)
        reward_cfg = RewardConfig(lambda_1=0.40, lambda_2=0.20, lambda_3=0.30)

        single_turn = evaluate_policy(
            memory_store=dataset.memory_store,
            queries=dataset.eval_queries,
            reward_config=reward_cfg,
            single_turn_baseline=True,
            label="single-turn",
        )

        untrained = evaluate_policy(
            memory_store=dataset.memory_store,
            queries=dataset.eval_queries,
            policy=ActionPolicy(),
            reward_config=reward_cfg,
            greedy=False,
            seed=42,
            label="untrained",
        )

        trainer = GRPOTrainer(
            memory_store=dataset.memory_store,
            reward_config=reward_cfg,
            grpo_config=GRPOConfig(group_size=12, iterations=28, seed=42),
        )
        trained_policy, history = trainer.train(dataset.train_queries)
        self.assertGreater(history[-1].mean_reward, history[0].mean_reward)

        trained_eval = evaluate_policy(
            memory_store=dataset.memory_store,
            queries=dataset.eval_queries,
            policy=trained_policy,
            reward_config=reward_cfg,
            greedy=True,
            seed=42,
            label="trained",
        )

        # Trained adaptive policy must take more searches on 3-hop queries than 1-hop queries
        searches_1hop = trained_eval.by_hop[1].mean_searches
        searches_2hop = trained_eval.by_hop[2].mean_searches
        searches_3hop = trained_eval.by_hop[3].mean_searches

        self.assertGreater(searches_3hop, searches_1hop)
        self.assertGreaterEqual(searches_2hop, searches_1hop)
        self.assertGreaterEqual(searches_3hop, searches_2hop)

        # Trained adaptive policy must outperform fixed single-turn retrieval and untrained policy
        self.assertGreater(trained_eval.overall_f1, single_turn.overall_f1)
        self.assertGreater(trained_eval.overall_f1, untrained.overall_f1)
        self.assertGreater(trained_eval.by_hop[2].mean_f1, single_turn.by_hop[2].mean_f1)
        self.assertGreater(trained_eval.by_hop[3].mean_f1, single_turn.by_hop[3].mean_f1)
        self.assertGreaterEqual(trained_eval.overall_f1, 0.90)

    def test_structured_action_tag_roundtrip_and_consolidation_indicator(self) -> None:
        """Verify XML-tag serialization/parsing and multi-token consolidation indicator R_Mem."""
        s_act = ForagingAction(kind=ACTION_SEARCH, content="Vault-Quartz cipher", tier="episode", top_k=4)
        parsed_s = ForagingAction.from_tag(s_act.to_tag())
        self.assertEqual(parsed_s.kind, ACTION_SEARCH)
        self.assertEqual(parsed_s.tier, "episode")
        self.assertEqual(parsed_s.top_k, 4)
        self.assertEqual(parsed_s.content, "Vault-Quartz cipher")

        m_act = ForagingAction.from_tag("<memory>Vault-Quartz enforces Salsa20-Poly1305.</memory>")
        self.assertEqual(m_act.kind, ACTION_MEMORY)
        self.assertEqual(
            consolidation_indicator([m_act.content], "Salsa20-Poly1305"),
            1,
        )
        self.assertEqual(
            consolidation_indicator([m_act.content], "AES-256-GCM"),
            0,
        )

        a_act = ForagingAction.from_tag("<answer>Salsa20-Poly1305</answer>")
        self.assertEqual(a_act.kind, ACTION_ANSWER)
        self.assertEqual(a_act.content, "Salsa20-Poly1305")

    def test_llm_adapter_live_transport_and_graceful_fallback(self) -> None:
        """Verify stdlib urllib adapter payloads and fallback when network calls fail."""
        fake_openai_body = json.dumps(
            {"choices": [{"message": {"content": "ap-east-5"}}]}
        ).encode("utf-8")

        class _FakeResponse(io.BytesIO):
            def __enter__(self) -> "_FakeResponse":
                return self

            def __exit__(self, *args: object) -> None:
                self.close()

        with mock.patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "test-key", "OPENAI_MODEL": "gpt-4o-mini"},
            clear=False,
        ):
            adapter = LLMAdapter(use_live=True)
            self.assertTrue(adapter.active_provider.startswith("openai:"))
            with mock.patch("urllib.request.urlopen", return_value=_FakeResponse(fake_openai_body)):
                ans = adapter.synthesize_answer(
                    "What cloud region hosts Service-Vega?",
                    ["Service-Vega runs in ap-east-5."],
                )
                self.assertEqual(ans, "ap-east-5")

            # Network error gracefully falls back to deterministic local synthesis
            with mock.patch("urllib.request.urlopen", side_effect=OSError("offline")):
                fallback_ans = adapter.synthesize_answer(
                    "What cloud region hosts Service-Vega?",
                    ["We deployed Service-Vega in cloud region ap-east-5."],
                )
                self.assertEqual(fallback_ans, "ap-east-5")

    def test_cli_json_execution(self) -> None:
        """Verify runnable CLI entrypoint returns exit code 0 and valid benchmark JSON."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--iterations", "24", "--group-size", "10", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertIn("memory_tiers", payload)
        self.assertGreater(payload["memory_tiers"]["chunks"], 0)
        self.assertGreater(payload["memory_tiers"]["episodes"], 0)
        forager_stats = payload["evaluation"]["GRPO Adaptive Forager"]
        rag_stats = payload["evaluation"]["Single-Turn Fixed RAG"]
        self.assertGreater(forager_stats["overall_f1"], rag_stats["overall_f1"])


if __name__ == "__main__":
    unittest.main()
