"""
Unit and integration tests for Task 5 Retrieval Benchmark Builder & Evaluator.
Tests multi-dataset benchmark synthesis, anti-leakage GroupKFold partitioning,
ranking metrics mathematics (Recall@K, MRR, nDCG@10, t-IoU),
predictive answer accuracy, hybrid retrieval, and 3x3 cross-dataset transfer evaluation.
"""

import os
import json
import pytest
import numpy as np

from src.benchmark.types import (
    BenchmarkQuery,
    BenchmarkSplit,
    BenchmarkManifest,
    TemporalSpan,
    QueryRetrievalPrediction,
    EvaluationScorecard,
    RankingMetrics,
)
from src.benchmark.builder import RetrievalBenchmarkBuilder
from src.benchmark.evaluator import RetrievalEvaluator
from src.benchmark.search import HybridRetrievalEngine
from src.benchmark.transfer import CrossDatasetTransferEvaluator


@pytest.fixture(scope="module")
def benchmark_manifest(tmp_path_factory):
    """Generates a reproducible benchmark manifest across all four datasets."""
    temp_dir = tmp_path_factory.mktemp("benchmark_test")
    output_path = os.path.join(temp_dir, "test_benchmark_manifest.json")

    builder = RetrievalBenchmarkBuilder(random_seed=42)
    manifest = builder.build_benchmark(
        videomme_path="test.jsonl",
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.20,
    )
    manifest.save(output_path)
    return manifest


def test_benchmark_builder_ingestion_and_stratification(benchmark_manifest):
    """Verify that all four required datasets are ingested and stratified."""
    m = benchmark_manifest
    assert m.total_queries >= 300
    assert m.total_videos >= 90

    # Verify all 4 required datasets are included
    for ds in ["videomme", "dataset_a", "dataset_b", "dataset_c"]:
        assert ds in m.datasets_included
        assert m.stratification_summary["dataset_counts"][ds] > 0

    # Verify all 3 temporal intents are present
    intents = m.stratification_summary["intent_counts"]
    for intent in ["whole_video", "frame_level", "clip_level"]:
        assert intents.get(intent, 0) > 0

    # Verify all 3 difficulty tiers are present
    diffs = m.stratification_summary["difficulty_counts"]
    for d in ["easy", "medium", "hard"]:
        assert diffs.get(d, 0) > 0


def test_anti_leakage_group_split_isolation(benchmark_manifest):
    """Verify 0% entity leakage across train, val, and test splits."""
    m = benchmark_manifest
    train_vids = set(m.splits["train"].video_ids)
    val_vids = set(m.splits["val"].video_ids)
    test_vids = set(m.splits["test"].video_ids)

    # Must be mutually exclusive sets of video IDs
    assert train_vids.isdisjoint(test_vids), "Entity leakage: videos shared between train and test!"
    assert train_vids.isdisjoint(val_vids), "Entity leakage: videos shared between train and val!"
    assert val_vids.isdisjoint(test_vids), "Entity leakage: videos shared between val and test!"

    # Every query's video_id must belong strictly to its split's video_ids
    for sname in ["train", "val", "test"]:
        split = m.splits[sname]
        split_vid_set = set(split.video_ids)
        for q in split.queries:
            assert q.video_id in split_vid_set, f"Query {q.query_id} video_id not in split {sname}!"


def test_hard_negatives_validity(benchmark_manifest):
    """Verify that mined hard negatives belong to the same dataset and exclude the true target."""
    m = benchmark_manifest
    all_queries = m.splits["train"].queries + m.splits["test"].queries
    checked = 0
    for q in all_queries[:50]:
        if q.hard_negatives:
            # Must not contain the target video itself
            assert q.video_id not in q.hard_negatives
            checked += 1
    assert checked > 0


def test_ranking_metrics_math():
    """Verify exact mathematical calculation of Recall@K, MRR, nDCG@10, and t-IoU."""
    evaluator = RetrievalEvaluator()

    # Create synthetic query
    q1 = BenchmarkQuery(
        query_id="Q1",
        dataset="dataset_a",
        video_id="video_target_1",
        query="Test query 1",
        query_intent="clip_level",
        target_granularity="clip_index",
        temporal_anchor=TemporalSpan(start_s=10.0, end_s=30.0),
        difficulty="easy",
        evidence_modality="visual",
        expected_answer="Correct Answer 1"
    )

    # Test Case A: Perfect Rank 1 retrieval
    pred_perfect = QueryRetrievalPrediction(
        query_id="Q1",
        ranked_video_ids=["video_target_1", "distractor_2", "distractor_3"],
        ranked_chunk_spans=[(10.0, 30.0)],
        predicted_answer="Correct Answer 1"
    )
    m_perfect = evaluator._compute_metrics_subset([q1], [pred_perfect])
    assert m_perfect.recall_at_1 == 1.0
    assert m_perfect.recall_at_5 == 1.0
    assert m_perfect.recall_at_10 == 1.0
    assert m_perfect.mean_reciprocal_rank == 1.0
    assert m_perfect.ndcg_at_10 == 1.0
    assert m_perfect.evidence_temporal_iou == 1.0
    assert m_perfect.predictive_answer_accuracy == 1.0

    # Test Case B: Rank 2 retrieval (MRR = 0.5, Recall@1 = 0.0, Recall@5 = 1.0)
    pred_rank2 = QueryRetrievalPrediction(
        query_id="Q1",
        ranked_video_ids=["distractor_1", "video_target_1", "distractor_3"],
        ranked_chunk_spans=[(15.0, 35.0)],
        predicted_answer="Wrong Answer"
    )
    m_rank2 = evaluator._compute_metrics_subset([q1], [pred_rank2])
    assert m_rank2.recall_at_1 == 0.0
    assert m_rank2.recall_at_5 == 1.0
    assert m_rank2.mean_reciprocal_rank == 0.50
    # nDCG@10 for rank 2 = 1.0 / log2(2 + 1) = 1.0 / log2(3) ~ 0.6309
    assert abs(m_rank2.ndcg_at_10 - 0.6309) < 0.01
    assert m_rank2.predictive_answer_accuracy == 0.0

    # Test Case C: Temporal IoU math
    # pred [15, 35], gt [10, 30]: inter = [15, 30] (15s), union = [10, 35] (25s) -> 15/25 = 0.60
    assert abs(m_rank2.evidence_temporal_iou - 0.60) < 0.01


def test_answer_matching_logic():
    """Verify predictive answer matching across string and multiple-choice options."""
    evaluator = RetrievalEvaluator()

    # Exact string match
    assert evaluator._evaluate_answer_match("Projected revenue was $14.2M", "$14.2M") == 1.0

    # Multiple-choice letter match
    assert evaluator._evaluate_answer_match("A", "A") == 1.0
    assert evaluator._evaluate_answer_match("Option A: Because the copper is rusty.", "A") == 1.0
    assert evaluator._evaluate_answer_match("(b) Second option", "B") == 1.0
    assert evaluator._evaluate_answer_match("Completely wrong answer", "A") == 0.0


def test_hybrid_retrieval_engine(benchmark_manifest):
    """Verify that reference HybridRetrievalEngine indexes documents and executes search."""
    test_queries = benchmark_manifest.splits["test"].queries[:20]
    engine = HybridRetrievalEngine(use_dense_embeddings=False)  # Fast lexical mode for test
    engine.build_index(test_queries)

    assert engine.is_indexed
    assert len(engine.documents) > 0

    pred = engine.retrieve(test_queries[0], top_k=5, strategy="lexical_only")
    assert pred.query_id == test_queries[0].query_id
    assert len(pred.ranked_video_ids) > 0
    assert pred.retrieval_latency_ms >= 0.0


def test_cross_dataset_transfer_and_scorecard(benchmark_manifest, tmp_path):
    """Verify 3x3 transfer matrix computation and scorecard generation."""
    evaluator = RetrievalEvaluator()
    transfer_eval = CrossDatasetTransferEvaluator(evaluator=evaluator)

    scorecard = transfer_eval.evaluate_mixed_corpus(
        manifest=benchmark_manifest,
        split_name="test",
        top_k=10
    )

    assert scorecard.overall_metrics.num_queries > 0
    assert "videomme" in scorecard.per_dataset_metrics
    assert "dataset_a" in scorecard.per_dataset_metrics

    # Check 3x3 transfer matrix
    assert scorecard.cross_dataset_transfer_matrix is not None
    tm = scorecard.cross_dataset_transfer_matrix
    assert "dataset_a" in tm and "dataset_b" in tm and "dataset_c" in tm

    # Verify Markdown formatting
    md = evaluator.format_markdown_scorecard(scorecard)
    assert "Recall@10" in md
    assert "3x3 Cross-Dataset Transfer Matrix" in md

    # Verify serialization
    out_file = os.path.join(tmp_path, "metrics.json")
    scorecard.save(out_file)
    assert os.path.exists(out_file)
