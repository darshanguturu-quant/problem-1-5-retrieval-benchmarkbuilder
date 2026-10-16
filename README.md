# Problem 1.5: Retrieval Benchmark Builder

## Submission instructions

1. Install the **AIntropy Grader Bot** GitHub App (https://github.com/apps/aintropy-grader-bot) and grant it access to your fork, if you haven't already — we can't evaluate your submission without this.
2. Put your code under `src/`.
3. Put your write-up under `docs/` — markdown, slides, a notebook, or another format of your choosing are all fine, as long as it's committed in this repo.
4. Fill in `run.yaml` with the **exact** commands needed to set up and run your code. We run these commands exactly as written to evaluate your submission — this is the one part of the submission we read literally, not loosely: if `run.yaml` doesn't work, we can't see your code run.
5. Push to your own fork's default branch any time during your test's time limit. No pull request is needed or expected.

---

## Solution Overview: Retrieval Benchmark Builder & Transfer Evaluator

A standardized, auditable benchmarking framework that generates stratified query manifests and evaluates multimodal video retrieval performance across heterogeneous datasets.

### Architecture Highlights
- **Cross-Dataset Benchmark Generation**: Synthesizes and stratifies query manifests across heterogeneous production corpora (Dialogue/Corporate, High-Motion Dynamic, Ambient Surveillance) and VideoMME.
- **Anti-Leakage GroupKFold Splitting**: Partitions queries strictly by `video_id`, guaranteeing 0.0% split leakage between train, val, and test.
- **Standardized Ranking Metrics**: Evaluates Recall@K ($K \in \{1, 5, 10, 20\}$), Mean Reciprocal Rank (MRR), nDCG@K, Context Precision, and evidence temporal IoU (t-IoU).
- **3x3 Cross-Domain Transfer Matrix**: Benchmarks in-domain vs zero-shot cross-corpus generalization gaps.

### Repository Layout
- `src/benchmark/`: Manifest generator, GroupKFold partitioner, retrieval metrics calculator, and transfer matrix runner.
- `docs/TASK5_BENCHMARK.md`: Complete benchmark report with transfer matrices and metric scorecards.
- `specs/`: Schema specifications and evaluation protocols.
- `tests/`: Automated unit and integration test suite (7 passing tests).
- `run.yaml`: Evaluator entrypoint executed non-interactively by AIntropy Grader Bot.

### Commands & Execution
```bash
# 1. Setup
pip install -r requirements.txt

# 2. Run Solution / Build & Evaluate Benchmark
python src/main.py --help
python src/main.py build-benchmark --videomme test.jsonl --output artifacts/retrieval_benchmark.json
python src/main.py evaluate-benchmark --benchmark artifacts/retrieval_benchmark.json --output artifacts/retrieval_metrics.json

# 3. Run Automated Tests
pytest tests/ -v
```
