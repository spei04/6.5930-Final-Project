# 6.5930 Project — Quantifying RAG Workloads on SDRAMs Using AccelForge

Benchmarks energy and latency of DRAM memory traffic across a RAG inference pipeline, comparing LPDDR4, LPDDR5X, and LPDDR6 using AccelForge.

---

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e hwcomponents/
pip install -e hwcomponents-cacti-main/
pip install -e accelforge/
pip install -r requirements.txt
```

## Experiments

All scripts are run from the project root with the virtual environment active.

### Experiment 1 — AccelForge RAG Baseline

Models the sequential RAG pipeline (MIPS search → HDD retrieval → Prefill → Decode) with an unfused AccelForge mapping across LPDDR4, LPDDR5X, and LPDDR6. Reports per-stage DRAM, SRAM, and MAC energy breakdown.

```bash
python RAG/rag_accelforge.py
```

### Experiment 2 — Pipeline Topology Comparison

Evaluates four RAG pipeline architectures (Sequential, Conditional, Branching, Loop) using AccelForge across all three DRAM generations.

```bash
python RAG/experiment2_accelforge/flash_rag_accelforge.py
```

### Experiment 3 — FlashAttention Fusion

Compares unfused vs. fused (FlashAttention-style) attention mappings. The fused mapping keeps the intermediate attention matrix on-chip, eliminating its DRAM round-trip.

```bash
python RAG/rag_flash_attention.py
```
