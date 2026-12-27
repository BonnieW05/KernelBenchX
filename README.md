# KernelBench_X

[KernelBench\_X](https://arxiv.org/abs/2605.04956) is a reproducible evaluation harness for **Triton kernel code generation**. It measures:

- **Buildability (Call)**: Can the submitted code compile and run?
- **Numerical correctness (Exe)**: Does it match a reference implementation on the supplied test cases?
- **Efficiency (Perf)**: runtime (ms), throughput (TFLOPS), memory bandwidth (GB/s), and speedup vs. a GPU-matched golden reference.
- **Others**: lightweight code quality signals (e.g., maintainability index via `radon`) are also reported.

**Paper:** https://arxiv.org/pdf/2605.04956

**Hugging Face dataset:** https://huggingface.co/datasets/BonnieWang/KernelBenchX

## Acknowledgment

KernelBench_X builds upon prior efforts in Triton kernel benchmarking, particularly [TritonBench](https://github.com/thunlp/TritonBench), while introducing:
- stricter correctness verification,
- extended task coverage (e.g., quantization, multi-precision),
- and a unified evaluation pipeline for correctness and efficiency analysis.

We thank the authors of these projects for providing foundational resources.

## Setup & Run

Run from the repository root on Linux with an NVIDIA GPU and a compatible CUDA driver. Use an isolated environment for untrusted submissions.

```bash
conda create -n kbx python=3.12 -y
conda activate kbx
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install triton==3.6.0 -r requirements.txt
export PYTHONPATH="$PWD/data:${PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0
```

Try the bundled examples on one GPU. On first use, measure the PyTorch baselines for the two example tasks:

```bash
python metrics/run_missing_benchmarks.py --tasks gelu matmul_w8a8
```

Use a fresh output directory for each run:

```bash
bash scripts/run_eval.sh examples/sources/predictions.gelu.jsonl ./out_run 0
bash scripts/run_eval_from_files.sh examples/sources/matmul_w8a8.py ./out_single 0
bash scripts/run_eval_from_files.sh examples/sources ./out_folder 0
```

The last argument lists GPU indices within `CUDA_VISIBLE_DEVICES`. For multiple GPUs of the same model, set `CUDA_VISIBLE_DEVICES=0,1` and pass `0,1`. To change the performance timeout, add `--bench-timeout SEC` before the input path.

Outputs land in `./out_run/`: `metrics.json` (per-task results), `summary.json` (aggregate pass rates and speedup), and `intermediate/` (per-stage JSONLs, perf scripts, raw logs).

## Quickstart notebook

Open [Examples.ipynb](examples/Examples.ipynb) in the same environment. If you skipped the baseline command above, set `baseline_mode = "--examples"` in the setup cell.

It demonstrates three submission formats: JSONL, Single, Directory.


## Input format

Submit one prediction per task from [the 176-task manifest](data/kernelbenchx_v1.json). The input path may be:

1. **JSONL file** — one JSON object per line. Markdown fences in `predict` are stripped automatically.
   ```jsonc
   { "predict": "<generated code>", "file": "Fusion/attention.py" }
   ```
   We recommend including `file` on every line.
   If you omit `file`, each JSONL line must instead include `instruction`, which must contain:
   `Functional Description: ` and `Wrapper Entry Information:`
   ```jsonc
   { "instruction": "Functional Description: <...>\nWrapper Entry Information: <...>", "predict": "<generated code>" }
   ```
  
2. **Single `.py` file** — the **basename** must match a task in `data/kernelbenchx/` (e.g. `attention.py`). If the file contains the dataset separator line (`#` repeated 146 times), only the content **above** that line is treated as the submission.

3. **Directory** — recursively collects `*.py` and `*.jsonl`. Each file is evaluated as in (1) or (2); every basename must map to a benchmark task.

**Kernel entry contract.** To ensure the submission is executable, define a **top-level** callable named either `kernel_function` or the target task stem (for example, `attention` for `attention.py`).


## GPU-Specific Golden Timing Baselines

Evaluation uses PyTorch timings measured on your GPU in `metrics/verified/<machine>/`. To use another directory, set `KERNELBENCHX_GOLDEN_RESULTS_DIR` before both measurement and evaluation.

```bash
# After the examples, or to resume an interrupted run on the same GPU:
python metrics/run_missing_benchmarks.py --missing-only
```

For all 176 tasks in a new, empty directory, use `--all` instead. The [bundled timings](metrics/reference_golden/) are for offline analysis. See [metrics/README.md](metrics/README.md) for details.

## Repository layout

```
KernelBench_X/
├── data/                     # task metadata + reference implementations + historical GEAK corpus
├── EVAL/                     # pipeline stages (call → exe → perf)
├── metrics/                  # golden references + perf scripts
├── scripts/                  # user-facing entrypoints
└── utils/                    # shared helpers
```

## Citation
**If you use this code or find our work valuable, please cite:**
```
@article{wang2026kernelbenchx,
  title={KernelBenchX: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels}, 
  author={Wang, Han and Zhang, Jintao and Jiang, Kai and Wang, Haoxu and Chen, Jianfei and Zhu, Jun},
  journal={arXiv preprint arXiv:2605.04956},
  year={2026}
}
```
