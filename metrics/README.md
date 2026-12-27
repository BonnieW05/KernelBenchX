# Timing protocol and baseline migration

Historical `golden_results/` files are no longer bundled. They lack input
and environment metadata and contain duplicate GPU timings. Never rename them into
a verified directory. The [GEAK replay](../data/kbx_corpus/) reports per-GPU outcomes under schema 4. Check review flags before comparing measurements.

Published reference runs in `metrics/reference_golden/{4090,5090,a100,h20,h800}`
contain 176 tasks and 2,230 input timings per GPU (schema 4). Each folder includes
`metadata.json`. Audit them offline with `python3 -B scripts/audit_golden.py metrics/reference_golden`.
For these bundled snapshots, the audit and offline analysis read the per-task SHA-256 and reported memory from `measurement_batches.csv`. The 53 reruns per GPU can differ in reported memory from the original 123 tasks. All other environment fields must match. Generated measurements must match their reference batch. Local runs still require one environment per directory.
Keep these snapshots separate from local runs in `metrics/verified/`.

From the repository root, on each GPU with the evaluation environment activated:

```bash
export PYTHONPATH="$PWD/data:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES=0 python metrics/run_missing_benchmarks.py --all
# Resume an interrupted run in the same environment
CUDA_VISIBLE_DEVICES=0 python metrics/run_missing_benchmarks.py --all --missing-only
bash scripts/run_eval.sh predictions.jsonl ./new-run 0
```

- `--all` selects 176 manifest tasks. This is also the default. Use --maintenance for four maintenance targets.
  Start with a fresh directory. Use `KERNELBENCHX_GOLDEN_RESULTS_DIR` with an absolute
  path for a different run. An explicit `--machine` or `KERNELBENCHX_GOLDEN_MACHINE`
  must match the device. The old default-machine variable is no longer used.
- Default output is `metrics/verified/<machine>/` (gitignored). Keep a separate copy
  of each run including metadata.json, task files and logs. Use one GPU model per
  evaluation. The first visible GPU selects the reference, each row checks the actual
  model, torch/CUDA build, Triton and timing protocol. CUDA build is not driver version.
- Median Triton latency, 100 ms warmup and 1000 ms repetition budget. Each row
  records index, expected count, outcome, signature and template/reference/runner hash.
  Tensor signatures compare shape, dtype and strides, not random tensor contents.
  Do not infer semantic equivalence from timing checks.
- Failed inputs remain in raw JSON. A partial run, stale template, different device,
  invalid timing, or missing reference cannot contribute a speedup. Never silently
  crop a baseline to successful inputs. If a shape is infeasible, review the task
  specification and rerun both sides on all affected devices.
- Use metrics.json from the same device and method. Only perf_ok rows count toward
  performance. This requires call and execution success, complete matched measurements
  and implementation checks. Slow complete measurements are flagged and retained.
  Retain rejected cases and report coverage. summary.json distinguishes the ratio
  of totals from the arithmetic mean. Its denominator for pass rates is submitted
  records, not necessarily the full manifest. Track generation failures separately.
- After collecting runs, run `python scripts/audit_golden.py metrics/verified`.
  Nonzero status indicates missing coverage or identical timing vectors requiring
  investigation. This is a diagnostic, not proof of data reuse. For a separate legacy
  archive, add `--archive` to compare timing vectors only.

## CPU checks and remaining GPU acceptance

Run `python -m unittest discover -s tests -v`. On hardware, generate fresh baselines,
inspect rejected inputs and run the same candidates with a fresh output directory.
Check mean and fused_relu_max_pool2d_conv2d especially. Verify intentionally mismatched
GPU selection fails. Retain logs from all devices before updating published results.

## Trial protocol

The default seed is 0. Timing uses the input index as the per-case seed.
Workers request IEEE FP32 math with `allow_tf32=False` and `TRITON_F32_DEFAULT=ieee`.
Review candidate precision choices separately.
Fusion and optimizer grids are fixed and lazily allocated on CUDA to fit 24 GiB GPUs
without host RAM spikes. Stateful / in-place operators restore initial tensor snapshots
and flush L2 cache strictly outside CUDA Event timing intervals. Do not pool historical
results with this revision (`schema=4`).
`GB/s` measures algorithmic boundary memory traffic (required inputs read + outputs written),
not un-fused PyTorch intermediate traffic or hardware counters.
Triton AST checks are heuristic. They can miss dynamic fallbacks or reject chained launchers and dictionary dispatch. They look for `@triton.jit` presence, `tl.*` primitive usage, no `torch.*` calls
inside kernels, and host-side kernel launches across all three stages.
Use `--offline-ref DIR` with `EVAL/2_efficiency.py` and the archived sibling
`perf_scripts` directory to re-analyze `schema=4` measurements on CPU.
Run `python scripts/compare_valid.py A/metrics.json B/metrics.json` for the
matched-task geometric means, medians/IQRs, and full-manifest `fast_1` / `fast_p` fractions.
The latter counts missing predictions as non-wins. Note that `data/kernelbenchx/` also contains
8 auxiliary `*_fp16` / `*_bf16` files outside the 176-task `kernelbenchx_v1.json` manifest;
manifest metrics and `compare_valid.py` filter strictly to the 176 official tasks.

## Reporting

- `input_counts.json` records the published grid lengths independently from
  measured files. Review it whenever a template changes. The reference hash
  covers reference code, timing runner, timing config and task template.
- Use `manifest_rates` (percent of all 176 tasks) for full-suite rates.
  `call_rate`, `exe_rate` and `perf_rate` use submissions as the denominator.
  `fast_1` and `fast_p` are fractions of all tasks. Per-task speedup divides
  the sum of reference times by the sum of candidate times over all cases.
- For the same predictions across GPUs, run
  `python scripts/compare_valid.py --same-predictions a/metrics.json b/metrics.json`.
  Without this flag different methods may be compared. Use only results
  from the same evaluator revision. The tool checks recorded protocol and
  software fields, but cannot recover driver versions or validate old code.
- On a compatible copy of a previous verified directory, use
  `python metrics/run_missing_benchmarks.py --missing-only` to regenerate
  missing or stale tasks. Keep original measurements separately.
