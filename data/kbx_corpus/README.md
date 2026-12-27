# GEAK five-GPU replay

> Historical replay. The recorded correctness and speedup values predate the latest reference fixes and five-GPU Golden reruns. They have not been recomputed for the current tasks.

This release replaces the 110 selected historical examples. It replays saved predictions under
the revised evaluation protocol (schema 4). The models did not receive feedback from this replay.
All tasks overlap the benchmark. The Hugging Face train split is for access only. Training on
these examples leaks test content. Treat code as untrusted.

- `all_records.jsonl` (HF `corpus_all`) contains two transitions per task, from rounds 0 to 1 and 1 to 2.
  Join to `measurements.jsonl` (HF `measurements`) on `task_id` and `transition`. Add `gpu` for a unique outcome.
  The previous single-device speedup columns now live in measurements. Use event flags in place of the old kind field.
- Each pair contains before/after prediction code, its UTF-8 SHA-256 and the actual evaluated source including any entry adapter.
  Of 352 pairs, 102 have identical text, one has the same parsed syntax tree despite text differences,
  and 249 have changed syntax trees (`code_changed`). This does not establish changed semantics.
- Five devices (4090, 5090, a100, h800, h20) give 1,760 outcomes. The middle round appears twice.
  Deduplicate by task, round and GPU for per-round statistics. Never count devices as separate generations.
  Stage flags record harness outcomes. False includes skipped downstream stages. Missing timings are null.
- Speedup is the sum of matching PyTorch input times divided by the sum of candidate times on that GPU.
  `relative_speed` is after divided by before, available only for two complete measurements.
  The measurement rows retain raw outcomes even when excluded from event subsets.
- `review`, `eligible_edit` and event labels describe the historical replay only.
  `post_replay_reference_revised` identifies the 53 tasks whose reference files changed and whose baselines were remeasured.
  `post_replay_metadata_revised` flags differences in descriptions, inputs, examples, formulas, reference snippets or notes
  from the pre-revision snapshot, ignoring newline formatting. These flags can overlap. Filtering both out does not certify current performance.
- In the replay, `eligible_edit` required changed syntax and an empty review field. Exclusions covered changed tasks
  (SGD, bitwise_and_binomial), a PyTorch fallback (fused_fractional_max_pool2d_with_relu)
  and a side-effect contract under review (matrix_vector_dot). Host review flags are static hints.
  Mixed PyTorch/Triton implementations can occur. Screening does not certify pure Triton.
- Three JSONL views select GPU rows. correctness_transitions contains eligible edits moving from
  no execution pass (including call failure) to a pass. performance_events includes both directions
  for all eligible edits with paired timings. regressions contains execution losses or observed
  slowdowns (ratio below 1). Views overlap. A single timing difference does not establish a stable improvement or regression.
