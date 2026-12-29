---
name: 1-inspect-contract
description: Step 1. Inspect a raw robot or embodied-agent dataset, match it to the registry and existing contributions, and draft contract.json and submission.json for user confirmation.
---

# Step 1: Inspect Source and Draft the Contract

Rules: [physical-contract.md](../../docs/physical-contract.md), [collection-policy.md](../../docs/collection-policy.md), [submission.md](../../docs/submission.md).

## 1. Probe the Raw Data

- **Existing Hugging Face repos**: inspect metadata, file count, size, and commit history first via the Hugging Face Hub API or CLI before downloading large data. First check whether the source is **native agentic / RUA** (`native_agentic`) or **raw offline VLA / teleop demonstrations** (`offline_demo_converted`): ShareRUA does **not** accept raw action-only VLA exports (`cot_source: "none"` + `direct_action`) or `Custom + Adapter` wrappers around raw LeRobot/VLA repos—raw offline demonstrations must be relabeled at keyframes with grounded visual reasoning (`cot_source: "retrospective_synthetic"`, see [`skills/3-keyframe-rationale`](../3-keyframe-rationale/SKILL.md)). For eligible RUA sources, explain the ShareRUA format tiers (`Parquet Standard` recommended, `JSONL Compatible`, or `Custom + Adapter` for native RUA repos) and let the contributor choose.
- **LeRobot v2.1 / v3.0**: read `meta/info.json`, `meta/tasks.jsonl`, `meta/episodes.jsonl` (plus `modality.json` or `extras/` if present). Read row 0 and a mid-episode row of one Parquet chunk. Decode one frame per MP4 camera to get resolution and confirm timestamps.
- **Harness / agent logs** (e.g. `events.jsonl`): read `run_manifest.json`, protocol notes, and one episode's events (`episode_start`, `observation`, `policy_decision`, `environment_step`, `episode_end`).
- **HDF5 / RLDS / custom folders**: list keys, shapes, dtypes, attributes; decode one image per camera.
- Note average episode length and frequency. For high-frequency data, plan the turn granularity ([data-format.md](../../docs/data-format.md#6-turn-granularity-for-high-frequency-data)).

## 2. Match Registry and Existing Contributions

- Find the benchmark in [`portal/registry/benchmarks/`](../../../portal/registry/benchmarks/) and read its `holdout_rule`, `cameras_expected`, and reference `contract_ref`. If absent, use `custom_<name>`.
- Scan `contributions/*/submission.json` (and open PRs if `gh` is available) for the same `benchmark_id` or `slug` so you can surface lane status and any existing PR upfront.
- Decide `dataset_split` and, for real robots, `outcome_tier` with the user.

## 3. Draft and Confirm

- Draft `contract.json` from evidence, verifying frame, units, quaternion order, control mode, and gripper sign as described in [physical-contract.md](../../docs/physical-contract.md#1-never-guess-physical-semantics). When inspecting demonstrations or projected trajectories for conversion, actively look for **physically interpretable EEF observation state** (end-effector position, orientation, and gripper state in a named frame, or verified FK from raw joints when available) rather than stopping at opaque joint-only vectors. For tool-calling, code-as-policies, CLI coding agent, or harness-mediated sources, also populate `execution_paradigm` and optional `runtime_spec` (sandbox/helper API/guards) so the interface contract is self-contained.
- Draft `submission.json` per [submission.md](../../docs/submission.md#1-submissionjson), including `dataset_meta.execution_paradigm` and `dataset_meta.trace_fidelity` (`wire_exact`, `sanitized_native`, `projected_execution`, or `offline_converted`). Ask the user for contributors and the target Hugging Face repo; leave uncertain optional fields empty.
- Show the confirmation card (see [`share-concierge` Step 2](../share-concierge/SKILL.md#step-2-confirmation-card)) and wait for approval before converting.
