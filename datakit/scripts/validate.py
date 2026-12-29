"""Deterministic validator for ShareRUA RUA trajectory data (role/boundary rules mirror the reference StarRUA AgenticRolloutDataset)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import statistics
import struct
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
DATA_ORIGIN_VALUES = (
    "evaluation_rollout",
    "rl_rollout",
    "teleop_demo",
    "scripted_demo",
    "public_dataset_conversion",
    "other",
)
SUCCESS_FILTER_VALUES = (
    "success_only",
    "goal_directed_partial",
    "includes_failures",
    "recovery_branches",
    "unfiltered",
)
OUTCOME_TIER_VALUES = (
    "success_complete",
    "goal_directed_partial",
    "split_by_episode_meta",
)
EPISODE_OUTCOME_TIERS = (
    "success_complete",
    "goal_directed_partial",
)
DATASET_SPLIT_VALUES = (
    "train",
    "eval",
    "split_by_episode_meta",
)
EPISODE_SPLITS = (
    "train",
    "eval",
)
CONTRIBUTION_TYPE_VALUES = (
    "new_dataset",
    "public_dataset_conversion",
    "keyframe_rationale_augmentation",
    "replacement_dataset",
)
QUALITY_ISSUE_VALUES = (
    "physical_contract_errors",
    "cot_leakage",
    "holdout_contamination",
    "wrong_action_units",
    "fabricated_rationales",
    "low_coverage",
    "other",
)
COT_PATTERN_VALUES = (
    "none_direct_action",
    "stepwise_visual_cot",
    "keyframe_rationale",
    "error_recovery_branch",
    "code_execution_trace",
    "tool_use_trace",
    "subtask_plan_cot",
    "other",
)
EXECUTION_PARADIGM_VALUES = (
    "direct_action",
    "tool_calling",
    "code_as_policy",
    "cli_coding_agent",
    "hierarchical_harness",
    "hybrid",
)
TRACE_FIDELITY_VALUES = (
    "wire_exact",
    "sanitized_native",
    "projected_execution",
    "offline_converted",
)
ENVIRONMENT_DOMAIN_VALUES = (
    "real_world",
    "simulation",
    "mixed",
)
HOST_PATH_LEAK_RE = re.compile(
    r"(?:/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/|/root/[A-Za-z0-9._-]+/|C:\\Users\\[A-Za-z0-9._-]+\\"
    r"|/data/[A-Za-z0-9._-]+/(?:episodes|workspace|runs|datasets)/|/mnt/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/"
    r"|(?:^|[\s\"'(=/])\.(?:codex|claude|agents)/)"
)
LOOSE_FRAMES_WARN_THRESHOLD = 20_000
LEGACY_OFFLINE_DIRECT_ACTION_SLUGS = frozenset(
    {
        "metaworld-mt50-sawyer-chunks",
        "robodojo-cross-embodiment-franka-demos",
        "robodojo-failure-recovery-demos",
        "robodojo-fluid-granular-manipulation-demos",
        "rua-scope-robodojo-fast-rua",
    }
)
PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\b", re.IGNORECASE)
JSON_OBJ_SNIPPET_RE = re.compile(r'\{[^{}]*"[^"]+"\s*:[^{}]*\}')
EEF_STATE_HINTS = (
    "eef",
    "ee_",
    "end_effector",
    "end-effector",
    "tcp",
    "pose",
    "pos_m",
    "pos_cm",
    "xyz",
    "quat",
    "rpy",
    "euler",
    "rot6d",
    "left_arm",
    "right_arm",
    "hand_pos",
    "wrist_pos",
)


def contract_has_eef_state(contract: dict[str, Any]) -> bool:
    """Return True if contract.json state_spec declares physically interpretable EEF state fields."""
    state_spec = contract.get("state_spec")
    if not isinstance(state_spec, dict):
        return False
    fields = state_spec.get("fields")
    if not isinstance(fields, list):
        return False
    for f in fields:
        if not isinstance(f, dict):
            continue
        haystack = f"{f.get('name', '')} {f.get('description', '')}".lower()
        if any(hint in haystack for hint in EEF_STATE_HINTS):
            return True
    return False
DEFAULT_MAX_EPISODES_PER_LAYOUT = 10
TURN_HIST_BUCKETS = ("1", "2-5", "6-10", "11-20", "21-50", "51+")


def _turn_bucket(turns: int) -> str:
    if turns <= 1:
        return "1"
    if turns <= 5:
        return "2-5"
    if turns <= 10:
        return "6-10"
    if turns <= 20:
        return "11-20"
    if turns <= 50:
        return "21-50"
    return "51+"
LEAKAGE_PATTERNS = (
    re.compile(r"<think>", re.IGNORECASE),
    re.compile(r'"ground_truth_action"\s*:', re.IGNORECASE),
    re.compile(r'"gt_action"\s*:', re.IGNORECASE),
    re.compile(r'"future_success"\s*:', re.IGNORECASE),
)
ASSISTANT_ENV_LEAKAGE_PATTERNS = (
    re.compile(r'"env_feedback"\s*:', re.IGNORECASE),
    re.compile(r'"action_success"\s*:', re.IGNORECASE),
    re.compile(r'"img_path"\s*:', re.IGNORECASE),
    re.compile(r'"observation_path"\s*:', re.IGNORECASE),
)
LIBERO_HOLDOUT_MARKERS = ("libero_10", "libero-10", "libero_long", "libero-long")
PLACEHOLDER_RE = re.compile(
    r"(?:^|\b)(?:todo(?:_[a-z0-9]+)?|your[-_](?:hf[-_])?org|your[-_]name|my[-_]hf[-_]org|example[-_]org)(?:\b|$)|<[^>]+>",
    re.IGNORECASE,
)
HIGH_TURN_WARN_THRESHOLD = 50
HIGH_IMAGE_WARN_THRESHOLD = 100


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image_bytes(data: bytes, label: str = "<bytes>") -> tuple[int, int, str]:
    """Decode and verify raw image bytes, returning (width, height, format)."""
    try:
        from PIL import Image

        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or Path(label).suffix.lstrip(".")).upper()
            width, height = img.size
            img.load()
            return width, height, fmt
    except ImportError:
        if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
            width, height = struct.unpack(">II", data[16:24])
            return int(width), int(height), "PNG"
        if data.startswith(b"\xff\xd8"):
            i = 2
            while i < len(data) - 9:
                if data[i] != 0xFF:
                    i += 1
                    continue
                marker = data[i + 1]
                if marker in {0xC0, 0xC1, 0xC2}:
                    height, width = struct.unpack(">HH", data[i + 5 : i + 9])
                    return int(width), int(height), "JPEG"
                if marker in {0xD8, 0xD9}:
                    i += 2
                else:
                    seg_len = struct.unpack(">H", data[i + 2 : i + 4])[0]
                    i += 2 + seg_len
        raise ValueError(f"Cannot decode image header without Pillow: {label}")


def inspect_image(path: Path) -> tuple[int, int, str]:
    """Decode and verify an image file, returning (width, height, format)."""
    return inspect_image_bytes(path.read_bytes(), str(path))


def split_assistant_content(content: str) -> tuple[str | None, str]:
    """Extract (<think> rationale, action payload) from an assistant turn."""
    match = THINK_RE.search(content)
    if not match:
        return None, content.strip()
    rationale = match.group(1).strip()
    remainder = (content[: match.start()] + content[match.end() :]).strip()
    return rationale, remainder


JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```$", re.DOTALL | re.IGNORECASE)


def parse_action_json(action_body: str) -> Any | None:
    """Parse raw JSON or a ```json ... ``` fenced block from an assistant action payload."""
    body = action_body.strip()
    if not body:
        return None
    m = JSON_FENCE_RE.match(body)
    if m:
        body = m.group(1).strip()
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        return None


def resolve_environment_domain(
    submission: dict[str, Any],
    benchmark_source_suite: str | None = None,
) -> str:
    """Resolve canonical environment domain ('real_world', 'simulation', or 'mixed')."""
    explicit = str(submission.get("environment_domain") or "").strip().lower()
    if explicit in ENVIRONMENT_DOMAIN_VALUES:
        return explicit
    suite_norm = str(benchmark_source_suite or "").strip().lower()
    if suite_norm == "realworld":
        return "real_world"
    if suite_norm == "simulation":
        return "simulation"
    bid = str(submission.get("benchmark_id") or "").strip().lower()
    if bid.startswith("real_") or bid.startswith("custom_real_"):
        return "real_world"
    dmeta = submission.get("dataset_meta") if isinstance(submission.get("dataset_meta"), dict) else {}
    env_txt = str(dmeta.get("environment") or "").strip().lower()
    if env_txt in {"real", "real_world", "real-world", "realworld", "physical"} or env_txt.startswith(
        ("real ", "real_", "real-", "physical ")
    ):
        return "real_world"
    return "simulation"


def classify_action_space_kind(contract: dict[str, Any]) -> str:
    """Classify contract action_spec into 'tool_code', 'discrete', or 'continuous'."""
    action_spec = contract.get("action_spec")
    if not isinstance(action_spec, dict):
        return "continuous"
    control_mode = str(action_spec.get("control_mode") or "").strip().lower()
    fields = action_spec.get("fields") if isinstance(action_spec.get("fields"), list) else []
    tool_hints = ("tool", "code", "python", "claude", "robot_client", "command", "skill", "string")
    discrete_hints = ("discrete", "enum", "action_id", "plan")

    if any(h in control_mode for h in tool_hints):
        return "tool_code"
    if fields and all(
        any(h in f"{f.get('unit', '')} {f.get('name', '')}".lower() for h in tool_hints)
        for f in fields
        if isinstance(f, dict)
    ):
        return "tool_code"
    if any(h in control_mode for h in discrete_hints):
        return "discrete"
    if fields and all(
        any(h in f"{f.get('unit', '')} {f.get('name', '')}".lower() for h in discrete_hints)
        for f in fields
        if isinstance(f, dict)
    ):
        return "discrete"
    return "continuous"


def compute_action_dim(contract: dict[str, Any]) -> int:
    """Compute total action DoF from contract.json action_spec.fields shapes."""
    action_spec = contract.get("action_spec")
    if not isinstance(action_spec, dict):
        return 0
    fields = action_spec.get("fields")
    if not isinstance(fields, list) or not fields:
        return 0
    total = 0
    for field in fields:
        if not isinstance(field, dict):
            continue
        shape = field.get("shape")
        if isinstance(shape, list) and shape and all(isinstance(d, int) and d > 0 for d in shape):
            prod = 1
            for d in shape:
                prod *= d
            total += prod
        else:
            total += 1
    return total


def validate_contract(contract: dict[str, Any], errors: list[str], warnings: list[str]) -> list[str]:
    if contract.get("schema_version") != "sharerua.contract.v1":
        errors.append("contract.json: schema_version must be 'sharerua.contract.v1'")
    if not isinstance(contract.get("embodiment"), str) or not contract["embodiment"].strip():
        errors.append("contract.json: non-empty string 'embodiment' is required")
    cameras = contract.get("cameras")
    camera_ids: list[str] = []
    if not isinstance(cameras, list) or not cameras:
        errors.append("contract.json: 'cameras' must be a non-empty list")
    else:
        for idx, cam in enumerate(cameras):
            if not isinstance(cam, dict) or not cam.get("id") or not cam.get("role"):
                errors.append(f"contract.json: cameras[{idx}] requires 'id' and 'role'")
            else:
                camera_ids.append(str(cam["id"]))
    for key in ("state_spec", "action_spec"):
        section = contract.get(key)
        if not isinstance(section, dict):
            errors.append(f"contract.json: missing object '{key}'")
            continue
        if not section.get("coordinate_frame"):
            errors.append(f"contract.json: {key}.coordinate_frame is required")
        if not isinstance(section.get("fields"), list) or not section["fields"]:
            warnings.append(f"contract.json: {key}.fields is empty; named fields are strongly recommended")
    if isinstance(contract.get("action_spec"), dict) and not contract["action_spec"].get("control_mode"):
        errors.append("contract.json: action_spec.control_mode is required")
    exec_paradigm = contract.get("execution_paradigm")
    if exec_paradigm is not None and exec_paradigm not in EXECUTION_PARADIGM_VALUES:
        errors.append(
            f"contract.json: execution_paradigm must be one of {', '.join(EXECUTION_PARADIGM_VALUES)}"
        )
    runtime_spec = contract.get("runtime_spec")
    if runtime_spec is not None and not isinstance(runtime_spec, dict):
        errors.append("contract.json: runtime_spec must be a JSON object")
    return camera_ids


def validate_submission(
    submission: dict[str, Any],
    errors: list[str],
    warnings: list[str],
    contract: dict[str, Any] | None = None,
) -> None:
    if submission.get("schema_version") != "sharerua.submission.v1":
        errors.append("submission.json: schema_version must be 'sharerua.submission.v1'")
    slug = submission.get("slug", "")
    if not isinstance(slug, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{2,63}", slug):
        errors.append("submission.json: 'slug' must match ^[a-z0-9][a-z0-9_-]{2,63}$")
    for field in ("title", "benchmark_id", "hf_dataset_id", "license"):
        val = submission.get(field)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"submission.json: non-empty '{field}' is required")
        elif not submission.get("is_example", False) and PLACEHOLDER_RE.search(val):
            errors.append(
                f"submission.json: '{field}' appears to contain an unfinished placeholder ({val!r}); fill in real metadata before validating"
            )
    hf_id = submission.get("hf_dataset_id", "")
    if isinstance(hf_id, str) and hf_id.strip() and not submission.get("is_example", False):
        if not hf_preview_filename(hf_id):
            errors.append(
                f"submission.json: 'hf_dataset_id' must be a valid '<org-or-user>/<dataset-name>' repo ID (got {hf_id!r})"
            )
    hf_rev = submission.get("hf_revision")
    if hf_rev is not None:
        if not isinstance(hf_rev, str) or not re.fullmatch(r"([0-9a-f]{40}|main)", hf_rev.strip()):
            errors.append(
                f"submission.json: 'hf_revision' must be a 40-char lowercase Hugging Face commit SHA or 'main' (got {hf_rev!r})"
            )
    init_eps = submission.get("initial_episodes")
    if init_eps is not None and (isinstance(init_eps, bool) or not isinstance(init_eps, int) or init_eps < 0):
        errors.append("submission.json: 'initial_episodes' must be a non-negative integer when provided")
    env_domain = submission.get("environment_domain")
    if env_domain is not None and env_domain not in ENVIRONMENT_DOMAIN_VALUES:
        errors.append(
            f"submission.json: environment_domain must be one of {', '.join(ENVIRONMENT_DOMAIN_VALUES)}"
        )
    if submission.get("source_track") not in {"native_agentic", "offline_demo_converted"}:
        errors.append("submission.json: source_track must be 'native_agentic' or 'offline_demo_converted'")
    if submission.get("cot_source") not in {"native", "retrospective_synthetic", "none"}:
        errors.append("submission.json: cot_source must be 'native', 'retrospective_synthetic', or 'none'")
    if not submission.get("is_example", False) and str(submission.get("slug") or "") not in LEGACY_OFFLINE_DIRECT_ACTION_SLUGS:
        _sub_dmeta = submission.get("dataset_meta") if isinstance(submission.get("dataset_meta"), dict) else {}
        _contract_obj = contract if isinstance(contract, dict) else {}
        _exec_paradigm = str(_sub_dmeta.get("execution_paradigm") or _contract_obj.get("execution_paradigm") or "direct_action").strip()
        if (
            submission.get("source_track") == "offline_demo_converted"
            and submission.get("cot_source") == "none"
            and _exec_paradigm in {"", "direct_action"}
        ):
            errors.append(
                "submission.json: ShareRUA collects multi-turn Robot-Use Agent (RUA) trajectories, not raw action-only VLA/teleop demos. "
                "Offline demonstrations (source_track='offline_demo_converted') must include keyframe relabeling with grounded visual reasoning "
                "(cot_source='retrospective_synthetic', see datakit/skills/3-keyframe-rationale/SKILL.md), or come from native closed-loop agentic rollouts (source_track='native_agentic')."
            )
    contributors = submission.get("contributors")
    if not isinstance(contributors, list) or not contributors or not all(
        isinstance(c, dict) and c.get("name") for c in contributors
    ):
        errors.append("submission.json: 'contributors' must list at least one object with 'name'")
    elif not submission.get("is_example", False):
        for idx, person in enumerate(contributors):
            cname = str(person.get("name", ""))
            if PLACEHOLDER_RE.search(cname):
                errors.append(
                    f"submission.json: contributors[{idx}].name contains an unfinished placeholder ({cname!r})"
                )
    if submission.get("holdout_verified") is not True:
        errors.append("submission.json: 'holdout_verified' must be true after verifying train/eval split separation")
    dataset_split = submission.get("dataset_split")
    if dataset_split is not None and dataset_split not in DATASET_SPLIT_VALUES:
        errors.append(
            f"submission.json: dataset_split must be one of {', '.join(DATASET_SPLIT_VALUES)}"
        )
    if dataset_split == "eval" and submission.get("training_eligible", True):
        errors.append(
            "submission.json: dataset_split='eval' must set training_eligible=false so eval trajectories stay separated from train"
        )
    if submission.get("benchmark_id") == "libero_plus" and submission.get("training_eligible", True):
        errors.append(
            "submission.json: libero_plus trajectories are welcome in the eval split; set dataset_split='eval' and training_eligible=false to keep them separated from train"
        )
    if not submission.get("holdout_statement"):
        warnings.append("submission.json: adding a clear 'holdout_statement' helps PR reviewers verify split hygiene")

    ctype = submission.get("contribution_type", "new_dataset")
    if ctype not in CONTRIBUTION_TYPE_VALUES:
        errors.append(f"submission.json: contribution_type must be one of {', '.join(CONTRIBUTION_TYPE_VALUES)}")
    if ctype == "replacement_dataset":
        sup = submission.get("supersedes")
        if not isinstance(sup, dict):
            errors.append(
                "submission.json: contribution_type 'replacement_dataset' requires a 'supersedes' object"
            )
        else:
            for field in ("slug", "quality_issue", "reason"):
                if not isinstance(sup.get(field), str) or not sup[field].strip():
                    errors.append(f"submission.json: supersedes.{field} is required for a replacement PR")
            if sup.get("quality_issue") and sup["quality_issue"] not in QUALITY_ISSUE_VALUES:
                errors.append(f"submission.json: supersedes.quality_issue must be one of {', '.join(QUALITY_ISSUE_VALUES)}")
            if isinstance(sup.get("slug"), str) and sup["slug"] == slug:
                errors.append("submission.json: supersedes.slug must differ from this submission's own slug")
            if not sup.get("discussion_url"):
                warnings.append(
                    "submission.json: add supersedes.discussion_url so the replace/keep thread stays traceable"
                )
    elif submission.get("supersedes") is not None:
        warnings.append("submission.json: 'supersedes' is only meaningful when contribution_type is 'replacement_dataset'")

    dmeta = submission.get("dataset_meta")
    if not isinstance(dmeta, dict) or dmeta.get("data_origin") not in DATA_ORIGIN_VALUES:
        errors.append(
            f"submission.json: dataset_meta.data_origin is required (one of {', '.join(DATA_ORIGIN_VALUES)})"
        )
    else:
        sf = dmeta.get("success_filter")
        if sf is not None and sf not in SUCCESS_FILTER_VALUES:
            errors.append(
                f"submission.json: dataset_meta.success_filter must be one of {', '.join(SUCCESS_FILTER_VALUES)}"
            )
        ot = dmeta.get("outcome_tier")
        if ot is not None and ot not in OUTCOME_TIER_VALUES:
            errors.append(
                f"submission.json: dataset_meta.outcome_tier must be one of {', '.join(OUTCOME_TIER_VALUES)}"
            )
        elif not ot and resolve_environment_domain(submission) == "real_world":
            warnings.append(
                "submission.json: real-robot submissions should set dataset_meta.outcome_tier "
                "('success_complete', 'goal_directed_partial', or 'split_by_episode_meta') to strictly separate outcome tiers"
            )
        cp = dmeta.get("cot_pattern")
        if cp is not None and cp not in COT_PATTERN_VALUES:
            errors.append(
                f"submission.json: dataset_meta.cot_pattern must be one of {', '.join(COT_PATTERN_VALUES)}"
            )
        elif not cp:
            warnings.append(
                "submission.json: dataset_meta.cot_pattern is recommended so distinct CoT/method lanes get independent 10/layout quotas"
            )
        ep_paradigm = dmeta.get("execution_paradigm")
        if ep_paradigm is not None and ep_paradigm not in EXECUTION_PARADIGM_VALUES:
            errors.append(
                f"submission.json: dataset_meta.execution_paradigm must be one of {', '.join(EXECUTION_PARADIGM_VALUES)}"
            )
        tf = dmeta.get("trace_fidelity")
        if tf is not None and tf not in TRACE_FIDELITY_VALUES:
            errors.append(
                f"submission.json: dataset_meta.trace_fidelity must be one of {', '.join(TRACE_FIDELITY_VALUES)}"
            )
        dec_eps = dmeta.get("declared_total_episodes")
        if dec_eps is not None and (isinstance(dec_eps, bool) or not isinstance(dec_eps, int) or dec_eps < 1):
            errors.append(
                "submission.json: dataset_meta.declared_total_episodes must be a positive integer when provided"
            )
        for rec_field in ("policy_or_agent", "environment", "task_families"):
            val = dmeta.get(rec_field)
            if not val or (isinstance(val, str) and not val.strip()):
                warnings.append(
                    f"submission.json: dataset_meta.{rec_field} is recommended to populate the ShareRUA Data Dashboard"
                )


def hf_preview_filename(hf_dataset_id: str) -> str | None:
    """Return the preview filename for a namespaced Hugging Face dataset ID."""
    match = re.fullmatch(r"[A-Za-z0-9_.-]+/([A-Za-z0-9_.-]+)", hf_dataset_id.strip())
    return f"{match[1]}.html" if match else None


def hf_preview_download_url(hf_dataset_id: str, hf_revision: str | None = None) -> str | None:
    filename = hf_preview_filename(hf_dataset_id)
    if filename:
        rev = (hf_revision or "").strip() or "main"
        return f"https://huggingface.co/datasets/{hf_dataset_id}/resolve/{rev}/{filename}?download=true"
    return None


def _discover_parquet_files(dataset_dir: Path) -> list[Path]:
    """Find Parquet shards under data/ (recursively) or multi-config subdirectories."""
    data_sub = dataset_dir / "data"
    if data_sub.is_dir():
        in_data = sorted(
            p for p in data_sub.rglob("*.parquet")
            if p.is_file() and not any(part.startswith(".") for part in p.relative_to(dataset_dir).parts)
        )
        if in_data:
            return in_data
    skip_roots = {"staging", "hf_dataset", "hf_parquet", "__pycache__"}
    return sorted(
        p for p in dataset_dir.rglob("*.parquet")
        if p.is_file()
        and not any(part.startswith(".") for part in p.relative_to(dataset_dir).parts)
        and (len(p.relative_to(dataset_dir).parts) == 1 or p.relative_to(dataset_dir).parts[0] not in skip_roots)
    )


def resolve_dataset_dir(dataset_dir: Path) -> Path:
    """Resolve workspace/<slug> to staging/ or hf_dataset/ when the split workspace layout is used."""
    resolved = dataset_dir.resolve()
    has_direct_parquet = bool(_discover_parquet_files(resolved))
    if (resolved / "rollouts.jsonl").exists() or has_direct_parquet:
        return resolved
    staging_sub = resolved / "staging"
    if staging_sub.is_dir() and (staging_sub / "rollouts.jsonl").exists():
        return staging_sub
    hf_sub = resolved / "hf_dataset"
    if hf_sub.is_dir():
        return hf_sub
    return resolved


def validate_dataset(
    dataset_dir: Path,
    write_report: bool = True,
    max_per_layout: int = DEFAULT_MAX_EPISODES_PER_LAYOUT,
    strict_layout_cap: bool = False,
) -> dict[str, Any]:
    """Validate a ShareRUA dataset directory and return the report dict."""
    dataset_dir = resolve_dataset_dir(dataset_dir)
    errors: list[str] = []
    warnings: list[str] = []

    rollouts_path = dataset_dir / "rollouts.jsonl"
    contract_path = dataset_dir / "contract.json"
    submission_path = dataset_dir / "submission.json"

    contract: dict[str, Any] = {}
    submission: dict[str, Any] = {}
    declared_cameras: list[str] = []

    if not contract_path.exists():
        errors.append("Missing required file: contract.json")
    else:
        try:
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            declared_cameras = validate_contract(contract, errors, warnings)
        except json.JSONDecodeError as exc:
            errors.append(f"contract.json: invalid JSON ({exc})")

    if not submission_path.exists():
        warnings.append("submission.json not found yet (required before running pack-submission / opening a PR)")
    else:
        try:
            submission = json.loads(submission_path.read_text(encoding="utf-8"))
            validate_submission(submission, errors, warnings, contract=contract)
        except json.JSONDecodeError as exc:
            errors.append(f"submission.json: invalid JSON ({exc})")

    parquet_files: list[Path] = _discover_parquet_files(dataset_dir)
    use_parquet = (not rollouts_path.exists()) and bool(parquet_files)
    storage_format = "parquet" if use_parquet else "jsonl_frames"
    parquet_shards_meta: list[dict[str, Any]] = []
    source_label = "data/*.parquet" if use_parquet else "rollouts.jsonl"

    if not rollouts_path.exists() and not parquet_files:
        errors.append("Missing required dataset files: rollouts.jsonl or data/*.parquet")

    seen_uids: set[str] = set()
    verified_images: set[str] = set()
    pending_images: dict[str, tuple[int, str]] = {}
    total_episodes = 0
    unique_physical_episodes: set[str] = set()
    total_messages = 0
    total_assistant_turns = 0
    total_supervised_turns = 0
    total_image_refs = 0
    tool_call_turns = 0
    total_tool_calls = 0
    tool_response_messages = 0
    tool_returned_images = 0
    episodes_with_tools = 0
    observation_turns_with_state = 0
    state_field_names = [
        str(f.get("name")).strip()
        for f in ((contract.get("state_spec") or {}).get("fields") or [])
        if isinstance(f, dict) and str(f.get("name") or "").strip()
    ]
    has_eef_state = contract_has_eef_state(contract)
    rationale_turns_count = 0
    rationale_words_total = 0
    parsed_json_actions = 0
    episode_turn_counts: list[int] = []
    episode_image_counts: list[int] = []
    task_keys: set[str] = set()
    layout_episode_sets: dict[str, set[str]] = {}
    explicit_layout_episode_sets: dict[str, set[str]] = {}
    supervised_call_ids_by_ep: dict[str, dict[str, str]] = {}
    episodes_with_layout_id = 0
    host_path_errors = 0
    success_episodes = 0
    outcome_tier_counts: dict[str, int] = {
        "success_complete": 0,
        "goal_directed_partial": 0,
        "unlabeled": 0,
    }
    declared_outcome_tier = (
        str((submission.get("dataset_meta") or {}).get("outcome_tier") or "").strip()
        if isinstance(submission.get("dataset_meta"), dict)
        else ""
    )
    turn_histogram: dict[str, int] = {bucket: 0 for bucket in TURN_HIST_BUCKETS}
    benchmark_id = str(submission.get("benchmark_id", "")).lower()
    training_eligible = bool(submission.get("training_eligible", True))
    declared_dataset_split = str(submission.get("dataset_split") or ("train" if training_eligible else "eval")).strip()
    split_counts: dict[str, int] = {"train": 0, "eval": 0, "unlabeled": 0}

    def _iter_episodes():
        if rollouts_path.exists():
            with rollouts_path.open("r", encoding="utf-8") as stream:
                for line_no, raw_line in enumerate(stream, 1):
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    try:
                        yield line_no, json.loads(stripped), None
                    except json.JSONDecodeError as exc:
                        errors.append(f"rollouts.jsonl:{line_no}: invalid JSON ({exc})")
                        yield line_no, None, None
        elif use_parquet:
            from datakit.scripts.parquet_io import iter_parquet_episodes

            for ep_no, row_obj, img_pairs in iter_parquet_episodes(dataset_dir):
                yield ep_no, row_obj, dict(img_pairs)

    if rollouts_path.exists() or use_parquet:
        try:
            ep_stream = _iter_episodes()
            for line_no, row, embedded_imgs in ep_stream:
                total_episodes += 1
                if row is None:
                    continue

                uid = row.get("uid")
                if not isinstance(uid, str) or not uid.strip():
                    errors.append(f"rollouts.jsonl:{line_no}: expected non-empty string 'uid'")
                    continue
                if uid in seen_uids:
                    errors.append(f"rollouts.jsonl:{line_no}: duplicate uid '{uid}'")
                seen_uids.add(uid)

                raw_meta = row.get("meta")
                if raw_meta is not None and not isinstance(raw_meta, dict):
                    errors.append(f"rollouts.jsonl:{line_no} ({uid}): 'meta' must be a JSON object")
                    row_meta_pre = {}
                else:
                    row_meta_pre = raw_meta if isinstance(raw_meta, dict) else {}
                ep_split = row_meta_pre.get("split")
                if ep_split is not None:
                    if ep_split not in EPISODE_SPLITS:
                        errors.append(
                            f"rollouts.jsonl:{line_no} ({uid}): meta.split must be one of {', '.join(EPISODE_SPLITS)}"
                        )
                    else:
                        split_counts[ep_split] += 1
                else:
                    split_counts["unlabeled"] += 1
                if declared_dataset_split == "split_by_episode_meta" and ep_split not in EPISODE_SPLITS:
                    errors.append(
                        f"rollouts.jsonl:{line_no} ({uid}): dataset declares dataset_split='split_by_episode_meta' so every episode must set meta.split ('train' or 'eval')"
                    )
                is_eval_ep = declared_dataset_split == "eval" or ep_split == "eval"
                if benchmark_id == "libero" and training_eligible and not is_eval_ep:
                    haystack = (uid + " " + json.dumps(row_meta_pre, ensure_ascii=False)).lower()
                    if any(marker in haystack for marker in LIBERO_HOLDOUT_MARKERS):
                        errors.append(
                            f"rollouts.jsonl:{line_no} ({uid}): contains LIBERO-Long/90 eval split marker in train split; separate into eval split (dataset_split='eval', training_eligible=false or meta.split='eval')"
                        )

                messages = row.get("messages")
                if not isinstance(messages, list) or not messages:
                    errors.append(f"rollouts.jsonl:{line_no} ({uid}): 'messages' must be a non-empty list")
                    continue

                assistant_indices = [
                    idx for idx, msg in enumerate(messages) if isinstance(msg, dict) and msg.get("role") == "assistant"
                ]
                if not assistant_indices:
                    errors.append(f"rollouts.jsonl:{line_no} ({uid}): rollout contains no assistant messages")
                    continue

                targets = row.get("supervise", assistant_indices)
                if (
                    not isinstance(targets, list)
                    or not targets
                    or any(type(i) is not int for i in targets)
                    or len(set(targets)) != len(targets)
                    or not set(targets).issubset(set(assistant_indices))
                ):
                    errors.append(
                        f"rollouts.jsonl:{line_no} ({uid}): 'supervise' must contain distinct zero-based assistant indices"
                    )
                    continue

                total_messages += len(messages)
                total_assistant_turns += len(assistant_indices)
                total_supervised_turns += len(targets)
                episode_turn_counts.append(len(assistant_indices))
                turn_histogram[_turn_bucket(len(assistant_indices))] += 1
                row_meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
                ep_success = row_meta.get("success")
                if ep_success is True:
                    success_episodes += 1
                ep_tier = row_meta.get("outcome_tier")
                if ep_tier is not None:
                    if ep_tier not in EPISODE_OUTCOME_TIERS:
                        errors.append(
                            f"rollouts.jsonl:{line_no} ({uid}): meta.outcome_tier must be one of {', '.join(EPISODE_OUTCOME_TIERS)}"
                        )
                    else:
                        outcome_tier_counts[ep_tier] += 1
                        if ep_tier == "goal_directed_partial" and ep_success is True:
                            errors.append(
                                f"rollouts.jsonl:{line_no} ({uid}): meta.outcome_tier='goal_directed_partial' cannot have meta.success=true"
                            )
                        if ep_tier == "success_complete" and ep_success is False:
                            errors.append(
                                f"rollouts.jsonl:{line_no} ({uid}): meta.outcome_tier='success_complete' contradicts meta.success=false"
                            )
                else:
                    outcome_tier_counts["unlabeled"] += 1

                if declared_outcome_tier == "success_complete":
                    if ep_tier == "goal_directed_partial" or ep_success is False:
                        errors.append(
                            f"rollouts.jsonl:{line_no} ({uid}): dataset declares outcome_tier='success_complete' and must not mix partial/failed trajectories"
                        )
                elif declared_outcome_tier == "goal_directed_partial":
                    if ep_tier == "success_complete" or ep_success is True:
                        errors.append(
                            f"rollouts.jsonl:{line_no} ({uid}): dataset declares outcome_tier='goal_directed_partial' and must stay separated from success_complete trajectories"
                        )
                elif declared_outcome_tier == "split_by_episode_meta":
                    if ep_tier not in EPISODE_OUTCOME_TIERS:
                        errors.append(
                            f"rollouts.jsonl:{line_no} ({uid}): dataset declares outcome_tier='split_by_episode_meta' so every episode must set meta.outcome_tier"
                        )
                task_key = row_meta.get("suite_or_task") or row_meta.get("task")
                if not task_key:
                    for m in messages:
                        if isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("content"), str):
                            first_lines = [ln.strip() for ln in m["content"].splitlines() if ln.strip()]
                            if first_lines:
                                task_key = first_lines[0]
                            break
                if isinstance(task_key, str) and task_key.strip():
                    task_keys.add(task_key.strip())
                raw_layout = None
                for lfield in ("layout_id", "initial_state_id", "scene_id", "instance_id", "seed"):
                    if row_meta.get(lfield) is not None and str(row_meta.get(lfield)).strip() != "":
                        raw_layout = str(row_meta.get(lfield)).strip()
                        episodes_with_layout_id += 1
                        break
                t_norm = task_key.strip() if isinstance(task_key, str) and task_key.strip() else "default_task"
                explicit_ep_id = str(row_meta.get("episode_id") or "").strip()
                is_windowed_ep = (row_meta.get("window_index") is not None) or bool(
                    str(row_meta.get("compacted_from_uid") or "").strip()
                )
                physical_ep_key = f"{t_norm}::{explicit_ep_id}" if (is_windowed_ep and explicit_ep_id) else uid
                unique_physical_episodes.add(physical_ep_key)
                if raw_layout is not None:
                    l_key = f"{t_norm}::layout={raw_layout}"
                    explicit_layout_episode_sets.setdefault(l_key, set()).add(physical_ep_key)
                    layout_episode_sets.setdefault(l_key, set()).add(physical_ep_key)
                else:
                    l_key = f"{t_norm}::unlabeled"
                    layout_episode_sets.setdefault(l_key, set()).add(physical_ep_key)

                # Optional top-level OpenAI-compatible tool declarations
                declared_tool_names: set[str] = set()
                raw_tools = row.get("tools")
                if raw_tools is not None:
                    if not isinstance(raw_tools, list):
                        errors.append(f"rollouts.jsonl:{line_no} ({uid}): 'tools' must be a list of tool objects")
                    else:
                        for t_idx, tool_obj in enumerate(raw_tools):
                            if not isinstance(tool_obj, dict):
                                errors.append(f"rollouts.jsonl:{line_no} ({uid}): tools[{t_idx}] must be an object")
                                continue
                            fn_obj = tool_obj.get("function") if isinstance(tool_obj.get("function"), dict) else {}
                            tname = fn_obj.get("name") or tool_obj.get("name")
                            if not isinstance(tname, str) or not tname.strip():
                                errors.append(
                                    f"rollouts.jsonl:{line_no} ({uid}): tools[{t_idx}] missing non-empty function.name"
                                )
                            else:
                                declared_tool_names.add(tname.strip())
                        if declared_tool_names:
                            episodes_with_tools += 1

                episode_images = 0
                episode_tool_call_ids: dict[str, str] = {}
                targets_set = set(targets)

                for msg_idx, msg in enumerate(messages):
                    if not isinstance(msg, dict):
                        errors.append(f"rollouts.jsonl:{line_no} ({uid}): message {msg_idx} is not an object")
                        continue
                    role = msg.get("role")
                    if role not in {"system", "user", "assistant", "tool"}:
                        errors.append(
                            f"rollouts.jsonl:{line_no} ({uid}): unsupported role {role!r} at message {msg_idx} (RUA trajectory format accepts system/user/assistant/tool)"
                        )
                        continue
                    content = msg.get("content")
                    if role == "assistant":
                        raw_reasoning = msg.get("reasoning_content")
                        if raw_reasoning is not None and not isinstance(raw_reasoning, str):
                            errors.append(
                                f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} 'reasoning_content' must be a string or null"
                            )
                            raw_reasoning = None

                        text_parts: list[str] = []
                        if content is None:
                            pass
                        elif isinstance(content, str):
                            text_parts.append(content)
                        elif isinstance(content, list):
                            for blk_idx, block in enumerate(content):
                                if not isinstance(block, dict) or "type" not in block:
                                    errors.append(
                                        f"rollouts.jsonl:{line_no} ({uid}): invalid content block at message {msg_idx}[{blk_idx}]"
                                    )
                                    continue
                                btype = block["type"]
                                if btype == "text":
                                    text_val = block.get("text", "")
                                    if not isinstance(text_val, str):
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): text block must have string 'text'"
                                        )
                                    else:
                                        text_parts.append(text_val)
                                elif btype == "image":
                                    errors.append(
                                        f"rollouts.jsonl:{line_no} ({uid}): image blocks are only permitted in 'user' or 'tool' messages"
                                    )
                                else:
                                    errors.append(
                                        f"rollouts.jsonl:{line_no} ({uid}): unsupported block type {btype!r}"
                                    )
                        else:
                            errors.append(
                                f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} content must be str, list, or null"
                            )
                            continue

                        raw_tool_calls = msg.get("tool_calls")
                        valid_tool_calls: list[dict[str, Any]] = []
                        if raw_tool_calls is not None:
                            if not isinstance(raw_tool_calls, list):
                                errors.append(
                                    f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} 'tool_calls' must be a list"
                                )
                            else:
                                for tc_idx, tc in enumerate(raw_tool_calls):
                                    if not isinstance(tc, dict):
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} tool_calls[{tc_idx}] must be an object"
                                        )
                                        continue
                                    tc_id = tc.get("id")
                                    fn = tc.get("function")
                                    if not isinstance(tc_id, str) or not tc_id.strip():
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} tool_calls[{tc_idx}] missing non-empty string 'id'"
                                        )
                                        continue
                                    if tc_id in episode_tool_call_ids:
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): duplicate tool_call_id {tc_id!r} in assistant message {msg_idx}"
                                        )
                                        continue
                                    if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"].strip():
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} tool_calls[{tc_idx}] missing function.name"
                                        )
                                        continue
                                    fn_name = fn["name"].strip()
                                    fn_args = fn.get("arguments")
                                    if not isinstance(fn_args, (str, dict)):
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} tool_calls[{tc_idx}] function.arguments must be a JSON string or object"
                                        )
                                        continue
                                    if isinstance(fn_args, str):
                                        if fn_args.strip():
                                            try:
                                                json.loads(fn_args)
                                            except json.JSONDecodeError:
                                                warnings.append(
                                                    f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} tool_calls[{tc_idx}] arguments is not valid JSON"
                                                )
                                        args_haystack = fn_args
                                    else:
                                        args_haystack = json.dumps(fn_args, ensure_ascii=False)
                                    if HOST_PATH_LEAK_RE.search(args_haystack) and host_path_errors < 5:
                                        host_path_errors += 1
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} tool_calls[{tc_idx}] contains a local host path; sanitize absolute paths to relative workspace paths"
                                        )
                                    if declared_tool_names and fn_name not in declared_tool_names:
                                        warnings.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} calls tool {fn_name!r} not declared in top-level 'tools'"
                                        )
                                    episode_tool_call_ids[tc_id] = fn_name
                                    valid_tool_calls.append(tc)
                                    if is_windowed_ep and explicit_ep_id and msg_idx in targets_set:
                                        ep_sup_map = supervised_call_ids_by_ep.setdefault(physical_ep_key, {})
                                        prev_uid = ep_sup_map.get(tc_id)
                                        if prev_uid is not None and prev_uid != uid:
                                            errors.append(
                                                f"rollouts.jsonl:{line_no} ({uid}): duplicate supervision of tool_call_id {tc_id!r} across windows of episode_id {explicit_ep_id!r} (already supervised in {prev_uid!r}); mask repeated calls in 'supervise'"
                                            )
                                        else:
                                            ep_sup_map[tc_id] = uid

                        joined_text = "\n".join(text_parts)
                        inline_rationale, action_body = split_assistant_content(joined_text)
                        struct_rationale = raw_reasoning.strip() if isinstance(raw_reasoning, str) and raw_reasoning.strip() else None
                        if inline_rationale and struct_rationale:
                            warnings.append(
                                f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} provides both inline <think> and reasoning_content; use one canonical field per message"
                            )
                        rationale = struct_rationale or inline_rationale
                        if rationale:
                            rationale_turns_count += 1
                            rationale_words_total += len(rationale.split())

                        if not action_body and not valid_tool_calls:
                            if inline_rationale or struct_rationale:
                                errors.append(
                                    f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} has empty action payload outside <think>"
                                )
                            else:
                                errors.append(
                                    f"rollouts.jsonl:{line_no} ({uid}): assistant message {msg_idx} must be a non-empty string or provide tool_calls"
                                )
                            continue

                        if valid_tool_calls:
                            tool_call_turns += 1
                            total_tool_calls += len(valid_tool_calls)

                        if action_body:
                            if not PYTHON_FENCE_RE.search(action_body):
                                for pat in ASSISTANT_ENV_LEAKAGE_PATTERNS:
                                    if pat.search(action_body):
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): potential environment-receipt leakage ({pat.pattern}) in assistant message {msg_idx}; move execution feedback and post-action images to the next user/tool turn"
                                        )
                            parsed = parse_action_json(action_body)
                            if isinstance(parsed, (dict, list)):
                                parsed_json_actions += 1
                    else:
                        if role == "tool":
                            tool_response_messages += 1
                            t_call_id = msg.get("tool_call_id")
                            if not isinstance(t_call_id, str) or not t_call_id.strip():
                                errors.append(
                                    f"rollouts.jsonl:{line_no} ({uid}): tool message {msg_idx} missing required non-empty 'tool_call_id'"
                                )
                            elif t_call_id not in episode_tool_call_ids:
                                errors.append(
                                    f"rollouts.jsonl:{line_no} ({uid}): tool message {msg_idx} references unknown or future tool_call_id {t_call_id!r}"
                                )

                        obs_texts: list[str] = []
                        if isinstance(content, str):
                            if HOST_PATH_LEAK_RE.search(content) and host_path_errors < 5:
                                host_path_errors += 1
                                errors.append(
                                    f"rollouts.jsonl:{line_no} ({uid}): {role} message {msg_idx} contains a local host path; sanitize absolute paths to relative workspace paths"
                                )
                            if role in {"user", "tool"}:
                                obs_texts.append(content)
                                for pat in LEAKAGE_PATTERNS:
                                    if pat.search(content):
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): potential target/CoT leakage ({pat.pattern}) in {role} message {msg_idx}"
                                        )
                        elif isinstance(content, list):
                            turn_images = 0
                            for blk_idx, block in enumerate(content):
                                if not isinstance(block, dict) or "type" not in block:
                                    errors.append(
                                        f"rollouts.jsonl:{line_no} ({uid}): invalid content block at message {msg_idx}[{blk_idx}]"
                                    )
                                    continue
                                btype = block["type"]
                                if btype == "text":
                                    text_val = block.get("text", "")
                                    if not isinstance(text_val, str):
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): text block must have string 'text'"
                                        )
                                    else:
                                        if HOST_PATH_LEAK_RE.search(text_val) and host_path_errors < 5:
                                            host_path_errors += 1
                                            errors.append(
                                                f"rollouts.jsonl:{line_no} ({uid}): {role} message {msg_idx} contains a local host path; sanitize absolute paths to relative workspace paths"
                                            )
                                        if role in {"user", "tool"}:
                                            obs_texts.append(text_val)
                                            for pat in LEAKAGE_PATTERNS:
                                                if pat.search(text_val):
                                                    errors.append(
                                                        f"rollouts.jsonl:{line_no} ({uid}): potential target/CoT leakage ({pat.pattern}) in {role} message {msg_idx}"
                                                    )
                                elif btype == "image":
                                    if role not in {"user", "tool"}:
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): image blocks are only permitted in 'user' or 'tool' messages"
                                        )
                                        continue
                                    img_rel = block.get("image")
                                    if not isinstance(img_rel, str) or not img_rel.strip():
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): image block missing relative path string"
                                        )
                                        continue
                                    rel_path = Path(img_rel)
                                    if rel_path.is_absolute() or ".." in rel_path.parts:
                                        errors.append(
                                            f"rollouts.jsonl:{line_no} ({uid}): image path {img_rel!r} must be clean and relative to dataset dir"
                                        )
                                        continue
                                    if embedded_imgs is not None:
                                        img_bytes = embedded_imgs.get(img_rel)
                                        if img_bytes is None:
                                            errors.append(
                                                f"{source_label}:{line_no} ({uid}): missing embedded image bytes for {img_rel!r}"
                                            )
                                        else:
                                            try:
                                                inspect_image_bytes(img_bytes, img_rel)
                                                verified_images.add(f"{uid}::{img_rel}")
                                            except Exception as exc:
                                                errors.append(
                                                    f"{source_label}:{line_no} ({uid}): corrupt embedded image {img_rel!r} ({exc})"
                                                )
                                    elif img_rel not in pending_images:
                                        pending_images[img_rel] = (line_no, uid)
                                    turn_images += 1
                                    episode_images += 1
                                    total_image_refs += 1
                                    if role == "tool":
                                        tool_returned_images += 1
                                else:
                                    errors.append(
                                        f"rollouts.jsonl:{line_no} ({uid}): unsupported block type {btype!r}"
                                    )
                            if role == "user" and declared_cameras and turn_images not in {0, len(declared_cameras)}:
                                warnings.append(
                                    f"rollouts.jsonl:{line_no} ({uid}): user message {msg_idx} has {turn_images} images, while contract.json declares {len(declared_cameras)} cameras"
                                )
                        else:
                            errors.append(
                                f"rollouts.jsonl:{line_no} ({uid}): message {msg_idx} content must be str or list"
                            )
                        if role in {"user", "tool"} and obs_texts:
                            obs_joined = "\n".join(obs_texts)
                            if (
                                (state_field_names and any(fn in obs_joined for fn in state_field_names))
                                or JSON_OBJ_SNIPPET_RE.search(obs_joined)
                            ):
                                observation_turns_with_state += 1

                episode_image_counts.append(episode_images)
                if episode_images == 0:
                    errors.append(f"rollouts.jsonl:{line_no} ({uid}): rollout contains zero visible observation images")

        except Exception as exc:
            errors.append(f"{source_label}: failed reading dataset ({exc})")

        if use_parquet:
            for pf in parquet_files:
                split_guess = pf.stem.split("-")[0] if "-" in pf.stem else "train"
                parquet_shards_meta.append(
                    {
                        "path": pf.relative_to(dataset_dir).as_posix(),
                        "split": split_guess,
                        "size_bytes": pf.stat().st_size,
                        "sha256": file_sha256(pf),
                    }
                )

        if pending_images:
            def _verify_one_image(item: tuple[str, tuple[int, str]]) -> tuple[str, str | None]:
                rel_str, (lno, ep_uid) = item
                full_p = dataset_dir / rel_str
                if not full_p.exists():
                    return rel_str, f"rollouts.jsonl:{lno} ({ep_uid}): missing image file {rel_str!r}"
                try:
                    inspect_image(full_p)
                    return rel_str, None
                except Exception as exc:
                    return rel_str, f"rollouts.jsonl:{lno} ({ep_uid}): corrupt image {rel_str!r} ({exc})"

            items = list(pending_images.items())
            if len(items) > 64:
                with ThreadPoolExecutor(max_workers=16) as pool:
                    results = pool.map(_verify_one_image, items)
                    for rel_str, err_msg in results:
                        if err_msg:
                            errors.append(err_msg)
                        else:
                            verified_images.add(rel_str)
            else:
                for item in items:
                    rel_str, err_msg = _verify_one_image(item)
                    if err_msg:
                        errors.append(err_msg)
                    else:
                        verified_images.add(rel_str)

        if total_episodes == 0:
            errors.append("rollouts.jsonl: file contains 0 episodes")
        else:
            img_warn_threshold = max(HIGH_IMAGE_WARN_THRESHOLD, HIGH_TURN_WARN_THRESHOLD * max(1, len(declared_cameras)))
            high_turn_eps = sum(1 for c in episode_turn_counts if c > HIGH_TURN_WARN_THRESHOLD)
            high_img_eps = sum(1 for c in episode_image_counts if c > img_warn_threshold)
            horizon_steps = int((contract.get("action_spec") or {}).get("horizon_steps_per_turn") or 1)
            is_offline_demo = str(submission.get("source_track") or "") == "offline_demo_converted"
            trace_fidelity = str((submission.get("dataset_meta") or {}).get("trace_fidelity") or "").strip()
            is_converted_data = is_offline_demo or trace_fidelity in {"projected_execution", "offline_converted"}
            if (high_turn_eps > 0 or high_img_eps > 0) and (is_offline_demo or horizon_steps <= 1):
                warnings.append(
                    f"rollouts.jsonl: {high_turn_eps} episode(s) exceed {HIGH_TURN_WARN_THRESHOLD} turns and "
                    f"{high_img_eps} episode(s) exceed {img_warn_threshold} images; if converting high-frequency "
                    f"teleop (20-50Hz), consider sparse manipulation keyframes or action-chunked turns (horizon_steps_per_turn)"
                )
            if storage_format == "jsonl_frames" and len(pending_images) > LOOSE_FRAMES_WARN_THRESHOLD:
                warnings.append(
                    f"rollouts.jsonl: legacy loose frames/ layout references {len(pending_images):,} image files "
                    f"(>{LOOSE_FRAMES_WARN_THRESHOLD:,}); Hugging Face Hub truncates file listings above 100k files "
                    "and slows cloning—repacking into Parquet shards (`pack_submission.py --format parquet`) is strongly recommended"
                )
            if is_converted_data and not submission.get("is_example", False):
                _exec_paradigm_c = str(
                    (submission.get("dataset_meta") or {}).get("execution_paradigm")
                    or contract.get("execution_paradigm")
                    or "direct_action"
                ).strip()
                if (
                    is_offline_demo
                    and submission.get("cot_source") == "retrospective_synthetic"
                    and rationale_turns_count == 0
                    and _exec_paradigm_c in {"", "direct_action"}
                ):
                    errors.append(
                        "rollouts.jsonl: source_track='offline_demo_converted' declares cot_source='retrospective_synthetic' "
                        "but contains 0 assistant turns with <think> or reasoning_content; attach grounded keyframe rationales "
                        "(see datakit/skills/3-keyframe-rationale/SKILL.md) before sharing"
                    )
                if observation_turns_with_state == 0:
                    warnings.append(
                        "rollouts.jsonl: converted trajectories contain 0 observation turns with serialized state; "
                        "include decision-time proprioceptive state (preferably EEF-interpretable position, orientation, and gripper) in observation turns"
                    )
                elif state_field_names and not has_eef_state:
                    warnings.append(
                        "contract.json: state_spec declares non-EEF fields only; when converting trajectories, "
                        "prefer including physically interpretable EEF observation state (position, orientation, gripper in a named frame) whenever available"
                    )

    avg_cot_words = (
        round(rationale_words_total / rationale_turns_count, 1)
        if rationale_turns_count
        else 0.0
    )
    if episode_turn_counts:
        med = statistics.median(episode_turn_counts)
        turns_per_episode = {
            "min": min(episode_turn_counts),
            "median": int(med) if float(med).is_integer() else round(float(med), 1),
            "mean": round(sum(episode_turn_counts) / len(episode_turn_counts), 1),
            "max": max(episode_turn_counts),
        }
    else:
        turns_per_episode = {"min": 0, "median": 0, "mean": 0.0, "max": 0}
    avg_images_per_episode = (
        round(sum(episode_image_counts) / len(episode_image_counts), 1)
        if episode_image_counts
        else 0.0
    )
    explicit_layout_counts = {k: len(v) for k, v in explicit_layout_episode_sets.items()}
    layout_counts = {k: len(v) for k, v in layout_episode_sets.items()}
    episodes_missing_layout_id = max(0, total_episodes - episodes_with_layout_id)
    unique_layouts = len(explicit_layout_counts) if explicit_layout_counts else len(layout_counts)
    max_episodes_per_layout = max(explicit_layout_counts.values()) if explicit_layout_counts else 0
    over_cap_items = sorted(
        ((k, v) for k, v in explicit_layout_counts.items() if max_per_layout > 0 and v > max_per_layout),
        key=lambda kv: (-kv[1], kv[0]),
    )
    if episodes_missing_layout_id > 0 and total_episodes > 2 and not submission.get("is_example", False):
        warnings.append(
            f"rollouts.jsonl: {episodes_missing_layout_id}/{total_episodes} episode(s) lack meta.layout_id "
            f"(or initial_state_id/scene_id/instance_id/seed); record layout_id so per-layout diversity (<= {max_per_layout}/layout) can be verified"
        )
    if over_cap_items:
        sample_str = ", ".join(f"{k} ({v})" for k, v in over_cap_items[:5])
        msg = (
            f"Layout diversity cap (<= {max_per_layout} trajectories/layout per method x CoT lane) exceeded on "
            f"{len(over_cap_items)} layout(s) [max={max_episodes_per_layout}]: {sample_str}"
        )
        if strict_layout_cap:
            errors.append(msg)
        else:
            warnings.append(msg)

    status = "PASS" if not errors else "FAIL"
    image_error_markers = ("missing image file", "corrupt image", "image path", "image block", "image blocks")
    chat_error_markers = (
        "unsupported role",
        "must be a non-empty string",
        "empty action payload",
        "'supervise'",
        "no assistant messages",
        "'messages' must be a non-empty list",
        "content must be str",
        "is not an object",
        "unsupported block type",
        "invalid content block",
        "tool_call",
        "duplicate supervision",
    )
    report: dict[str, Any] = {
        "schema_version": "sharerua.validation.v1",
        "status": status,
        "storage_format": storage_format,
        "validated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stats": {
            "episodes": total_episodes,
            "unique_physical_episodes": len(unique_physical_episodes),
            "messages": total_messages,
            "assistant_turns": total_assistant_turns,
            "supervised_turns": total_supervised_turns,
            "masked_assistant_turns": max(0, total_assistant_turns - total_supervised_turns),
            "image_references": total_image_refs,
            "tool_returned_images": tool_returned_images,
            "unique_images_decoded": len(verified_images),
            "cameras_declared": len(declared_cameras),
            "contract_has_eef_state": has_eef_state,
            "observation_turns_with_state": observation_turns_with_state,
            "episodes_with_tools": episodes_with_tools,
            "tool_call_turns": tool_call_turns,
            "total_tool_calls": total_tool_calls,
            "tool_response_messages": tool_response_messages,
            "turns_with_think_rationale": rationale_turns_count,
            "avg_rationale_words": avg_cot_words,
            "json_structured_action_turns": parsed_json_actions,
            "unique_tasks": len(task_keys),
            "unique_layouts": unique_layouts,
            "episodes_with_layout_id": episodes_with_layout_id,
            "episodes_missing_layout_id": episodes_missing_layout_id,
            "max_episodes_per_layout": max_episodes_per_layout,
            "layout_cap_limit": max_per_layout,
            "layouts_over_cap": len(over_cap_items),
            "top_over_cap_layouts": [{"layout": k, "episodes": v} for k, v in over_cap_items[:5]],
            "success_episodes": success_episodes,
            "outcome_tier_counts": outcome_tier_counts,
            "split_counts": split_counts,
            "turns_per_episode": turns_per_episode,
            "turn_histogram": turn_histogram,
            "avg_images_per_episode": avg_images_per_episode,
        },
        "hashes": {
            "rollouts_jsonl_sha256": file_sha256(rollouts_path) if rollouts_path.exists() else None,
            "contract_json_sha256": file_sha256(contract_path) if contract_path.exists() else None,
            "submission_json_sha256": file_sha256(submission_path) if submission_path.exists() else None,
        },
        "checks": {
            "chat_roles_and_boundaries": total_episodes > 0 and not any(any(m in e for m in chat_error_markers) for e in errors),
            "tool_call_pairing_ok": not any(("tool_call_id" in e or "tool_calls" in e or "'tools'" in e) for e in errors),
            "all_referenced_images_decoded": len(verified_images) > 0 and not any(any(m in e for m in image_error_markers) for e in errors),
            "causal_user_anti_leakage": not any("leakage" in e for e in errors),
            "no_host_path_or_prompt_leakage": host_path_errors == 0,
            "holdout_split_check": not any(("held-out" in e or "eval split" in e or "dataset_split" in e or "meta.split" in e) for e in errors),
            "layout_diversity_cap_ok": len(over_cap_items) == 0,
            "outcome_tier_separation_ok": not any("outcome_tier" in e for e in errors),
        },
        "errors": errors[:100],
        "error_count": len(errors),
        "warnings": warnings[:50],
        "warning_count": len(warnings),
    }
    if parquet_shards_meta:
        report["parquet_shards"] = parquet_shards_meta

    if write_report:
        out_path = dataset_dir / "validation_report.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="validate.py",
        description="Validate a dataset directory against ShareRUA RUA trajectory rules.",
    )
    parser.add_argument("dataset_dir", type=Path, help="Directory containing rollouts.jsonl and contract.json")
    parser.add_argument("--no-write", action="store_true", help="Print report without writing validation_report.json")
    parser.add_argument(
        "--max-per-layout",
        type=int,
        default=DEFAULT_MAX_EPISODES_PER_LAYOUT,
        help="Recommended max trajectories per layout for a single method x CoT lane (default: 10)",
    )
    parser.add_argument(
        "--strict-layout-cap",
        action="store_true",
        help="Fail validation if any single layout exceeds --max-per-layout instead of warning",
    )
    args = parser.parse_args(argv)
    report = validate_dataset(
        args.dataset_dir,
        write_report=not args.no_write,
        max_per_layout=args.max_per_layout,
        strict_layout_cap=args.strict_layout_cap,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
