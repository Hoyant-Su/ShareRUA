"""Maintainer & CI audit tool for incoming ShareRUA Pull Requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from portal.scripts.registry import load_registry, load_verified_registry, registry_exists
from portal.scripts.verify_content import verify_hf_content
from datakit.scripts.build_review import REVIEW_PAYLOAD_RE
from datakit.scripts.validate import (
    LEGACY_OFFLINE_DIRECT_ACTION_SLUGS,
    LEAKAGE_PATTERNS,
    hf_preview_download_url,
    hf_preview_filename,
    validate_contract,
    validate_submission,
)

MAX_CONTRIB_DIR_BYTES = 1 * 1024 * 1024  # 1 MiB guardrail for Git repo health
PREVIEW_HTML_WARN_BYTES = 8 * 1024 * 1024  # 8 MiB soft warning for offline preview HTML
PREVIEW_HTML_WARN_MAX_EPISODES = 5


def inspect_review_html(
    html_text: str,
    declared_cameras: list[str],
    errors: list[str],
    warnings: list[str],
    source_label: str = "trajectory preview",
) -> dict[str, Any]:
    """Parse and inspect the embedded ShareRUA payload."""
    html_bytes = len(html_text.encode("utf-8", errors="ignore"))
    html_mib = round(html_bytes / (1024 * 1024), 2)
    m = REVIEW_PAYLOAD_RE.search(html_text)
    if not m:
        errors.append(f"{source_label}: could not locate valid ShareRUA PAYLOAD JSON block")
        return {"source": source_label, "size_mib": html_mib}
    try:
        payload = json.loads(m.group(1).replace("<\\/", "</"))
        p_meta = payload.get("meta", {})
        p_eps = payload.get("episodes", [])
        summary = {
            "source": source_label,
            "size_mib": html_mib,
            "embedded_episodes": len(p_eps),
            "embedded_turns": sum(len(ep.get("turns", [])) for ep in p_eps),
            "cameras": p_meta.get("cameras", []),
        }
        if not p_eps:
            errors.append(f"{source_label}: contains 0 embedded preview episodes")
        if html_bytes > PREVIEW_HTML_WARN_BYTES:
            warnings.append(
                f"{source_label} is {html_mib:.2f} MiB (>8 MiB recommended); install Pillow and regenerate with "
                "`build_review.py --max-episodes 5 --max-turns 20` so offline previews stay lightweight (1-4 MiB)."
            )
        if len(p_eps) > PREVIEW_HTML_WARN_MAX_EPISODES:
            warnings.append(
                f"{source_label} embeds {len(p_eps)} episodes (5 diverse episodes via `--max-episodes 5` are recommended for fast preview loading)."
            )
        if p_meta.get("cameras") != declared_cameras and declared_cameras:
            warnings.append(
                f"{source_label} cameras {p_meta.get('cameras')} differ from contract.json {declared_cameras}"
            )
        for ep in p_eps:
            for t in ep.get("turns", []):
                utext = str(t.get("user_text", ""))
                for pat in LEAKAGE_PATTERNS:
                    if pat.search(utext):
                        errors.append(
                            f"{source_label} ({ep.get('uid')}): potential leakage ({pat.pattern}) in displayed user_text"
                        )
                imgs = t.get("images", [])
                if any(not str(im.get("data", "")).startswith("data:image/") for im in imgs):
                    errors.append(f"{source_label} ({ep.get('uid')}): broken or non-embedded preview image URI")
        return summary
    except Exception as exc:
        errors.append(f"{source_label}: failed to parse embedded PAYLOAD ({exc})")
        return {}


NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')


def _resolve_hf_token(explicit_token: str | None = None) -> str | None:
    raw = explicit_token if explicit_token is not None else (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    )
    tok = raw.strip()
    return tok or None


def _allow_private_hf_env() -> bool:
    return str(os.environ.get("SHARERUA_ALLOW_PRIVATE_HF") or "").strip().lower() in {"1", "true", "yes"}


def _hf_headers(hf_token: str | None = None) -> dict[str, str]:
    headers = {"User-Agent": "sharerua-audit/0.1"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    return headers


def _fetch_hf_tree(
    url: str,
    timeout: int = 15,
    max_pages: int = 20,
    hf_token: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch a Hugging Face Hub /tree endpoint, following Link rel='next' pagination when present."""
    items: list[dict[str, Any]] = []
    next_url: str | None = url
    pages = 0
    headers = _hf_headers(hf_token)
    while next_url and pages < max_pages:
        req = urllib.request.Request(next_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            page_data = json.loads(resp.read().decode("utf-8"))
            if isinstance(page_data, list):
                items.extend(x for x in page_data if isinstance(x, dict))
            link_hdr = resp.headers.get("Link") if getattr(resp, "headers", None) else None
        next_url = None
        if isinstance(link_hdr, str):
            m = NEXT_LINK_RE.search(link_hdr)
            if m:
                next_url = m.group(1)
        pages += 1
    return items


def verify_hf_remote(
    hf_dataset_id: str,
    expected_rollouts_sha256: str | None,
    errors: list[str],
    warnings: list[str],
    expected_parquet_shards: list[dict[str, Any]] | None = None,
    storage_format: str | None = None,
    hf_token: str | None = None,
    allow_private_hf: bool = False,
    hf_revision: str | None = None,
) -> dict[str, Any]:
    """Verify public accessibility and LFS SHA256 of Parquet shards (or legacy rollouts.jsonl / custom_adapter) on HF Hub."""
    preview_name = hf_preview_filename(hf_dataset_id)
    resolved_fmt = storage_format or ("parquet" if expected_parquet_shards else "jsonl_frames")
    expect_parquet = resolved_fmt == "parquet" and bool(expected_parquet_shards)
    is_custom_adapter = resolved_fmt == "custom_adapter"
    resolved_rev = (hf_revision or "").strip() or "main"
    is_pinned_sha = bool(re.fullmatch(r"[0-9a-f]{40}", resolved_rev))
    resolved_token = _resolve_hf_token(hf_token)
    headers = _hf_headers(resolved_token)
    result: dict[str, Any] = {
        "checked": True,
        "hf_dataset_id": hf_dataset_id,
        "hf_revision": resolved_rev,
        "pinned_revision": is_pinned_sha,
        "remote_main_sha": None,
        "upstream_updated": False,
        "storage_format": resolved_fmt,
        "reachable": False,
        "is_public": False,
        "private_allowed_by_staging": False,
        "rollouts_jsonl_found": False,
        "rollouts_sha256_match": None,
        "parquet_shards_expected": len(expected_parquet_shards or []) if expect_parquet else 0,
        "parquet_shards_found": 0,
        "parquet_sha256_match": None,
        "review_html_found": None,
        "tree_inspected": False,
    }
    meta_url = f"https://huggingface.co/api/datasets/{hf_dataset_id}"
    tree_url = f"https://huggingface.co/api/datasets/{hf_dataset_id}/tree/{resolved_rev}"
    data_tree_url = f"https://huggingface.co/api/datasets/{hf_dataset_id}/tree/{resolved_rev}/data?recursive=true"

    try:
        req = urllib.request.Request(meta_url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        result["reachable"] = True
        result["is_public"] = not bool(meta.get("private", False))
        remote_main_sha = str(meta.get("sha") or "").strip() or None
        result["remote_main_sha"] = remote_main_sha
        if is_pinned_sha and remote_main_sha and remote_main_sha != resolved_rev:
            result["upstream_updated"] = True
            warnings.append(
                f"HF repo '{hf_dataset_id}' main branch ({remote_main_sha[:12]}) has newer commits than pinned "
                f"hf_revision ({resolved_rev[:12]}); audited snapshot remains verified."
            )
        if not result["is_public"]:
            if allow_private_hf:
                result["private_allowed_by_staging"] = True
                warnings.append(
                    f"HF repo '{hf_dataset_id}' is currently private (allowed in internal pre-launch staging; "
                    "switch to public before public release)"
                )
            else:
                errors.append(f"HF repo '{hf_dataset_id}' is marked private; must be open-source public")
    except urllib.error.HTTPError as exc:
        errors.append(f"HF dataset '{hf_dataset_id}' HTTP {exc.code}: ensure it is uploaded and public")
        return result
    except Exception as exc:
        warnings.append(f"Could not reach Hugging Face API ({exc}); rerun with network access")
        return result

    try:
        tree = _fetch_hf_tree(tree_url, timeout=15, hf_token=resolved_token)
        files_by_path = {item.get("path"): item for item in tree if isinstance(item, dict)}

        if is_custom_adapter:
            if not files_by_path:
                errors.append(f"HF repo '{hf_dataset_id}' appears empty")
            result["review_html_found"] = preview_name in files_by_path
        elif expect_parquet:
            shard_roots = sorted(
                {
                    str(s.get("path") or "").split("/", 1)[0]
                    for s in (expected_parquet_shards or [])
                    if "/" in str(s.get("path") or "")
                }
            )
            data_by_path: dict[str, dict[str, Any]] = dict(files_by_path)
            if not shard_roots and "data" in files_by_path:
                shard_roots = ["data"]
            missing_roots = [r for r in shard_roots if r not in files_by_path]
            if shard_roots == ["data"] and missing_roots:
                errors.append(f"HF repo '{hf_dataset_id}' is missing 'data/' directory for declared Parquet shards")
            else:
                for root_dir in shard_roots:
                    if root_dir not in files_by_path:
                        continue
                    sub_tree_url = f"https://huggingface.co/api/datasets/{hf_dataset_id}/tree/{resolved_rev}/{root_dir}?recursive=true"
                    sub_tree = _fetch_hf_tree(sub_tree_url, timeout=15, hf_token=resolved_token)
                    for item in sub_tree:
                        if isinstance(item, dict) and item.get("path"):
                            data_by_path[str(item["path"])] = item
                found_count = 0
                lfs_checked = 0
                lfs_all_match = True
                for shard in expected_parquet_shards or []:
                    spath = str(shard.get("path") or "")
                    expected_sha = str(shard.get("sha256") or "")
                    if spath not in data_by_path:
                        errors.append(f"HF repo '{hf_dataset_id}' is missing declared Parquet shard '{spath}'")
                        lfs_all_match = False
                        continue
                    found_count += 1
                    remote_sha = (data_by_path[spath].get("lfs") or {}).get("oid")
                    if remote_sha and expected_sha:
                        lfs_checked += 1
                        if remote_sha != expected_sha:
                            lfs_all_match = False
                            errors.append(
                                f"HF Parquet shard '{spath}' LFS SHA256 ({remote_sha[:12]}...) does not match "
                                f"validation_report.json ({expected_sha[:12]}...)"
                            )
                result["parquet_shards_found"] = found_count
                if found_count == len(expected_parquet_shards or []):
                    result["parquet_sha256_match"] = lfs_all_match if lfs_checked > 0 else None
                    if lfs_checked == 0:
                        warnings.append(
                            "HF Parquet shard(s) stored as regular Git blobs (non-LFS); LFS OID comparison skipped"
                        )
                else:
                    result["parquet_sha256_match"] = False
            if "rollouts.jsonl" in files_by_path or "frames" in files_by_path:
                warnings.append(
                    f"HF repo '{hf_dataset_id}' mixes loose rollouts.jsonl/frames alongside data/*.parquet; "
                    "keep only data/*.parquet in the HF repo so Dataset Viewer loads cleanly"
                )
            result["review_html_found"] = preview_name in files_by_path
            if not result["review_html_found"]:
                errors.append(f"HF repo '{hf_dataset_id}' must contain root '{preview_name}'")
            if "contract.json" not in files_by_path:
                warnings.append(f"HF repo '{hf_dataset_id}' is missing contract.json (recommended at repo root)")
        else:
            if "rollouts.jsonl" not in files_by_path:
                errors.append(f"HF repo '{hf_dataset_id}' does not contain root 'rollouts.jsonl'")
            else:
                result["rollouts_jsonl_found"] = True
                item = files_by_path["rollouts.jsonl"]
                remote_sha = (item.get("lfs") or {}).get("oid")
                if remote_sha and expected_rollouts_sha256:
                    matches = remote_sha == expected_rollouts_sha256
                    result["rollouts_sha256_match"] = matches
                    result["remote_rollouts_lfs_sha256"] = remote_sha
                    if not matches:
                        errors.append(
                            f"HF rollouts.jsonl LFS SHA256 ({remote_sha[:12]}...) does not match "
                            f"validation_report.json ({expected_rollouts_sha256[:12]}...)"
                        )
                elif not remote_sha:
                    warnings.append(
                        "HF rollouts.jsonl is stored as regular Git blob (non-LFS); LFS OID comparison skipped"
                    )
            result["review_html_found"] = preview_name in files_by_path
            if not result["review_html_found"]:
                errors.append(f"HF repo '{hf_dataset_id}' must contain root '{preview_name}'")
            if "contract.json" not in files_by_path:
                warnings.append(f"HF repo '{hf_dataset_id}' is missing contract.json (recommended at repo root)")
        result["tree_inspected"] = True
    except Exception as exc:
        warnings.append(f"Could not inspect HF file tree for '{hf_dataset_id}': {exc}")

    return result


def _check_receipt_consistency(
    contrib_dir: Path, report: dict[str, Any], errors: list[str], warnings: list[str]
) -> None:
    """Check that validation_report.json belongs to the committed files and is not self-contradictory."""
    hashes = report.get("hashes") if isinstance(report.get("hashes"), dict) else {}
    for fname, key, problems in (
        ("contract.json", "contract_json_sha256", errors),
        ("submission.json", "submission_json_sha256", warnings),
    ):
        path = contrib_dir / fname
        if not path.exists():
            continue
        recorded = hashes.get(key)
        if not recorded:
            warnings.append(f"validation_report.json does not record the SHA256 of {fname}; regenerate it with pack-submission")
        elif recorded != hashlib.sha256(path.read_bytes()).hexdigest():
            problems.append(f"{fname} was changed after validation_report.json was generated; rerun pack-submission")
    stats = report.get("stats") if isinstance(report.get("stats"), dict) else {}
    if int(stats.get("unique_layouts") or 0) > int(stats.get("episodes") or 0):
        errors.append("validation_report.json reports more unique layouts than episodes")


def audit_contribution(
    contrib_dir: Path,
    repo_root: Path,
    verify_hf: bool = False,
    review_html_path: Path | None = None,
    hf_token: str | None = None,
    allow_private_hf: bool | None = None,
    verify_content: bool = False,
) -> dict[str, Any]:
    """Audit a contributions/<slug>/ directory for PR review.

    verify_content (needs verify_hf) also checks the reported counts against the data files hosted on Hugging Face.
    """
    contrib_dir = contrib_dir.resolve()
    repo_root = repo_root.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    required = ("submission.json", "contract.json", "validation_report.json")
    for fname in required:
        if not (contrib_dir / fname).exists():
            errors.append(f"Missing required PR artifact: {fname}")

    total_bytes = sum(f.stat().st_size for f in contrib_dir.rglob("*") if f.is_file())
    if total_bytes > MAX_CONTRIB_DIR_BYTES:
        errors.append(
            f"Contribution directory size ({total_bytes / (1024*1024):.2f} MiB) exceeds 1 MiB Git limit; "
            "keep raw frames/videos and the preview HTML on Hugging Face only"
        )

    html_files = [f for f in contrib_dir.rglob("*.html") if f.is_file()]
    if html_files:
        names = ", ".join(str(f.relative_to(contrib_dir)) for f in html_files)
        errors.append(
            f"Move the preview HTML ({names}) out of the contribution directory and link the hosted preview in the PR."
        )

    forbidden_exts = {".mp4", ".tar", ".gz", ".zip", ".parquet", ".hdf5", ".h5", ".pt", ".safetensors", ".html"}
    for f in contrib_dir.rglob("*"):
        if f.is_file() and f.suffix.lower() in forbidden_exts and f.suffix.lower() != ".html":
            errors.append(f"Forbidden binary/archive file in Git PR directory: {f.name}")

    submission: dict[str, Any] = {}
    contract: dict[str, Any] = {}
    report: dict[str, Any] = {}

    if (contrib_dir / "submission.json").exists():
        try:
            submission = json.loads((contrib_dir / "submission.json").read_text(encoding="utf-8"))
            validate_submission(submission, errors, warnings)
            if submission.get("slug") != contrib_dir.name:
                errors.append(
                    f"Directory name '{contrib_dir.name}' must match submission.json slug '{submission.get('slug')}'"
                )
            hf_id = str(submission.get("hf_dataset_id", ""))
            if "/" not in hf_id or hf_id.startswith("/") or hf_id.endswith("/"):
                errors.append(
                    f"submission.json: hf_dataset_id '{hf_id}' must be '<org-or-user>/<dataset-repo>'"
                )
            if submission.get("review_html_path") and not submission.get("is_example", False):
                errors.append(
                    "submission.json: 'review_html_path' is only permitted for official examples (is_example: true)"
                )
            if not submission.get("is_example", False):
                if submission.get("in_sharerua_collection") is True:
                    errors.append(
                        "submission.json: 'in_sharerua_collection' is a maintainer-only status recorded in "
                        "registry/verified.json on merge; remove it from your PR submission"
                    )
                if str(submission.get("superseded_by") or "").strip():
                    errors.append(
                        "submission.json: 'superseded_by' is a maintainer-only status recorded in "
                        "registry/verified.json on merge; remove it from your PR submission"
                    )
        except json.JSONDecodeError as exc:
            errors.append(f"submission.json: invalid JSON ({exc})")

    declared_cameras: list[str] = []
    if (contrib_dir / "contract.json").exists():
        try:
            contract = json.loads((contrib_dir / "contract.json").read_text(encoding="utf-8"))
            declared_cameras = validate_contract(contract, errors, warnings)
        except json.JSONDecodeError as exc:
            errors.append(f"contract.json: invalid JSON ({exc})")

    if (contrib_dir / "validation_report.json").exists():
        try:
            report = json.loads((contrib_dir / "validation_report.json").read_text(encoding="utf-8"))
            if report.get("status") != "PASS":
                errors.append(f"validation_report.json status is {report.get('status')!r}, expected 'PASS'")
            if int(report.get("stats", {}).get("episodes", 0)) <= 0:
                errors.append("validation_report.json reports 0 episodes")
            _check_receipt_consistency(contrib_dir, report, errors, warnings)
        except json.JSONDecodeError as exc:
            errors.append(f"validation_report.json: invalid JSON ({exc})")

    # Cross-check against registry/ & existing contributions (Wave-1 cap + parallel lane coexistence)
    wishlist: dict[str, Any] = {}
    bench_target_episodes = 0
    bench_max_lanes = 0
    wave1_policy: dict[str, Any] = {"contributor_cap": 50, "max_episodes_per_layout": 10}
    if registry_exists(repo_root):
        wishlist = load_registry(repo_root)
        if isinstance(wishlist.get("wave1_policy"), dict):
            wave1_policy = {**wave1_policy, **wishlist["wave1_policy"]}
        benchmarks_by_id = {b["id"]: b for b in wishlist.get("benchmarks", [])}
        bid = str(submission.get("benchmark_id", ""))
        if bid in benchmarks_by_id:
            bench_target_episodes = int(benchmarks_by_id[bid].get("target_episodes", 0))
            bench_max_lanes = int(benchmarks_by_id[bid].get("wave1_max_lanes", 0))
            b_cd = benchmarks_by_id[bid].get("collection_details") or {}
            if b_cd.get("max_episodes_per_layout"):
                wave1_policy["max_episodes_per_layout"] = int(b_cd["max_episodes_per_layout"])
        elif bid and not bid.startswith("custom_"):
            warnings.append(
                f"benchmark_id '{bid}' is not in registry/benchmarks/ (use a registered ID or 'custom_<name>')"
            )

    def _lane_key(sub: dict[str, Any]) -> tuple[str, str, str, str]:
        dm = sub.get("dataset_meta") if isinstance(sub.get("dataset_meta"), dict) else {}
        origin = str(dm.get("data_origin") or sub.get("source_track") or "other").strip().lower()
        method = str(dm.get("rollout_method") or dm.get("policy_or_agent") or dm.get("harness") or "unspecified").strip().lower()
        cot = str(dm.get("cot_pattern") or sub.get("cot_source") or "none").strip().lower()
        tier = str(dm.get("outcome_tier") or "success_complete").strip().lower()
        return (origin, method, cot, tier)

    cand_lane = _lane_key(submission)
    cand_bid = str(submission.get("benchmark_id", ""))
    cand_eps = int(report.get("stats", {}).get("episodes", 0))
    is_example = bool(submission.get("is_example", False))
    parallel_peers: list[dict[str, Any]] = []
    overlapping_peers: list[dict[str, Any]] = []
    existing_bench_eps = 0
    existing_wave1_contributors: set[str] = set()
    verified_entries = load_verified_registry(repo_root).get("entries", {})
    contribs_root = repo_root / "contributions"
    if contribs_root.exists():
        for peer_dir in sorted(contribs_root.iterdir()):
            if not peer_dir.is_dir() or peer_dir.name.startswith("_") or peer_dir.name.startswith("."):
                continue
            if peer_dir.resolve() == contrib_dir:
                continue
            p_sub_file = peer_dir / "submission.json"
            if not p_sub_file.exists():
                continue
            try:
                p_sub = json.loads(p_sub_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            p_slug = str(p_sub.get("slug") or peer_dir.name)
            p_cert = verified_entries.get(p_slug) if isinstance(verified_entries.get(p_slug), dict) else {}
            if p_sub.get("is_example", False) or str(p_cert.get("superseded_by") or "").strip():
                continue
            p_rep_file = peer_dir / "validation_report.json"
            p_eps = 0
            if p_rep_file.exists():
                try:
                    p_eps = int(json.loads(p_rep_file.read_text(encoding="utf-8")).get("stats", {}).get("episodes", 0))
                except json.JSONDecodeError:
                    p_eps = 0
            for person in p_sub.get("contributors", []):
                ckey = str(person.get("github") or person.get("hf") or person.get("name") or "").strip().lower()
                if ckey:
                    existing_wave1_contributors.add(ckey)
            if str(p_sub.get("benchmark_id", "")) == cand_bid and cand_bid:
                existing_bench_eps += p_eps
                peer_lane = _lane_key(p_sub)
                peer_info = {
                    "slug": p_sub.get("slug", peer_dir.name),
                    "lane": f"{peer_lane[0]} / {peer_lane[1]} / {peer_lane[2]} / {peer_lane[3]}",
                    "episodes": p_eps,
                }
                if peer_lane == cand_lane:
                    overlapping_peers.append(peer_info)
                else:
                    parallel_peers.append(peer_info)

    if not is_example and overlapping_peers and submission.get("contribution_type") != "replacement_dataset":
        peer_slugs = ", ".join(p["slug"] for p in overlapping_peers)
        warnings.append(
            f"Same benchmark ({cand_bid}) + lane ({' / '.join(cand_lane)}) overlaps existing active contribution(s): "
            f"{peer_slugs}. Confirm this adds uncovered layouts/tasks (incremental) or use contribution_type='replacement_dataset' with supersedes."
        )
    projected_bench_eps = existing_bench_eps + (0 if is_example else cand_eps)
    projected_bench_lanes = len(parallel_peers) + len(overlapping_peers) + (0 if is_example else 1)
    if not is_example and bench_target_episodes > 0 and projected_bench_eps > bench_target_episodes:
        warnings.append(
            f"Wave-1 benchmark cap notice for '{cand_bid}': projected {projected_bench_eps:,} eps exceeds "
            f"Wave-1 target cap ({bench_target_episodes:,} eps); maintainer review needed to approve overflow."
        )
    if not is_example and bench_max_lanes > 0 and projected_bench_lanes > bench_max_lanes and submission.get("contribution_type") != "replacement_dataset":
        warnings.append(
            f"Wave-1 lane cap notice for '{cand_bid}': projected {projected_bench_lanes} lanes exceeds "
            f"Wave-1 slot cap ({bench_max_lanes} lanes); maintainer review needed to expand slots."
        )
    rep_stats = report.get("stats", {}) if isinstance(report.get("stats"), dict) else {}
    max_per_layout_val = int(rep_stats.get("max_episodes_per_layout", 0) or 0)
    layouts_over_cap = int(rep_stats.get("layouts_over_cap", 0) or 0)
    cap_limit = int(wave1_policy.get("max_episodes_per_layout", 10))
    if not is_example and (layouts_over_cap > 0 or max_per_layout_val > cap_limit):
        warnings.append(
            f"Per-layout cap (<= {cap_limit} trajectories/layout per method x CoT lane) exceeded "
            f"(max_episodes_per_layout={max_per_layout_val}, layouts_over_cap={layouts_over_cap})."
        )

    storage_format = str(
        report.get("storage_format") or ("parquet" if report.get("parquet_shards") else "jsonl_frames")
    )
    validation_scope = str(
        report.get("validation_scope") or ("sample_verified" if storage_format == "custom_adapter" else "full")
    )
    legacy_offline_direct_slugs = LEGACY_OFFLINE_DIRECT_ACTION_SLUGS
    dmeta_scope = submission.get("dataset_meta") if isinstance(submission.get("dataset_meta"), dict) else {}
    exec_paradigm_scope = str(
        dmeta_scope.get("execution_paradigm") or contract.get("execution_paradigm") or "direct_action"
    ).strip()
    source_track_scope = str(submission.get("source_track") or "").strip()
    cot_source_scope = str(submission.get("cot_source") or "none").strip()
    is_raw_offline_vla = (
        not is_example
        and source_track_scope == "offline_demo_converted"
        and cot_source_scope == "none"
        and exec_paradigm_scope in {"", "direct_action"}
    )
    if is_raw_offline_vla:
        if contrib_dir.name in legacy_offline_direct_slugs:
            rua_scope_status = "LEGACY_GRANDFATHERED"
            rua_scope_summary = "⚠️ Legacy action-only offline demo (grandfathered pre-policy)"
        else:
            rua_scope_status = "REJECTED_RAW_VLA"
            rua_scope_summary = "❌ Raw action-only VLA/teleop demo (rejected — requires keyframe CoT relabeling or native_agentic rollouts)"
            if storage_format == "custom_adapter":
                errors.append(
                    "Custom + Adapter (zero re-upload) is only for upstream Hugging Face repos that already host native RUA / agentic "
                    "trajectories (tool-calling, code-as-policy, CLI agent, or multi-turn reasoning), not raw VLA / LeRobot demonstration repos. "
                    "Please relabel keyframes with grounded visual reasoning (cot_source='retrospective_synthetic', see datakit/skills/3-keyframe-rationale/SKILL.md) "
                    "and publish the relabeled RUA dataset as Parquet Standard."
                )
            elif not any("not raw action-only VLA/teleop demos" in e for e in errors):
                errors.append(
                    "ShareRUA collects multi-turn Robot-Use Agent (RUA) trajectories, not raw action-only VLA/teleop demos. "
                    "Offline demonstrations (source_track='offline_demo_converted') must include keyframe relabeling with grounded visual reasoning "
                    "(cot_source='retrospective_synthetic', see datakit/skills/3-keyframe-rationale/SKILL.md), or come from native closed-loop agentic rollouts (source_track='native_agentic')."
                )
    elif source_track_scope == "native_agentic":
        rua_scope_status = "PASS_NATIVE_AGENTIC"
        rua_scope_summary = f"✅ Native Agentic RUA (`{exec_paradigm_scope}`, `cot_source={cot_source_scope}`)"
    else:
        rua_scope_status = "PASS_OFFLINE_COT"
        rua_scope_summary = f"✅ Offline Relabeled RUA (`{exec_paradigm_scope}`, `cot_source={cot_source_scope}`)"
    if storage_format == "custom_adapter":
        adapter_name = str(report.get("adapter_script") or "converter.py")
        if not (contrib_dir / adapter_name).exists():
            errors.append(
                f"Custom + Adapter submission must include reproducible '{adapter_name}' inside contributions/{contrib_dir.name}/"
            )
        dmeta_obj = submission.get("dataset_meta") if isinstance(submission.get("dataset_meta"), dict) else {}
        if not isinstance(dmeta_obj.get("declared_total_episodes"), int) or dmeta_obj.get("declared_total_episodes", 0) < 1:
            warnings.append(
                "Custom + Adapter submission omits dataset_meta.declared_total_episodes; set it to the full upstream "
                "episode count so the ShareRUA Hub displays both the full source scale and the sample-verified count."
            )
    elif not is_example and storage_format != "parquet":
        n_imgs = int(rep_stats.get("unique_images_decoded", 0) or 0)
        if n_imgs >= 2000:
            warnings.append(
                f"Dataset uses legacy loose frames/ layout ({n_imgs:,} images). This is accepted, "
                "but repacking into Hugging Face Parquet shards (`pack_submission.py --format parquet`) "
                "is strongly recommended to avoid HF loose-file overhead and enable streaming / Dataset Viewer."
            )

    coexistence_check = {
        "candidate_lane": {
            "data_origin": cand_lane[0],
            "rollout_method": cand_lane[1],
            "cot_pattern": cand_lane[2],
            "outcome_tier": cand_lane[3],
        },
        "status": (
            "REPLACEMENT"
            if submission.get("contribution_type") == "replacement_dataset"
            else ("POTENTIAL_OVERLAP" if overlapping_peers else "PARALLEL_NON_CONFLICTING")
        ),
        "parallel_peers": parallel_peers,
        "overlapping_peers": overlapping_peers,
        "wave1_benchmark_episodes_existing": existing_bench_eps,
        "wave1_benchmark_episodes_projected": projected_bench_eps,
        "wave1_benchmark_cap": bench_target_episodes,
        "wave1_benchmark_lanes_projected": projected_bench_lanes,
        "wave1_benchmark_max_lanes": bench_max_lanes,
        "wave1_contributors_existing": len(existing_wave1_contributors),
        "wave1_contributor_cap": int(wave1_policy.get("contributor_cap", 50)),
        "max_episodes_per_layout": max_per_layout_val,
        "layout_cap_limit": cap_limit,
    }

    resolved_token = _resolve_hf_token(hf_token)
    resolved_allow_private = _allow_private_hf_env() if allow_private_hf is None else bool(allow_private_hf)
    hf_check: dict[str, Any] = {"checked": False}
    hf_id = str(submission.get("hf_dataset_id", ""))
    hf_rev = str(submission.get("hf_revision") or "").strip() or "main"
    preview_name = hf_preview_filename(hf_id)
    if verify_hf and preview_name and not is_example:
        expected_sha = (report.get("hashes") or {}).get("rollouts_jsonl_sha256")
        expected_shards = report.get("parquet_shards") if storage_format == "parquet" else None
        hf_check = verify_hf_remote(
            hf_id,
            expected_sha,
            errors,
            warnings,
            expected_parquet_shards=expected_shards if isinstance(expected_shards, list) else None,
            storage_format=storage_format,
            hf_token=resolved_token,
            allow_private_hf=resolved_allow_private,
            hf_revision=hf_rev,
        )

    content_check: dict[str, Any] = {"checked": False}
    if hf_check.get("checked"):
        if not verify_content:
            warnings.append(
                "Reported volume is the contributor's own count; rerun with --verify-content to check it against the hosted data"
            )
        elif not hf_check.get("reachable") or not hf_check.get("tree_inspected"):
            errors.append("Hugging Face could not be fully checked, so the reported volume is unverified; rerun the audit")
        else:
            content_check = verify_hf_content(
                hf_id,
                hf_rev,
                report,
                contract,
                submission,
                errors,
                warnings,
                storage_format=storage_format,
                hf_token=resolved_token,
            )

    review_summary: dict[str, Any] = {}
    if review_html_path is not None:
        rpath = review_html_path.resolve()
        if not rpath.exists():
            errors.append(f"--review-html path not found: {rpath}")
        elif preview_name and not is_example and rpath.name != preview_name:
            errors.append(f"Preview HTML must be named '{preview_name}' (got '{rpath.name}')")
        else:
            html_text = rpath.read_text(encoding="utf-8", errors="replace")
            review_summary = inspect_review_html(html_text, declared_cameras, errors, warnings, str(rpath.name))
    elif is_example and submission.get("review_html_path"):
        rpath = (repo_root / str(submission["review_html_path"])).resolve()
        if not rpath.exists():
            errors.append(f"Example review_html_path not found: {submission['review_html_path']}")
        else:
            html_text = rpath.read_text(encoding="utf-8", errors="replace")
            review_summary = inspect_review_html(
                html_text, declared_cameras, errors, warnings, str(submission["review_html_path"])
            )
    elif verify_hf and preview_name and not is_example:
        if hf_check.get("review_html_found") is True or (
            storage_format != "custom_adapter" and hf_check.get("review_html_found") is not False
        ):
            resolve_url = f"https://huggingface.co/datasets/{hf_id}/resolve/{hf_rev}/{preview_name}"
            try:
                req = urllib.request.Request(resolve_url, headers=_hf_headers(resolved_token))
                with urllib.request.urlopen(req, timeout=20) as resp:
                    html_text = resp.read().decode("utf-8", errors="replace")
                review_summary = inspect_review_html(html_text, declared_cameras, errors, warnings, resolve_url)
            except Exception as exc:
                errors.append(f"HF repo '{hf_id}' is missing or cannot serve root '{preview_name}' ({exc})")
        elif storage_format == "custom_adapter":
            warnings.append(
                f"HF repo '{hf_id}' does not yet contain root preview HTML '{preview_name}'. "
                "Without it, the ShareRUA Hub card cannot display an interactive 'Preview' button. "
                f"Please generate a lightweight 5-episode sample preview (`python3 datakit/scripts/build_review.py <sample_dir> --max-episodes 5 --out {preview_name}`) "
                f"and either upload just `{preview_name}` to the HF repo root (`hf upload {hf_id} {preview_name} {preview_name} --repo-type dataset`, zero data re-upload) "
                "or attach/link it directly on the PR page (do not commit `.html` into Git; reviewers can also audit locally with `--review-html`)."
            )
    else:
        warnings.append("To inspect the preview, rerun with --verify-hf or pass a local HTML file with --review-html.")

    hf_review_url = (
        hf_preview_download_url(hf_id, hf_rev)
        if preview_name and not is_example and (storage_format != "custom_adapter" or hf_check.get("review_html_found") is True)
        else None
    )

    status = "PASS" if not errors else "FAIL"
    return {
        "status": status,
        "slug": contrib_dir.name,
        "title": submission.get("title", contrib_dir.name),
        "benchmark_id": submission.get("benchmark_id"),
        "contribution_type": submission.get("contribution_type", "new_dataset"),
        "source_track": submission.get("source_track"),
        "storage_format": storage_format,
        "validation_scope": validation_scope,
        "dataset_split": submission.get("dataset_split") or ("example" if is_example else ("train" if submission.get("training_eligible", True) else "eval")),
        "outcome_tier": str((submission.get("dataset_meta") or {}).get("outcome_tier") or ""),
        "outcome_tier_counts": (report.get("stats") or {}).get("outcome_tier_counts") or {},
        "hf_dataset_id": hf_id,
        "hf_revision": hf_rev,
        "hf_review_url": hf_review_url,
        "preview_filename": preview_name,
        "size_mib": round(total_bytes / (1024 * 1024), 3),
        "reported_episodes": report.get("stats", {}).get("episodes", 0),
        "reported_supervised_turns": report.get("stats", {}).get("supervised_turns", 0),
        "rua_scope_check": {"status": rua_scope_status, "summary": rua_scope_summary},
        "coexistence_and_quota": coexistence_check,
        "review_html": review_summary,
        "hf_remote_verification": hf_check,
        "content_verification": content_check,
        "errors": errors,
        "warnings": warnings,
    }


def format_audit_markdown(audit: dict[str, Any]) -> str:
    icon = "✅" if audit["status"] == "PASS" else "❌"
    hf_id = audit.get("hf_dataset_id") or "-"
    hf_review_url = audit.get("hf_review_url")
    preview_name = audit.get("preview_filename") or hf_preview_filename(hf_id)
    fmt = audit.get("storage_format") or "jsonl_frames"
    fmt_label = (
        "Parquet Standard"
        if fmt == "parquet"
        else ("Custom + Adapter (sample_verified)" if fmt == "custom_adapter" else "JSONL Compatible")
    )
    lines = [
        f"### {icon} ShareRUA PR Audit: `{audit['slug']}` ({audit['status']})",
        "",
        f"- **Title**: {audit.get('title')}",
        f"- **Benchmark**: `{audit.get('benchmark_id')}` · **Track**: `{audit.get('source_track')}` · **Type**: `{audit.get('contribution_type')}` · **Split**: `{audit.get('dataset_split', '-')}` · **Format Tier**: `{fmt_label}`",
        f"- **Contributor HF Repo**: [`{hf_id}`](https://huggingface.co/datasets/{hf_id})",
    ]
    rua_scope = audit.get("rua_scope_check") or {}
    if rua_scope.get("summary"):
        lines.append(f"- **RUA Scope Check**: {rua_scope['summary']}")
    if audit.get("outcome_tier"):
        ot_counts = audit.get("outcome_tier_counts") or {}
        ot_detail = ""
        if ot_counts.get("success_complete") or ot_counts.get("goal_directed_partial"):
            ot_detail = f" (`success_complete={ot_counts.get('success_complete', 0)}`, `goal_directed_partial={ot_counts.get('goal_directed_partial', 0)}`)"
        lines.append(f"- **Outcome Tier**: `{audit['outcome_tier']}`{ot_detail}")
    if hf_review_url:
        lines.append(f"- **HF preview**: [`{preview_name}`]({hf_review_url})")
    elif fmt == "custom_adapter" and preview_name:
        lines.append(
            f"- **HF preview**: ⚠️ Missing `{preview_name}` at HF repo root — please generate a 5-episode sample HTML with `build_review.py` and upload it to HF root (for the portal Preview button) or attach it to the PR page for review (do not commit `.html` to Git)."
        )
    lines.extend(
        [
            f"- **Reported Volume**: `{audit.get('reported_episodes')}` episodes · `{audit.get('reported_supervised_turns')}` supervised turns",
            f"- **PR Git Footprint**: `{audit.get('size_mib')} MiB` (limit `1.0 MiB`, no `.html` committed)",
        ]
    )
    coex = audit.get("coexistence_and_quota") or {}
    if coex:
        lane = coex.get("candidate_lane") or {}
        lines.append(
            f"- **Rollout Lane & Coexistence**: `{lane.get('data_origin')}` / `{lane.get('rollout_method')}` / `{lane.get('cot_pattern')}` "
            f"→ **`{coex.get('status')}`** (parallel peers on benchmark: `{len(coex.get('parallel_peers', []))}`, "
            f"max/layout: `{coex.get('max_episodes_per_layout', 0)}` / `{coex.get('layout_cap_limit', 10)}`)"
        )
        if coex.get("wave1_benchmark_cap"):
            lines.append(
                f"- **Wave-1 Benchmark Cap**: `{coex.get('wave1_benchmark_episodes_projected')}` / `{coex.get('wave1_benchmark_cap')}` eps "
                f"(Wave-1 contributors: `{coex.get('wave1_contributors_existing')}` / `{coex.get('wave1_contributor_cap')}`)"
            )
    if audit.get("review_html"):
        lines.append(
            f"- **Audited preview**: `{audit['review_html'].get('embedded_episodes', 0)}` sampled episodes "
            f"(source: `{audit['review_html'].get('source', '-')}`)"
        )
    hf = audit.get("hf_remote_verification", {})
    if hf.get("checked"):
        rev_label = hf.get("hf_revision") or "main"
        rev_short = rev_label[:12] if len(rev_label) == 40 else rev_label
        rev_suffix = f", rev=`{rev_short}`"
        if hf.get("upstream_updated") and hf.get("remote_main_sha"):
            rev_suffix += f" (upstream `main` @ `{str(hf['remote_main_sha'])[:12]}`)"
        if hf.get("storage_format") == "custom_adapter":
            lines.append(
                f"- **HF Remote Check**: reachable=`{hf.get('reachable')}`, public=`{hf.get('is_public')}`{rev_suffix}, "
                f"mode=`Custom + Adapter` (zero re-upload), `{preview_name}`=`{hf.get('review_html_found')}`"
            )
        elif hf.get("storage_format") == "parquet":
            sha_note = (
                "LFS SHA256 verified ✓"
                if hf.get("parquet_sha256_match") is True
                else ("LFS SHA256 MISMATCH ✕" if hf.get("parquet_sha256_match") is False else "blob checked")
            )
            lines.append(
                f"- **HF Remote Check**: reachable=`{hf.get('reachable')}`, public=`{hf.get('is_public')}`{rev_suffix}, "
                f"parquet_shards=`{hf.get('parquet_shards_found')}/{hf.get('parquet_shards_expected')}` ({sha_note}), "
                f"`{preview_name}`=`{hf.get('review_html_found')}`"
            )
        else:
            sha_note = (
                "LFS SHA256 verified ✓"
                if hf.get("rollouts_sha256_match") is True
                else ("LFS SHA256 MISMATCH ✕" if hf.get("rollouts_sha256_match") is False else "blob checked")
            )
            lines.append(
                f"- **HF Remote Check**: reachable=`{hf.get('reachable')}`, public=`{hf.get('is_public')}`{rev_suffix}, "
                f"rollouts.jsonl=`{hf.get('rollouts_jsonl_found')}` ({sha_note}), `{preview_name}`=`{hf.get('review_html_found')}`"
            )
    content = audit.get("content_verification") or {}
    if content.get("checked"):
        lines.append(
            f"- **Hosted Data Check**: {'verified ✓' if content.get('ok') else 'FAILED ✕'} "
            f"`{content.get('rows', '-')}` episode rows · `{content.get('supervised_turns', '-')}` supervised turns counted on Hugging Face"
            + (f"; `{content['sampled_rows']}` randomly sampled row(s) re-validated" if "sampled_rows" in content else "")
        )
    if audit["errors"]:
        lines.append("\n#### Blocking Errors")
        lines.extend(f"- ❌ {e}" for e in audit["errors"])
    if audit["warnings"]:
        lines.append("\n#### Warnings / Reviewer Notes")
        lines.extend(f"- ⚠️ {w}" for w in audit["warnings"])
    if audit["status"] == "PASS":
        lines.append(
            "\n#### Maintainer Post-Merge Action\n"
            "- [ ] Spot-check the sampled trajectories in the interactive HTML preview\n"
            f"- [ ] Add `https://huggingface.co/datasets/{hf_id}` to the official **[Hugging Face `shareRUA` Collection](https://huggingface.co/shareRUA)**"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="audit_pr.py",
        description="Maintainer & CI audit of a contributions/<slug>/ PR directory (and optional remote HF repo check).",
    )
    parser.add_argument("target", type=str, help="Path to contributions/<slug> or slug name")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Path to the shareRUA git repository root",
    )
    parser.add_argument("--verify-hf", action="store_true", help="Verify contributor HF dataset is public and matches LFS SHA256")
    parser.add_argument(
        "--verify-content",
        action="store_true",
        help="With --verify-hf, also count episodes and supervised turns in the hosted data and re-validate a random sample (needs pyarrow and Pillow for Parquet)",
    )
    parser.add_argument(
        "--allow-private-hf",
        action="store_true",
        help="Downgrade private HF repo check from error to warning for internal pre-launch staging (also enabled by SHARERUA_ALLOW_PRIVATE_HF=true; reads HF_TOKEN from env)",
    )
    parser.add_argument(
        "--review-html",
        type=Path,
        default=None,
        help="Optional local path to a downloaded or locally generated HTML preview",
    )
    parser.add_argument("--markdown", action="store_true", help="Output GitHub PR review summary in Markdown")
    args = parser.parse_args(argv)
    if args.verify_content and not args.verify_hf:
        parser.error("--verify-content requires --verify-hf")

    target_path = Path(args.target)
    if not target_path.exists():
        target_path = args.repo_root.resolve() / "contributions" / args.target
    if not target_path.exists():
        print(f"ERROR: Contribution directory not found: {target_path}", file=sys.stderr)
        return 1
    audit = audit_contribution(
        target_path,
        repo_root=args.repo_root,
        verify_hf=args.verify_hf,
        verify_content=args.verify_content,
        review_html_path=args.review_html,
        allow_private_hf=True if args.allow_private_hf else None,
    )
    if args.markdown:
        print(format_audit_markdown(audit), end="")
    else:
        print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0 if audit["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
