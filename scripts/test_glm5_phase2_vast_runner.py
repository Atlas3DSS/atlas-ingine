#!/usr/bin/env python3
"""Offline unit & control tests for scripts/glm5_phase2_vast_runner.py ($0.00 spend, no cloud calls)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shlex
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import glm5_phase2_vast_runner as vr  # noqa: E402

EXPECTED_MAYA_XS_MANIFEST_SHA256 = vr.load_pinned_profile(
    REPO_ROOT / vr.DEFAULT_PIN_JSON_REL, "maya_xs_iq1_s"
)["expected_manifest_sha256"]


def _make_good_offer(**overrides):
    offer = {
        "id": 62447835,
        "public_ipaddr": "192.0.2.1",
        "machine_id": 900001,
        "host_id": 900002,
        "cpu_arch": "amd64",
        "verified": True,
        "verification": "verified",
        "external": None,
        "rentable": True,
        "rented": False,
        "num_gpus": 1,
        "gpu_name": "A100 SXM4",
        "gpu_ram": 81920,
        "cpu_ram": 128949,
        "disk_space": 546.0,
        "inet_down": 732.6,
        "inet_down_cost": 0.002604,
        "inet_up_cost": 0.003906,
        "dph_base": 0.9325,
        "storage_cost": 0.20,
        "compute_cap": 800,
        "cuda_max_good": 12.6,
        "duration": 86400.0,
        "geolocation": "Utah, US",
        "reliability": 0.998,
    }
    offer.update(overrides)
    return offer


def _make_valid_arm_reports():
    msha = EXPECTED_MAYA_XS_MANIFEST_SHA256
    esha = "b" * 64
    rsha = "c" * 64
    gsha = "d" * 64
    base = {
        "gate": "glm5_phase2_gate2",
        "mode": "maya-xs",
        "diagnostic_smoke": True,
        "diagnostic_passed": True,
        "qualified": False,
        "qualification_reason": "diagnostic_smoke_only_missing_external_phase2_contract",
        "checkpoint_pin_verified": True,
        "manifest_sha256": msha,
        "total_failures": 0,
        "stop_signal": 0,
        "suites": {
            "suite1_quant_parity": {"ran": True, "skipped": False, "passed": True},
            "suite2_tier_and_park": {"ran": True, "skipped": False, "passed": True},
            "suite3_real_model": {"ran": True, "skipped": False, "passed": True},
        },
        "throughput": {"generated_tokens": 64},
        "outputs": {
            "eval_logits_sha256": esha,
            "final_logit_row_sha256": rsha,
            "cold_greedy_tokens_sha256": gsha,
            "cross_arm_compared": False,
            "cross_arm_logits_match": False,
            "cross_arm_greedy_match": False,
        },
    }
    arm1 = json.loads(json.dumps(base))
    arm1["budget"] = {
        "vram_budget_enforced": True,
        "vram_preflight_fits": True,
        "vram_budget_limit_bytes": 76000 << 20,
        "vram_peak_bytes": 68000 << 20,
        "cache_on_off_greedy_equal": True,
        "cache_on_off_full_logits_bitwise_equal": True,
        "forced_multislice_all_hot_bitwise_equal": True,
        "forced_multislice_evictions": 12,
        "forced_multislice_reader_waits": 8,
        "constrained_tier_expected": False,
        "constrained_tier_verified": False,
        "hot_experts": 12096,
        "warm_experts": 0,
        "cold_experts": 0,
        "hot_hits": 5000,
    }
    arm2 = json.loads(json.dumps(base))
    arm2["budget"] = {
        "vram_budget_enforced": True,
        "vram_preflight_fits": True,
        "vram_budget_limit_bytes": 22000 << 20,
        "vram_peak_bytes": 20500 << 20,
        "cache_on_off_greedy_equal": True,
        "cache_on_off_full_logits_bitwise_equal": True,
        "forced_multislice_all_hot_bitwise_equal": True,
        "forced_multislice_evictions": 12,
        "forced_multislice_reader_waits": 8,
        "constrained_tier_expected": True,
        "constrained_tier_verified": True,
        "hot_experts": 2500,
        "warm_experts": 4500,
        "cold_experts": 5096,
        "hot_hits": 1000,
        "warm_hits": 400,
        "cold_hits": 100,
        "h2d_bytes": 67108864,
        "willneed_calls": 500,
        "evictions": 80,
        "reader_wait_events": 12,
    }
    arm2["outputs"]["cross_arm_compared"] = True
    arm2["outputs"]["cross_arm_logits_match"] = True
    arm2["outputs"]["cross_arm_greedy_match"] = True
    return arm1, arm2


def _make_remote_artifact_payloads(arm1=None, arm2=None):
    if arm1 is None or arm2 is None:
        arm1, arm2 = _make_valid_arm_reports()
    return {
        "/workspace/phase2/glm5_stage2a_maya_xs_allhot.json": json.dumps(arm1).encode("utf-8"),
        "/workspace/phase2/glm5_stage2a_maya_xs_22g.json": json.dumps(arm2).encode("utf-8"),
    }


class VastRunnerBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        key_dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(key_dir.cleanup)
        cls.test_identity = Path(key_dir.name) / "id_ed25519"
        cls.generate_identity(cls.test_identity)
        patcher = mock.patch.object(vr, "DEFAULT_SSH_IDENTITY_FILE", cls.test_identity)
        patcher.start()
        cls.addClassCleanup(patcher.stop)

    @staticmethod
    def generate_identity(path):
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(path)], check=True)

    def setUp(self):
        self.pin = vr.load_pinned_profile(REPO_ROOT / vr.DEFAULT_PIN_JSON_REL, "maya_xs_iq1_s")
        self.weights_bytes = int(self.pin["total_bytes"])
        self.assertEqual(self.weights_bytes, 73411389088)

    def _fake_show_ssh_keys_ok(self, pub_key: str | None = None, *, key_id: int = 2038286) -> vr.CmdResult:
        key_text = (
            pub_key if pub_key is not None else Path(f"{self.test_identity}.pub").read_text(encoding="utf-8")
        ).strip()
        return vr.CmdResult(
            0,
            json.dumps([{"id": key_id, "created_at": 1795491212.4, "deleted_at": None, "public_key": key_text}]),
            "",
        )

    def test_qualifying_low_ingress_budget_math(self):
        offer = _make_good_offer()
        b = vr.compute_contract_budget(
            offer,
            primary_weights_bytes=self.weights_bytes,
            hard_cap_usd=3.50,
            max_lifetime_minutes=60,
            disk_gb=200.0,
            other_ingress_gb=6.0,
            egress_gb=1.0,
            safety_buffer_usd=0.25,
            account_credit_usd=15.0,
        )
        self.assertTrue(b["accepted"], msg=str(b["reject_reasons"]))
        expected_disk_hr = 200.0 * 0.20 / 720.0
        expected_hr = 0.9325 + expected_disk_hr
        expected_in_gb = 73.411389088 + 6.0
        expected_in_usd = expected_in_gb * 0.002604
        expected_out_usd = 1.0 * 0.003906
        expected_all_in = expected_hr + expected_in_usd + expected_out_usd + 0.25
        self.assertAlmostEqual(b["disk_hourly_usd"], expected_disk_hr, places=8)
        self.assertAlmostEqual(b["hourly_usd"], expected_hr, places=8)
        self.assertAlmostEqual(b["ingress_usd"], expected_in_usd, places=8)
        self.assertAlmostEqual(b["egress_usd"], expected_out_usd, places=8)
        self.assertAlmostEqual(b["worst_case_all_in_usd"], expected_all_in, places=8)
        self.assertLessEqual(b["worst_case_all_in_usd"], 3.50)

    def test_rejects_40_per_tb_ingress_offer_like_61615827(self):
        expensive_dl = _make_good_offer(id=61615827, inet_down_cost=0.04, dph_base=0.80)
        b = vr.compute_contract_budget(
            expensive_dl,
            primary_weights_bytes=self.weights_bytes,
            hard_cap_usd=3.50,
            account_credit_usd=15.0,
        )
        self.assertFalse(b["accepted"])
        joined = " | ".join(b["reject_reasons"])
        self.assertIn("inet_down_cost", joined)
        self.assertIn("worst_case_all_in_usd", joined)

    def test_rejects_over_cap_or_insufficient_host_specs(self):
        over_cap = _make_good_offer(id=99001, dph_base=3.20)
        b1 = vr.compute_contract_budget(over_cap, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0)
        self.assertFalse(b1["accepted"])
        self.assertIn("hard_cap", " ".join(b1["reject_reasons"]))

        low_ram = _make_good_offer(id=99002, cpu_ram=64000)
        b2 = vr.compute_contract_budget(low_ram, primary_weights_bytes=self.weights_bytes)
        self.assertFalse(b2["accepted"])
        self.assertIn("cpu_ram", " ".join(b2["reject_reasons"]))

        slow_dl = _make_good_offer(id=99003, inet_down=200.0)
        b3 = vr.compute_contract_budget(slow_dl, primary_weights_bytes=self.weights_bytes)
        self.assertFalse(b3["accepted"])
        self.assertIn("est_download_min", " ".join(b3["reject_reasons"]))

        old_cuda = _make_good_offer(id=99004, cuda_max_good=12.4)
        b4 = vr.compute_contract_budget(old_cuda, primary_weights_bytes=self.weights_bytes)
        self.assertFalse(b4["accepted"])
        self.assertIn("cuda_max_good", " ".join(b4["reject_reasons"]))

    def test_cuda_target_selects_ubuntu2404_and_arch_suffixes(self):
        img80, arch80 = vr._select_cuda_target({"compute_cap": 800, "cuda_max_good": 12.6})
        self.assertEqual(img80, "nvidia/cuda:12.6.3-devel-ubuntu24.04")
        self.assertEqual(arch80, "80")

        img90, arch90 = vr._select_cuda_target({"compute_cap": 900, "cuda_max_good": 12.8})
        self.assertEqual(img90, "nvidia/cuda:12.8.1-devel-ubuntu24.04")
        self.assertEqual(arch90, "90a")

        img120, arch120 = vr._select_cuda_target({"compute_cap": 1200, "cuda_max_good": 13.0})
        self.assertEqual(img120, "nvidia/cuda:12.8.1-devel-ubuntu24.04")
        self.assertEqual(arch120, "120a")

    def test_tarball_completeness_and_maya_profile_pinning(self):
        inv1 = vr.build_reproducible_inventory(REPO_ROOT)
        inv2 = vr.build_reproducible_inventory(REPO_ROOT)
        self.assertEqual(inv1["source_bundle"]["sha256"], inv2["source_bundle"]["sha256"])
        self.assertEqual(inv1["source_bundle"]["byte_size"], inv2["source_bundle"]["byte_size"])
        self.assertTrue(inv1["pinned_files"][vr.DEPENDENCIES_CMAKE_REL]["present"])
        self.assertTrue(inv1["pinned_files"][vr.DEFAULT_PIN_JSON_REL]["present"])
        self.assertTrue(inv1["pinned_files"][vr.DEFAULT_TOOLS_TEMPLATE_REL]["present"])
        self.assertTrue(inv1["pinned_files"][vr.EXPERT_PROFILE_REL]["present"])
        self.assertEqual(
            inv1["pinned_files"][vr.EXPERT_PROFILE_REL]["sha256"],
            vr.EXPECTED_EXPERT_PROFILE_SHA256,
        )
        self.assertEqual(
            inv1["pinned_files"][vr.EXPERT_PROFILE_REL]["byte_size"],
            vr.EXPECTED_EXPERT_PROFILE_BYTES,
        )

        with tempfile.TemporaryDirectory() as td:
            tar_path = Path(td) / "bundle.tar.gz"
            vr.build_deterministic_source_tarball(REPO_ROOT, tar_path)
            with tarfile.open(tar_path, "r:gz") as tf:
                names = set(tf.getnames())
                self.assertIn("atlas-ingine-glm/native/CMakeLists.txt", names)
                self.assertIn("atlas-ingine-glm/native/cmake/Dependencies.cmake", names)
                self.assertIn("atlas-ingine-glm/native/tests/common/test_util.h", names)
                self.assertIn("maya-fixtures/data/expert-profile-glm.bin", names)
                member = tf.extractfile("maya-fixtures/data/expert-profile-glm.bin")
                self.assertIsNotNone(member)
                raw = member.read()
                self.assertEqual(len(raw), vr.EXPECTED_EXPERT_PROFILE_BYTES)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), vr.EXPECTED_EXPERT_PROFILE_SHA256)

        with tempfile.TemporaryDirectory() as bad_maya:
            with self.assertRaises(FileNotFoundError):
                vr.resolve_and_verify_expert_profile(Path(bad_maya))
            bad_ep = Path(bad_maya) / "data" / "expert-profile-glm.bin"
            bad_ep.parent.mkdir(parents=True, exist_ok=True)
            bad_ep.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                vr.resolve_and_verify_expert_profile(Path(bad_maya))

    def test_remote_commands_cmake_flags_and_maya_args(self):
        cmds = vr.build_remote_commands(pin_profile=self.pin, cuda_arch="120a")
        self.assertIn("-G Ninja", cmds["cmake_configure"])
        self.assertIn("-DINGINE_BUILD_TESTS=ON", cmds["cmake_configure"])
        self.assertIn("-DINGINE_BUILD_APPS=OFF", cmds["cmake_configure"])
        self.assertNotIn("INGINE_BUILD_GLM5_TESTS", cmds["cmake_configure"])
        self.assertIn("--maya-dir", cmds["cpu_prep"])
        self.assertIn("--require-fixtures", cmds["cpu_prep"])
        self.assertIn("--expert-profile", cmds["stage2a_arm1_allhot"])
        self.assertIn("--expert-profile", cmds["stage2a_arm2_constrained"])

    def test_shard_downloads_use_hub_subdirectories_and_flat_local_names(self):
        for profile_key, prefix in (
            ("maya_xs_iq1_s", "Maya-XS/"),
            ("maya_s_v2_iq2_xxs", "Maya-S-v2-IQ2_XXS/"),
            ("rco_152e_iq2_xxs", ""),
        ):
            pin = vr.load_pinned_profile(REPO_ROOT / vr.DEFAULT_PIN_JSON_REL, profile_key)
            commands = vr.build_remote_commands(pin_profile=pin, cuda_arch="120a")["download_commands"]
            self.assertEqual(len(commands), len(pin["shards"]))
            for command, shard in zip(commands, pin["shards"]):
                with self.subTest(profile=profile_key, filename=shard["filename"]):
                    args = shlex.split(command)
                    out_index = args.index("-o")
                    filename = shard["filename"]
                    self.assertEqual(args[out_index + 1], f"/workspace/phase2/models/{profile_key}/{filename}")
                    self.assertEqual(args[out_index + 2],
                                     f"https://huggingface.co/{pin['hf_repo']}/resolve/{pin['revision']}/{prefix}{filename}")
                    self.assertIn(shard["sha256"], args)
                    self.assertIn(str(shard["byte_size"]), args)

    def test_real_3byte_curl_file_download_through_wrap_remote_bash(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "three_bytes.bin"
            dst = Path(td) / "downloaded.bin"
            src.write_bytes(b"xyz")
            sha = hashlib.sha256(b"xyz").hexdigest()
            q_dst = vr.shlex.quote(str(dst))
            q_url = vr.shlex.quote(src.as_uri())
            q_sha = vr.shlex.quote(sha)
            # Same command shape as build_remote_commands()['download_commands'][i]; dest does NOT exist yet.
            dl_cmd = (
                f'curl -fL --retry 5 --retry-delay 5 -C - -o {q_dst} {q_url} && '
                f'test "$(stat -c%s {q_dst})" -eq 3 && '
                f"printf '%s  %s\\n' {q_sha} {q_dst} | sha256sum -c -"
            )
            proc = subprocess.run(
                ["sh", "-c", vr.wrap_remote_bash(dl_cmd)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertEqual(dst.read_bytes(), b"xyz")
            self.assertIn("OK", proc.stdout)

            bad_proc = subprocess.run(
                ["sh", "-c", vr.wrap_remote_bash("false | cat")],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self.assertNotEqual(bad_proc.returncode, 0)

    def test_default_dry_run_never_creates_or_destroys(self):
        with mock.patch.object(vr, "query_vast_user_and_offers") as q, contextlib.redirect_stdout(io.StringIO()):
            q.side_effect = lambda: ({"credit": 15.09}, [_make_good_offer()])
            rc = vr.main(["--json"])
        self.assertEqual(rc, 0)

    def test_execute_happy_path_verifies_artifacts_verdicts_and_invoice(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()
        created_alive = {"flag": False, "label": ""}
        ever_created = {"flag": False}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                # Simulate shared-account credit dropping concurrently ($15.0 -> $7.0) after creation
                val = 15.0 if not ever_created["flag"] else 7.0
                return vr.CmdResult(0, json.dumps({"credit": val}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                inv = {
                    "count": 2,
                    "next_token": None,
                    "results": [
                        {"source": "instance-777101", "amount": 0.42, "metadata": {"label": "run"}},
                        {"source": "instance-999999", "amount": 8.00, "metadata": {"label": "other"}},
                    ],
                }
                return vr.CmdResult(0, json.dumps(inv), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                created_alive["label"] = cmd[cmd.index("--label") + 1]
                created_alive["flag"] = True
                ever_created["flag"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 777101}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 777101,
                            "label": created_alive["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "uptime_mins": 12.0,
                            "inet_down_billed": 79000000.0,
                            "inet_up_billed": 10000.0,
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@127.0.0.1:41234\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                created_alive["flag"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 777101}] if created_alive["flag"] else []
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[0] == "ssh":
                remote_part = cmd[-1]
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in payloads.items():
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                    return vr.CmdResult(1, "", "No such file")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src and "bundle.tar.gz" not in dst.name:
                    rpath = src.split(":", 1)[1]
                    dst.write_bytes(payloads[rpath])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            receipt = vr.execute_single_contract(
                offer_budget=budget,
                pin_profile=self.pin,
                confirm_launch_review="att-5562419e",
                artifacts_dir=art_dir,
                disk_gb=200.0,
                hard_cap_usd=3.50,
                max_lifetime_minutes=60,
                exec_fn=fake_exec,
                sleep_fn=lambda _: None,
                clock_fn=lambda: 100.0,
            )
            self.assertTrue(receipt["confirmed_absent"])
            self.assertTrue(receipt["verdict_verification"]["verified"])
            self.assertEqual(receipt["instance_invoice_usd"], 0.42)
            self.assertAlmostEqual(receipt["shared_account_credit_delta_usd"], 8.0, places=4)
            self.assertTrue((art_dir / "teardown_receipt.json").is_file())
            self.assertTrue((art_dir / "steps" / "cmake_build.stdout.log").is_file())

    def test_empty_provider_instances_response_never_counts_absent(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()
        created_label = {"label": ""}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                created_label["label"] = cmd[cmd.index("--label") + 1]
                return vr.CmdResult(0, json.dumps({"new_contract": 777102}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 777102,
                            "label": created_label["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@127.0.0.1:41234\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                # Empty stdout must NEVER count as absent.
                return vr.CmdResult(0, "", "")
            if cmd[0] == "ssh":
                remote_part = cmd[-1]
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in payloads.items():
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src and "bundle.tar.gz" not in dst.name:
                    dst.write_bytes(payloads[src.split(":", 1)[1]])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("destroyed=False", str(ctx.exception))
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt["confirmed_absent"])

    def test_both_report_downloads_fail_raises_and_still_destroys(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()
        alive = {"flag": False, "label": ""}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                alive["label"] = cmd[cmd.index("--label") + 1]
                alive["flag"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 777103}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {"id": 777103, "label": alive["label"], "actual_status": "running", "dph_total": 1.0}
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@127.0.0.1:41234\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                alive["flag"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 777103}] if alive["flag"] else []), "")
            if cmd[0] == "ssh":
                remote_part = cmd[-1]
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in payloads.items():
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                dst = Path(cmd[-1])
                if dst.name.endswith(".json"):
                    return vr.CmdResult(1, "", "scp connection reset")
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("destroyed=True", str(ctx.exception))
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertIn("Failed to scp", receipt["remote_error"])

    def test_execute_partial_failure_salvages_arm1_and_destroys(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()
        arm1_path = "/workspace/phase2/glm5_stage2a_maya_xs_allhot.json"
        alive = {"flag": False, "label": ""}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                alive["label"] = cmd[cmd.index("--label") + 1]
                alive["flag"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 777104}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {"id": 777104, "label": alive["label"], "actual_status": "running", "dph_total": 1.0}
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@127.0.0.1:41234\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                alive["flag"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 777104}] if alive["flag"] else []), "")
            if cmd[0] == "ssh":
                remote_part = cmd[-1]
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    if arm1_path in remote_part:
                        d = hashlib.sha256(payloads[arm1_path]).hexdigest()
                        return vr.CmdResult(0, f"{d}  {arm1_path}\n", "")
                    return vr.CmdResult(1, "", "missing arm2")
                if "--expect-tier-mode constrained" in remote_part:
                    return vr.CmdResult(2, "", "simulated arm2 failure")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src and "bundle.tar.gz" not in dst.name:
                    dst.write_bytes(payloads[src.split(":", 1)[1]])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError):
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertTrue((art_dir / "glm5_stage2a_maya_xs_allhot.json").is_file())
            self.assertTrue(receipt["collected_artifacts"][0]["verified"])
            self.assertFalse(receipt["collected_artifacts"][1]["verified"])

    def test_execute_discovers_and_destroys_orphan_on_create_timeout_exception(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        state = {"label": None, "alive": False}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(
                    0,
                    json.dumps({"results": [{"source": "instance-888445", "amount": 0.01}], "next_token": None}),
                    "",
                )
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                state["alive"] = True
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 888445, "label": state["label"]}] if state["alive"] else []
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                self.assertEqual(cmd[3], "888445")
                row = {"id": 888445, "label": state["label"]} if state["alive"] else {"instances": None}
                return vr.CmdResult(0, json.dumps(row), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                self.assertEqual(cmd[3], "888445")
                state["alive"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("destroyed=True", str(ctx.exception))
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertEqual(receipt["discovered_orphan_ids"], [888445])
            self.assertEqual(receipt["instance_invoice_usd"], 0.01)

    def test_expected_manifest_sha256_matches_native_maya_xs_digest(self):
        expected = "eca5194da6f51d2faad49629e51f72c84b30e58885eafd2ea5c650c7c496b662"
        self.assertEqual(self.pin["expected_manifest_sha256"], expected)
        self.assertEqual(vr.compute_expected_manifest_sha256(self.pin["shards"]), expected)
        a1, a2 = _make_valid_arm_reports()
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "arm1.json"
            p2 = Path(td) / "arm2.json"
            p1.write_text(json.dumps(a1), encoding="utf-8")
            p2.write_text(json.dumps(a2), encoding="utf-8")
            res = vr.verify_stage2a_synced_reports(p1, p2, expected_manifest_sha256=expected)
            self.assertTrue(res["verified"], msg=str(res))

    def test_delayed_visibility_after_create_timeout_reconciles_and_destroys(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        now = [100.0]
        state = {"label": None, "alive": False, "show_calls": 0}

        def fake_sleep(dt):
            now[0] += float(dt)

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(
                    0,
                    json.dumps({"results": [{"source": "instance-888446", "amount": 0.02}], "next_token": None}),
                    "",
                )
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                state["alive"] = True
                now[0] += 2.0
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            if cmd[:3] == ["vastai", "show", "instances"]:
                state["show_calls"] += 1
                # Poll 1 returns stale [] while instance is still materializing; Poll 2 reveals it!
                if state["show_calls"] == 1:
                    return vr.CmdResult(0, json.dumps([]), "")
                rows = [{"id": 888446, "label": state["label"]}] if state["alive"] else []
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                self.assertEqual(cmd[3], "888446")
                row = {"id": 888446, "label": state["label"]} if state["alive"] else {"instances": None}
                return vr.CmdResult(0, json.dumps(row), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                self.assertEqual(cmd[3], "888446")
                state["alive"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: now[0],
                )
            self.assertIn("destroyed=True", str(ctx.exception))
            self.assertFalse(state["alive"])
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "confirmed_absent")
            self.assertEqual(receipt["discovered_orphan_ids"], [888446])
            self.assertGreaterEqual(receipt["reconciliation_polls"], 5)
            self.assertEqual(receipt["instance_invoice_usd"], 0.02)
            # Advancing-clock timestamp: first destroy occurred AFTER Poll 1's 5s wait, not at teardown start.
            self.assertEqual(receipt["teardown_started_elapsed_s"], 2.0)
            self.assertGreaterEqual(receipt["first_destroy_elapsed_s"], 7.0)
            self.assertGreater(receipt["first_destroy_elapsed_s"], receipt["teardown_started_elapsed_s"])
            self.assertEqual(receipt["destroy_attempt_timestamps_s"], [receipt["first_destroy_elapsed_s"]])
            self.assertGreaterEqual(receipt["teardown_finished_elapsed_s"], receipt["first_destroy_elapsed_s"])
            self.assertFalse(receipt["teardown_deadline_exceeded"])

    def test_delayed_visibility_never_confirms_absent_on_single_stale_list_before_flaky_polls(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        state = {"label": None, "show_calls": 0}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            if cmd[:3] == ["vastai", "show", "instances"]:
                state["show_calls"] += 1
                # Poll 1 returns stale [], remaining polls return empty string
                if state["show_calls"] == 1:
                    return vr.CmdResult(0, json.dumps([]), "")
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("destroyed=False", str(ctx.exception))
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "unresolved_ambiguous_creation")
            self.assertIsNone(receipt["first_destroy_elapsed_s"])
            self.assertEqual(receipt["destroy_attempt_timestamps_s"], [])

    def test_failed_create_offer_id_stderr_never_destroys_differently_labeled_instance(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        destroy_calls = []

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                return vr.CmdResult(1, "", "provider rejected offer_id=73591")
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 73591, "label": "other-project-workload"}]), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                destroy_calls.append(cmd)
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertEqual(destroy_calls, [])
            self.assertIn("provider rejected offer_id=73591", str(ctx.exception))
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt["create_definitely_rejected"])
            self.assertFalse(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "unresolved_ambiguous_creation")
            self.assertTrue(receipt["followup_required"])
            self.assertEqual(receipt["discovered_orphan_ids"], [])
            self.assertIsNone(receipt["first_destroy_elapsed_s"])

    def test_failed_create_stderr_with_new_contract_never_scraped_or_destroyed_without_label_match(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        self.assertIsNone(vr._parse_created_instance_id("error new_contract=73592"))
        self.assertIsNone(vr._parse_created_instance_id(json.dumps({"new_contract": 0})))
        destroy_calls = []

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                return vr.CmdResult(1, "", "partial failure new_contract=73592")
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 73592, "label": "someone-elses-instance"}]), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                destroy_calls.append(cmd)
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            raise AssertionError(f"Unexpected cmd (including single-ID scraping): {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError):
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertEqual(destroy_calls, [])
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt["create_definitely_rejected"])
            self.assertFalse(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "unresolved_ambiguous_creation")
            self.assertTrue(receipt["followup_required"])
            self.assertEqual(receipt["discovered_orphan_ids"], [])
            self.assertIsNone(receipt["first_destroy_elapsed_s"])

    def test_failed_create_stderr_with_new_contract_only_destroys_if_listed_with_exact_label(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        now = [500.0]
        state = {"label": None, "alive": False, "polls": 0}

        def fake_sleep(dt):
            now[0] += float(dt)

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                state["alive"] = True
                return vr.CmdResult(1, "", "cli error after create new_contract=73593")
            if cmd[:3] == ["vastai", "show", "instances"]:
                state["polls"] += 1
                if state["polls"] == 1:
                    return vr.CmdResult(0, json.dumps([]), "")
                rows = [{"id": 73593, "label": state["label"]}] if state["alive"] else []
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                self.assertEqual(cmd[3], "73593")
                row = {"id": 73593, "label": state["label"]} if state["alive"] else {"instances": None}
                return vr.CmdResult(0, json.dumps(row), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                self.assertEqual(cmd[3], "73593")
                state["alive"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: now[0],
                )
            self.assertIn("destroyed=True", str(ctx.exception))
            self.assertFalse(state["alive"])
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "confirmed_absent")
            self.assertEqual(receipt["discovered_orphan_ids"], [73593])
            self.assertEqual(receipt["teardown_started_elapsed_s"], 0.0)
            self.assertGreaterEqual(receipt["first_destroy_elapsed_s"], 5.0)

    def test_ambiguous_create_timeout_visible_at_15s_destroys_owned_instance(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        now = [0.0]
        state = {"label": None, "alive": False}
        destroy_calls = []

        def fake_sleep(dt):
            now[0] += float(dt)

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(
                    0,
                    json.dumps({"results": [{"source": "instance-888515", "amount": 0.03}], "next_token": None}),
                    "",
                )
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                state["alive"] = True
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 999001, "label": "unrelated-live-workload"}]
                if state["alive"] and now[0] >= 15.0:
                    rows.append({"id": 888515, "label": state["label"]})
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                self.assertEqual(cmd[3], "888515")
                row = {"id": 888515, "label": state["label"]} if state["alive"] else {"instances": None}
                return vr.CmdResult(0, json.dumps(row), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                destroy_calls.append(cmd[3])
                self.assertEqual(cmd[3], "888515")
                state["alive"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: now[0],
                )
            self.assertIn("destroyed=True", str(ctx.exception))
            self.assertFalse(state["alive"])
            self.assertEqual(destroy_calls, ["888515"])
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "confirmed_absent")
            self.assertFalse(receipt["followup_required"])
            self.assertEqual(receipt["discovered_orphan_ids"], [888515])
            self.assertEqual(receipt["first_destroy_elapsed_s"], 15.0)
            self.assertGreaterEqual(receipt["reconciliation_polls"], 7)

    def test_ambiguous_create_timeout_never_visible_retains_unresolved_and_no_new_rental(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        now = [0.0]
        state = {"create_calls": 0}
        destroy_calls = []

        def fake_sleep(dt):
            now[0] += float(dt)

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["create_calls"] += 1
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 999001, "label": "unrelated-live-workload"}]), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                destroy_calls.append(cmd)
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=fake_sleep,
                    clock_fn=lambda: now[0],
                )
            self.assertIn("destroyed=False", str(ctx.exception))
            self.assertIn("ownership_status=unresolved_ambiguous_creation", str(ctx.exception))
            self.assertEqual(state["create_calls"], 1)
            self.assertEqual(destroy_calls, [])
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "unresolved_ambiguous_creation")
            self.assertTrue(receipt["followup_required"])
            self.assertEqual(receipt["followup_run_label"], receipt["run_label"])
            self.assertIn(receipt["run_label"], receipt["followup_guidance"])
            self.assertIsNone(receipt["first_destroy_elapsed_s"])
            self.assertEqual(receipt["reconciliation_polls"], vr.RECONCILE_MAX_POLLS)

    def test_documented_provider_rejection_distinct_from_ambiguous_timeout(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )

        cases = [
            (
                "stdout_success_false",
                vr.CmdResult(0, json.dumps({"success": False, "error": "no_such_ask", "msg": "Offer unavailable"}), ""),
                True,
                True,
                "confirmed_absent",
                False,
                vr.RECONCILE_CONSECUTIVE_CLEAN_REQUIRED,
            ),
            (
                "stderr_raw_400_rc0",
                vr.CmdResult(0, "", json.dumps({"error": True, "status_code": 400, "msg": "no_such_ask"})),
                True,
                True,
                "confirmed_absent",
                False,
                vr.RECONCILE_CONSECUTIVE_CLEAN_REQUIRED,
            ),
            (
                "stderr_raw_400_rc1",
                vr.CmdResult(1, "", json.dumps({"error": True, "status_code": 400, "msg": "no_such_ask"})),
                True,
                True,
                "confirmed_absent",
                False,
                vr.RECONCILE_CONSECUTIVE_CLEAN_REQUIRED,
            ),
            (
                "stderr_raw_504_ambiguous",
                vr.CmdResult(1, "", json.dumps({"error": True, "status_code": 504, "msg": "Gateway Timeout"})),
                False,
                False,
                "unresolved_ambiguous_creation",
                True,
                vr.RECONCILE_MAX_POLLS,
            ),
        ]

        for name, create_res, exp_rej, exp_absent, exp_status, exp_followup, exp_polls in cases:
            destroy_calls = []

            def fake_exec(cmd, timeout=120, _cr=create_res, _dc=destroy_calls):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return self._fake_show_ssh_keys_ok()
                if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                    return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                if cmd[:3] == ["vastai", "create", "instance"]:
                    return _cr
                if cmd[:3] == ["vastai", "show", "instances"]:
                    return vr.CmdResult(0, json.dumps([{"id": 999001, "label": "unrelated-live-workload"}]), "")
                if cmd[:3] == ["vastai", "destroy", "instance"]:
                    _dc.append(cmd)
                    return vr.CmdResult(0, json.dumps({"success": True}), "")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with tempfile.TemporaryDirectory() as td:
                art_dir = Path(td)
                with self.assertRaises(RuntimeError):
                    vr.execute_single_contract(
                        offer_budget=budget,
                        pin_profile=self.pin,
                        confirm_launch_review="att-5562419e",
                        artifacts_dir=art_dir,
                        disk_gb=200.0,
                        hard_cap_usd=3.50,
                        max_lifetime_minutes=60,
                        exec_fn=fake_exec,
                        sleep_fn=lambda _: None,
                        clock_fn=lambda: 100.0,
                    )
                self.assertEqual(destroy_calls, [], msg=name)
                receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
                self.assertEqual(receipt["create_definitely_rejected"], exp_rej, msg=name)
                self.assertEqual(receipt["confirmed_absent"], exp_absent, msg=name)
                self.assertEqual(receipt["ownership_status"], exp_status, msg=name)
                self.assertEqual(receipt["followup_required"], exp_followup, msg=name)
                self.assertEqual(receipt["reconciliation_polls"], exp_polls, msg=name)

    def test_creation_deadline_reserves_trigger_destroy_before_3600s(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        now = [0.0]
        alive = {"flag": False, "label": ""}

        def fake_clock():
            return now[0]

        def fake_sleep(dt):
            now[0] += float(dt)

        def fake_exec(cmd, timeout=120):
            # Advance synthetic clock by the full assigned command timeout!
            now[0] += float(timeout)
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                alive["label"] = cmd[cmd.index("--label") + 1]
                alive["flag"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 777107}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 777107,
                            "label": alive["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "uptime_mins": 5.0,
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@127.0.0.1:41234\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                alive["flag"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 777107}] if alive["flag"] else []), "")
            if cmd[0] in ("ssh", "scp"):
                return vr.CmdResult(0, "ok\n", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError):
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=fake_sleep,
                    clock_fn=fake_clock,
                )
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "confirmed_absent")
            self.assertFalse(receipt["teardown_deadline_exceeded"])
            self.assertLess(receipt["first_destroy_elapsed_s"], 3600.0)
            self.assertLessEqual(receipt["first_destroy_elapsed_s"], 3420.0)
            self.assertLess(receipt["elapsed_from_creation_s"], 3600.0)

    def test_teardown_bounds_remaining_reservation_and_marks_unresolved_on_unavailable_provider(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )

        # Subcase A: Known instance near teardown deadline; unavailable provider timeouts are strictly bounded <= 3600s.
        now_a = [0.0]
        teardown_calls_a = []
        created_a = {"t0": None, "label": ""}

        def fake_exec_a(cmd, timeout=120):
            elapsed = 0.0 if created_a["t0"] is None else (now_a[0] - created_a["t0"])
            if created_a["t0"] is not None and (
                cmd[:3] in (["vastai", "destroy", "instance"], ["vastai", "show", "instances"])
                or len(teardown_calls_a) > 0
            ):
                teardown_calls_a.append((round(elapsed, 2), list(cmd[:4]), timeout))
                self.assertLessEqual(timeout, 30)
                self.assertLessEqual(elapsed + float(timeout), 3600.0 + 1e-6)
                now_a[0] += float(timeout)
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            now_a[0] += float(timeout)
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "create", "instance"]:
                created_a["t0"] = now_a[0] - float(timeout)
                created_a["label"] = cmd[cmd.index("--label") + 1]
                return vr.CmdResult(0, json.dumps({"new_contract": 777210}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {"id": 777210, "label": created_a["label"], "actual_status": "running", "dph_total": 1.0}
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@127.0.0.1:41234\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[0] in ("ssh", "scp"):
                return vr.CmdResult(0, "ok\n", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx_a:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec_a,
                    sleep_fn=lambda dt: now_a.__setitem__(0, now_a[0] + float(dt)),
                    clock_fn=lambda: now_a[0],
                )
            self.assertIn("destroyed=False", str(ctx_a.exception))
            self.assertIn("ownership_status=unresolved_teardown_timeout", str(ctx_a.exception))
            receipt_a = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt_a["confirmed_absent"])
            self.assertTrue(receipt_a["teardown_deadline_exceeded"])
            self.assertEqual(receipt_a["ownership_status"], "unresolved_teardown_timeout")
            self.assertLessEqual(receipt_a["teardown_finished_elapsed_s"], 3600.0)
            self.assertLessEqual(receipt_a["elapsed_from_creation_s"], 3600.0)
            self.assertGreaterEqual(len(receipt_a["destroy_attempt_timestamps_s"]), 1)
            self.assertEqual(receipt_a["first_destroy_elapsed_s"], receipt_a["destroy_attempt_timestamps_s"][0])
            self.assertTrue(any(c[1][:3] == ["vastai", "destroy", "instance"] for c in teardown_calls_a))

        # Subcase B: Create times out near a 2-minute (120s) lifetime; reconcile timeouts clamp to <= remaining s.
        now_b = [0.0]
        teardown_calls_b = []

        def fake_exec_b(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"] and now_b[0] == 0.0:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"] and now_b[0] == 0.0:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "create", "instance"]:
                now_b[0] += float(timeout)
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
            teardown_calls_b.append((round(now_b[0], 2), list(cmd[:3]), timeout))
            self.assertLessEqual(timeout, 30)
            self.assertLessEqual(now_b[0] + float(timeout), 120.0 + 1e-6)
            now_b[0] += float(timeout)
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx_b:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=2,
                    exec_fn=fake_exec_b,
                    sleep_fn=lambda dt: now_b.__setitem__(0, now_b[0] + float(dt)),
                    clock_fn=lambda: now_b[0],
                )
            self.assertIn("ownership_status=unresolved_teardown_timeout", str(ctx_b.exception))
            receipt_b = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt_b["confirmed_absent"])
            self.assertTrue(receipt_b["teardown_deadline_exceeded"])
            self.assertEqual(receipt_b["ownership_status"], "unresolved_teardown_timeout")
            self.assertIsNone(receipt_b["first_destroy_elapsed_s"])
            self.assertEqual(receipt_b["destroy_attempt_timestamps_s"], [])
            self.assertLessEqual(receipt_b["teardown_finished_elapsed_s"], 120.0)
            self.assertLessEqual(receipt_b["elapsed_from_creation_s"], 120.0)
            self.assertTrue(any(t < 30 for _, _, t in teardown_calls_b))

    def test_post_transfer_synced_verdict_negative_controls(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )

        # Control A: zero reader waits on Arm 2
        a1, a2_no_wait = _make_valid_arm_reports()
        a2_no_wait["budget"]["reader_wait_events"] = 0

        # Control B: mismatched eval_logits_sha256 across arms
        b1, b2_bad_digest = _make_valid_arm_reports()
        b2_bad_digest["outputs"]["eval_logits_sha256"] = "e" * 64

        # Control C: Arm 1 diagnostic_passed == False
        c1_fail, c2 = _make_valid_arm_reports()
        c1_fail["diagnostic_passed"] = False

        # Control D: Both arms report matching all-zero manifest_sha256
        d1_zero, d2_zero = _make_valid_arm_reports()
        d1_zero["manifest_sha256"] = "0" * 64
        d2_zero["manifest_sha256"] = "0" * 64

        # Control E: Both arms report matching non-zero non-pin manifest_sha256
        e1_wrong, e2_wrong = _make_valid_arm_reports()
        e1_wrong["manifest_sha256"] = "f" * 64
        e2_wrong["manifest_sha256"] = "f" * 64

        # Control F: Both arms report matching all-zero output digest
        f1_zero_out, f2_zero_out = _make_valid_arm_reports()
        f1_zero_out["outputs"]["eval_logits_sha256"] = "0" * 64
        f2_zero_out["outputs"]["eval_logits_sha256"] = "0" * 64

        for label, p1, p2, expected_err in [
            ("zero_reader_wait", a1, a2_no_wait, "arm2_reader_wait_events_must_be_positive"),
            ("digest_mismatch", b1, b2_bad_digest, "cross_arm_digest_mismatch:eval_logits_sha256"),
            ("arm1_diag_false", c1_fail, c2, "arm1_diagnostic_passed_not_true"),
            ("matching_zero_manifest", d1_zero, d2_zero, "arm1_invalid_manifest_sha256"),
            ("wrong_manifest", e1_wrong, e2_wrong, "arm1_manifest_sha256_mismatch"),
            ("matching_zero_output", f1_zero_out, f2_zero_out, "invalid_or_zero_output_digest:eval_logits_sha256"),
        ]:
            payloads = _make_remote_artifact_payloads(p1, p2)
            alive = {"flag": False, "label": ""}

            def fake_exec(cmd, timeout=120, _payloads=payloads, _alive=alive):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return self._fake_show_ssh_keys_ok()
                if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                    return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                if cmd[:3] == ["vastai", "create", "instance"]:
                    _alive["label"] = cmd[cmd.index("--label") + 1]
                    _alive["flag"] = True
                    return vr.CmdResult(0, json.dumps({"new_contract": 777108}), "")
                if cmd[:3] == ["vastai", "show", "instance"]:
                    return vr.CmdResult(
                        0,
                        json.dumps(
                            {"id": 777108, "label": _alive["label"], "actual_status": "running", "dph_total": 1.0}
                        ),
                        "",
                    )
                if cmd[:2] == ["vastai", "ssh-url"]:
                    return vr.CmdResult(0, "ssh://root@127.0.0.1:41234\n", "")
                if cmd[:3] == ["vastai", "attach", "ssh"]:
                    return vr.CmdResult(0, "{'success': True}\n", "")
                if cmd[:3] == ["vastai", "destroy", "instance"]:
                    _alive["flag"] = False
                    return vr.CmdResult(0, json.dumps({"success": True}), "")
                if cmd[:3] == ["vastai", "show", "instances"]:
                    return vr.CmdResult(0, json.dumps([{"id": 777108}] if _alive["flag"] else []), "")
                if cmd[0] == "ssh":
                    remote_part = cmd[-1]
                    if "test -f " in remote_part and "sha256sum" in remote_part:
                        for rpath, data in _payloads.items():
                            if rpath in remote_part:
                                d = hashlib.sha256(data).hexdigest()
                                return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                    return vr.CmdResult(0, "ok\n", "")
                if cmd[0] == "scp":
                    src = cmd[-2]
                    dst = Path(cmd[-1])
                    if ":" in src and "bundle.tar.gz" not in dst.name:
                        dst.write_bytes(_payloads[src.split(":", 1)[1]])
                    return vr.CmdResult(0, "", "")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with tempfile.TemporaryDirectory() as td:
                art_dir = Path(td)
                with self.assertRaises(RuntimeError, msg=label):
                    vr.execute_single_contract(
                        offer_budget=budget,
                        pin_profile=self.pin,
                        confirm_launch_review="att-5562419e",
                        artifacts_dir=art_dir,
                        disk_gb=200.0,
                        hard_cap_usd=3.50,
                        max_lifetime_minutes=60,
                        exec_fn=fake_exec,
                        sleep_fn=lambda _: None,
                        clock_fn=lambda: 100.0,
                    )
                receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
                self.assertTrue(receipt["confirmed_absent"], msg=label)
                self.assertIn(expected_err, receipt["remote_error"], msg=label)

    def test_instance_spend_cap_and_account_exhaustion_aborts(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )

        # Case 1: Live show-instance telemetry exceeds $3.40 triggers abort even when shared credit stays 10.0
        alive1 = {"flag": False, "label": ""}

        def fake_exec_over(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 10.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                alive1["label"] = cmd[cmd.index("--label") + 1]
                alive1["flag"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 777109}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 777109,
                            "label": alive1["label"],
                            "actual_status": "running",
                            "dph_total": 3.5,
                            "uptime_mins": 60.0,
                        }
                    ),
                    "",
                )
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                alive1["flag"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 777109}] if alive1["flag"] else []), "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(RuntimeError) as ctx1:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=Path(td),
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec_over,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("accrued spend", str(ctx1.exception))
            self.assertIn("destroyed=True", str(ctx1.exception))

        # Case 2: Shared account credit drops to 0.0 -> account exhaustion abort (NOT ignored as None)
        calls = {"user": 0}
        alive2 = {"flag": False, "label": ""}

        def fake_exec_empty_acct(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                calls["user"] += 1
                return vr.CmdResult(0, json.dumps({"credit": 10.0 if calls["user"] == 1 else 0.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                alive2["label"] = cmd[cmd.index("--label") + 1]
                alive2["flag"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 777110}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 777110,
                            "label": alive2["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "uptime_mins": 1.0,
                        }
                    ),
                    "",
                )
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                alive2["flag"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 777110}] if alive2["flag"] else []), "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(RuntimeError) as ctx2:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=Path(td),
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec_empty_acct,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("credit exhausted", str(ctx2.exception))
            self.assertIn("destroyed=True", str(ctx2.exception))

    def test_execute_rejects_missing_attestation_id(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(offer, primary_weights_bytes=self.weights_bytes)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="",
                    artifacts_dir=Path(td),
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                )

    def test_ssh_direct_failure_falls_back_to_proxy_and_uses_identity(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()
        created_alive = {"flag": False, "label": ""}
        ssh_scp_cmds = []

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            id_path = td_path / "test_ed25519"
            self.generate_identity(id_path)
            id_pub_text = Path(f"{id_path}.pub").read_text(encoding="utf-8").strip()
            art_dir = td_path / "arts"

            def fake_exec(cmd, timeout=120):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return self._fake_show_ssh_keys_ok(id_pub_text)
                if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                    return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                if cmd[:3] == ["vastai", "create", "instance"]:
                    created_alive["label"] = cmd[cmd.index("--label") + 1]
                    created_alive["flag"] = True
                    return vr.CmdResult(0, json.dumps({"new_contract": 777801}), "")
                if cmd[:3] == ["vastai", "show", "instance"]:
                    return vr.CmdResult(
                        0,
                        json.dumps(
                            {
                                "id": 777801,
                                "label": created_alive["label"],
                                "actual_status": "running",
                                "dph_total": 1.0,
                                "public_ipaddr": "174.78.228.101",
                                "ports": {"22/tcp": [{"HostPort": "40576"}]},
                                "ssh_host": "ssh6.vast.ai",
                                "ssh_port": 34670,
                            }
                        ),
                        "",
                    )
                if cmd[:2] == ["vastai", "ssh-url"]:
                    return vr.CmdResult(0, "ssh://root@174.78.228.101:40576\n", "")
                if cmd[:3] == ["vastai", "attach", "ssh"]:
                    return vr.CmdResult(0, "{'success': False, 'msg': 'SSH key already associated with instance.'}\n", "")
                if cmd[:3] == ["vastai", "destroy", "instance"]:
                    created_alive["flag"] = False
                    return vr.CmdResult(0, json.dumps({"success": True}), "")
                if cmd[:3] == ["vastai", "show", "instances"]:
                    return vr.CmdResult(0, json.dumps([{"id": 777801}] if created_alive["flag"] else []), "")
                if cmd[0] == "ssh":
                    ssh_scp_cmds.append(list(cmd))
                    target = cmd[-2]
                    remote_part = cmd[-1]
                    if target == "root@174.78.228.101":
                        return vr.CmdResult(255, "", "ssh: connect to host 174.78.228.101 port 40576: Connection refused")
                    self.assertEqual(target, "root@ssh6.vast.ai")
                    self.assertEqual(cmd[cmd.index("-p") + 1], "34670")
                    if "test -f " in remote_part and "sha256sum" in remote_part:
                        for rpath, data in payloads.items():
                            if rpath in remote_part:
                                d = hashlib.sha256(data).hexdigest()
                                return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                    return vr.CmdResult(0, "ok\n", "")
                if cmd[0] == "scp":
                    ssh_scp_cmds.append(list(cmd))
                    self.assertEqual(cmd[cmd.index("-P") + 1], "34670")
                    src = cmd[-2]
                    dst = Path(cmd[-1])
                    if ":" in src:
                        rpath = src.split(":", 1)[1]
                        self.assertTrue(src.startswith("root@ssh6.vast.ai:"))
                        dst.write_bytes(payloads[rpath])
                    else:
                        self.assertTrue(cmd[-1].startswith("root@ssh6.vast.ai:"))
                    return vr.CmdResult(0, "", "")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            receipt = vr.execute_single_contract(
                offer_budget=budget,
                pin_profile=self.pin,
                confirm_launch_review="att-5562419e",
                artifacts_dir=art_dir,
                disk_gb=200.0,
                hard_cap_usd=3.50,
                max_lifetime_minutes=60,
                ssh_identity_file=id_path,
                exec_fn=fake_exec,
                sleep_fn=lambda _: None,
                clock_fn=lambda: 100.0,
            )
            self.assertTrue(receipt["confirmed_absent"])
            self.assertTrue(receipt["verdict_verification"]["verified"])
            self.assertEqual(receipt["ssh_identity_file"], str(id_path))
            self.assertEqual(
                receipt["ssh_selected_endpoint"],
                {"target": "root@ssh6.vast.ai", "port": 34670, "kind": "proxy"},
            )
            self.assertGreaterEqual(len(receipt["ssh_probe_errors"]), 1)
            self.assertIn("Connection refused", receipt["ssh_probe_errors"][0]["stderr"])
            self.assertEqual(receipt["ssh_key_attach"]["reason"], "vast_attach_ssh_already_associated")
            for cmd in ssh_scp_cmds:
                self.assertIn("-i", cmd)
                self.assertEqual(cmd[cmd.index("-i") + 1], str(id_path))
                idx = cmd.index("IdentitiesOnly=yes")
                self.assertEqual(cmd[idx - 1], "-o")

    def test_ssh_both_endpoints_unreachable_retains_bounded_errors_and_destroys(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        now = [0.0]
        alive = {"flag": False, "label": ""}
        probed_endpoints = []
        long_err = "E" * 1000

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                alive["label"] = cmd[cmd.index("--label") + 1]
                alive["flag"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 777802}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 777802,
                            "label": alive["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "public_ipaddr": "174.78.228.101",
                            "ports": {"22/tcp": [{"HostPort": "40576"}]},
                            "ssh_host": "ssh6.vast.ai",
                            "ssh_port": 34670,
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@174.78.228.101:40576\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                alive["flag"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 777802}] if alive["flag"] else []), "")
            if cmd[0] == "ssh":
                target = cmd[-2]
                port = cmd[cmd.index("-p") + 1]
                probed_endpoints.append((target, port))
                now[0] += 5.0
                if target == "root@174.78.228.101":
                    raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout)
                return vr.CmdResult(255, "", long_err)
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda dt: now.__setitem__(0, now[0] + float(dt)),
                    clock_fn=lambda: now[0],
                )
            self.assertIn("destroyed=True", str(ctx.exception))
            self.assertIn("2 endpoint(s) tried", str(ctx.exception))
            self.assertIn(("root@174.78.228.101", "40576"), probed_endpoints)
            self.assertIn(("root@ssh6.vast.ai", "34670"), probed_endpoints)
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "confirmed_absent")
            self.assertIsNone(receipt["ssh_selected_endpoint"])
            self.assertEqual(len(receipt["ssh_candidate_endpoints"]), 2)
            self.assertGreaterEqual(len(receipt["ssh_probe_errors"]), 1)
            self.assertLessEqual(len(receipt["ssh_probe_errors"]), vr.SSH_PROBE_MAX_ERRORS)
            for entry in receipt["ssh_probe_errors"]:
                self.assertLessEqual(len(entry["stderr"]), vr.SSH_PROBE_STDERR_MAX_CHARS)

    def test_contradictory_create_failure_with_positive_id_stays_unresolved(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )

        ambiguous_cases = [
            (
                "stdout_success_false_pos_id",
                vr.CmdResult(0, json.dumps({"success": False, "id": 777901, "msg": "conflict"}), ""),
            ),
            (
                "stderr_success_false_pos_id",
                vr.CmdResult(1, "", json.dumps({"success": False, "id": 777902, "msg": "conflict"})),
            ),
            (
                "stderr_raw_400_pos_id",
                vr.CmdResult(1, "", json.dumps({"error": True, "status_code": 400, "id": 777903, "msg": "bad"})),
            ),
            (
                "stdout_reject_stderr_pos_str_id",
                vr.CmdResult(
                    1,
                    json.dumps({"success": False, "msg": "rejected"}),
                    json.dumps({"error": True, "status_code": 400, "id": "777904"}),
                ),
            ),
        ]

        for name, create_res in ambiguous_cases:
            destroy_calls = []

            def fake_exec(cmd, timeout=120, _cr=create_res, _dc=destroy_calls):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return self._fake_show_ssh_keys_ok()
                if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                    return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                if cmd[:3] == ["vastai", "create", "instance"]:
                    return _cr
                if cmd[:3] == ["vastai", "show", "instances"]:
                    return vr.CmdResult(0, json.dumps([{"id": 999001, "label": "unrelated-live-workload"}]), "")
                if cmd[:3] == ["vastai", "destroy", "instance"]:
                    _dc.append(cmd)
                    return vr.CmdResult(0, json.dumps({"success": True}), "")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with tempfile.TemporaryDirectory() as td:
                art_dir = Path(td)
                with self.assertRaises(RuntimeError):
                    vr.execute_single_contract(
                        offer_budget=budget,
                        pin_profile=self.pin,
                        confirm_launch_review="att-5562419e",
                        artifacts_dir=art_dir,
                        disk_gb=200.0,
                        hard_cap_usd=3.50,
                        max_lifetime_minutes=60,
                        exec_fn=fake_exec,
                        sleep_fn=lambda _: None,
                        clock_fn=lambda: 100.0,
                    )
                self.assertEqual(destroy_calls, [], msg=name)
                receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
                self.assertFalse(receipt["create_definitely_rejected"], msg=name)
                self.assertFalse(receipt["confirmed_absent"], msg=name)
                self.assertEqual(receipt["ownership_status"], "unresolved_ambiguous_creation", msg=name)
                self.assertTrue(receipt["followup_required"], msg=name)
                self.assertEqual(receipt["reconciliation_polls"], vr.RECONCILE_MAX_POLLS, msg=name)

        # Case 5: Contradictory create failure with positive id=777905 stays unresolved until exact label 888905 appears at t=15s.
        now = [0.0]
        state = {"label": None, "alive": False}
        destroy_ids = []

        def fake_exec_delayed(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                state["alive"] = True
                return vr.CmdResult(0, json.dumps({"success": False, "id": 777905}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 777905, "label": "unrelated-other-job"}]
                if state["alive"] and now[0] >= 15.0:
                    rows.append({"id": 888905, "label": state["label"]})
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                self.assertEqual(cmd[3], "888905")
                row = {"id": 888905, "label": state["label"]} if state["alive"] else {"instances": None}
                return vr.CmdResult(0, json.dumps(row), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                destroy_ids.append(cmd[3])
                self.assertEqual(cmd[3], "888905")
                state["alive"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx5:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec_delayed,
                    sleep_fn=lambda dt: now.__setitem__(0, now[0] + float(dt)),
                    clock_fn=lambda: now[0],
                )
            self.assertIn("destroyed=True", str(ctx5.exception))
            self.assertEqual(destroy_ids, ["888905"])
            receipt5 = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt5["create_definitely_rejected"])
            self.assertTrue(receipt5["confirmed_absent"])
            self.assertEqual(receipt5["discovered_orphan_ids"], [888905])
            self.assertEqual(receipt5["first_destroy_elapsed_s"], 15.0)

    def test_ssh_url_timeout_still_probes_show_instance_endpoints_and_succeeds_via_proxy(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()
        created_alive = {"flag": False, "label": ""}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                created_alive["label"] = cmd[cmd.index("--label") + 1]
                created_alive["flag"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 730101}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 730101,
                            "label": created_alive["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "public_ipaddr": "192.0.2.11",
                            "ports": {"22/tcp": [{"HostPort": "40576"}]},
                            "ssh_host": "ssh6.vast.ai",
                            "ssh_port": 34670,
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout, stderr=b"ssh-url timed out")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                created_alive["flag"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 730101}] if created_alive["flag"] else []), "")
            if cmd[0] == "ssh":
                target = cmd[-2]
                remote_part = cmd[-1]
                if target == "root@192.0.2.11":
                    return vr.CmdResult(255, "", "direct port refused")
                self.assertEqual(target, "root@ssh6.vast.ai")
                self.assertEqual(cmd[cmd.index("-p") + 1], "34670")
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in payloads.items():
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src:
                    dst.write_bytes(payloads[src.split(":", 1)[1]])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            receipt = vr.execute_single_contract(
                offer_budget=budget,
                pin_profile=self.pin,
                confirm_launch_review="att-5562419e",
                artifacts_dir=art_dir,
                disk_gb=200.0,
                hard_cap_usd=3.50,
                max_lifetime_minutes=60,
                exec_fn=fake_exec,
                sleep_fn=lambda _: None,
                clock_fn=lambda: 100.0,
            )
            self.assertTrue(receipt["confirmed_absent"])
            self.assertTrue(receipt["verdict_verification"]["verified"])
            self.assertEqual(len(receipt["ssh_candidate_endpoints"]), 2)
            self.assertEqual(receipt["ssh_selected_endpoint"]["kind"], "proxy")
            self.assertTrue(any("ssh-url timed out" in e["stderr"] for e in receipt["ssh_probe_errors"]))

    def test_missing_default_ssh_identity_fails_closed_before_create(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        calls = {"create": 0, "ssh": 0}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "create", "instance"]:
                calls["create"] += 1
            elif cmd[0] == "ssh":
                calls["ssh"] += 1
            raise AssertionError(f"Should fail before any Vast/SSH call, got: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            missing_key = Path(td) / "nonexistent_ed25519"
            env_without_key = {k: v for k, v in vr.os.environ.items() if k != "VAST_SSH_IDENTITY_FILE"}
            with (
                mock.patch.object(vr, "DEFAULT_SSH_IDENTITY_FILE", missing_key),
                mock.patch.dict(vr.os.environ, env_without_key, clear=True),
            ):
                with self.assertRaises(FileNotFoundError):
                    vr.execute_single_contract(
                        offer_budget=budget,
                        pin_profile=self.pin,
                        confirm_launch_review="att-5562419e",
                        artifacts_dir=Path(td) / "arts",
                        disk_gb=200.0,
                        hard_cap_usd=3.50,
                        max_lifetime_minutes=60,
                        exec_fn=fake_exec,
                    )
            self.assertEqual(calls["create"], 0)
            self.assertEqual(calls["ssh"], 0)

    def test_boot_deadline_clamps_probe_timeout_skips_sleep_and_captures_timeout_stderr(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        now = [0.0]
        alive = {"flag": False, "label": ""}
        probe_timeouts = []

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                alive["label"] = cmd[cmd.index("--label") + 1]
                alive["flag"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 730102}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 730102,
                            "label": alive["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "public_ipaddr": "192.0.2.11",
                            "ports": {"22/tcp": [{"HostPort": "40576"}]},
                            "ssh_host": "ssh6.vast.ai",
                            "ssh_port": 34670,
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                now[0] = 599.0
                return vr.CmdResult(0, "ssh://root@192.0.2.11:40576\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                self.assertEqual(timeout, 1)
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                alive["flag"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 730102}] if alive["flag"] else []), "")
            if cmd[0] == "ssh":
                probe_timeouts.append(timeout)
                self.assertEqual(timeout, 1)
                self.assertIn("ConnectTimeout=1", cmd)
                now[0] += float(timeout)
                raise subprocess.TimeoutExpired(
                    cmd=cmd,
                    timeout=timeout,
                    stderr=b"debug1: kex_exchange_identification banner timeout",
                )
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda dt: now.__setitem__(0, now[0] + float(dt)),
                    clock_fn=lambda: now[0],
                )
            self.assertEqual(len(probe_timeouts), 1)
            self.assertIn("kex_exchange_identification banner timeout", str(ctx.exception))
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertLessEqual(receipt["teardown_started_elapsed_s"], 600.0)
            self.assertLessEqual(receipt["first_destroy_elapsed_s"], 600.0)
            self.assertEqual(len(receipt["ssh_probe_errors"]), 1)
            self.assertIn("kex_exchange_identification banner timeout", receipt["ssh_probe_errors"][0]["stderr"])

    def test_rc0_conflicting_create_streams_and_stdout_error_reconcile_by_exact_label(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )

        # Cases A & B: unrelated instances with same IDs must NEVER be sent to destroy.
        cases = [
            (
                "opposite_streams",
                vr.CmdResult(
                    0,
                    json.dumps({"success": True, "new_contract": 730101}),
                    json.dumps({"error": True, "status_code": 409, "id": 730202}),
                ),
                [
                    {"id": 730101, "label": "unrelated-fixture"},
                    {"id": 730202, "label": "other-fixture"},
                ],
            ),
            (
                "error_on_stdout_with_contract",
                vr.CmdResult(
                    0,
                    json.dumps({"error": True, "status_code": 400, "new_contract": 730101}),
                    "",
                ),
                [{"id": 730101, "label": "unrelated-fixture"}],
            ),
        ]

        for name, create_res, list_rows in cases:
            destroy_calls = []

            def fake_exec(cmd, timeout=120, _cr=create_res, _rows=list_rows, _dc=destroy_calls):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return self._fake_show_ssh_keys_ok()
                if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                    return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                if cmd[:3] == ["vastai", "create", "instance"]:
                    return _cr
                if cmd[:3] == ["vastai", "show", "instances"]:
                    return vr.CmdResult(0, json.dumps(_rows), "")
                if cmd[:3] == ["vastai", "destroy", "instance"]:
                    _dc.append(cmd)
                    return vr.CmdResult(0, json.dumps({"success": True}), "")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with tempfile.TemporaryDirectory() as td:
                art_dir = Path(td)
                with self.assertRaises(RuntimeError):
                    vr.execute_single_contract(
                        offer_budget=budget,
                        pin_profile=self.pin,
                        confirm_launch_review="att-5562419e",
                        artifacts_dir=art_dir,
                        disk_gb=200.0,
                        hard_cap_usd=3.50,
                        max_lifetime_minutes=60,
                        exec_fn=fake_exec,
                        sleep_fn=lambda _: None,
                        clock_fn=lambda: 100.0,
                    )
                self.assertEqual(destroy_calls, [], msg=name)
                receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
                self.assertFalse(receipt["confirmed_absent"], msg=name)
                self.assertEqual(receipt["ownership_status"], "unresolved_ambiguous_creation", msg=name)
                self.assertTrue(receipt["followup_required"], msg=name)
                self.assertEqual(receipt["reconciliation_polls"], vr.RECONCILE_MAX_POLLS, msg=name)

        # Case C: Same rc=0 stdout error+contract where an exact-label instance 888911 appears at t=15s -> destroys ONLY 888911.
        now = [0.0]
        state = {"label": None, "alive": False}
        destroy_ids = []

        def fake_exec_exact_label(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                state["alive"] = True
                return vr.CmdResult(0, json.dumps({"error": True, "status_code": 400, "new_contract": 730101}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 730101, "label": "unrelated-fixture"}]
                if state["alive"] and now[0] >= 15.0:
                    rows.append({"id": 888911, "label": state["label"]})
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                self.assertEqual(cmd[3], "888911")
                row = {"id": 888911, "label": state["label"]} if state["alive"] else {"instances": None}
                return vr.CmdResult(0, json.dumps(row), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                destroy_ids.append(cmd[3])
                self.assertEqual(cmd[3], "888911")
                state["alive"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx_c:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec_exact_label,
                    sleep_fn=lambda dt: now.__setitem__(0, now[0] + float(dt)),
                    clock_fn=lambda: now[0],
                )
            self.assertIn("destroyed=True", str(ctx_c.exception))
            self.assertEqual(destroy_ids, ["888911"])
            receipt_c = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt_c["confirmed_absent"])
            self.assertEqual(receipt_c["discovered_orphan_ids"], [888911])
            self.assertEqual(receipt_c["first_destroy_elapsed_s"], 15.0)

    def test_destroy_http_503_with_stale_lists_and_live_detail_stays_unresolved(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()
        detail_crosschecked = {"count": 0}
        destroy_count = {"count": 0, "label": ""}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                destroy_count["label"] = cmd[cmd.index("--label") + 1]
                return vr.CmdResult(0, json.dumps({"new_contract": 732001}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                if destroy_count["count"] > 0:
                    detail_crosschecked["count"] += 1
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 732001,
                            "label": destroy_count["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "public_ipaddr": "192.0.2.10",
                            "ports": {"22/tcp": [{"HostPort": "40576"}]},
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                destroy_count["count"] += 1
                return vr.CmdResult(
                    0,
                    "",
                    json.dumps(
                        {"error": True, "status_code": 503, "msg": "offline fixture upstream unavailable"}
                    ),
                )
            if cmd[:3] == ["vastai", "show", "instances"]:
                # Stale account lists omit live instance 732001
                return vr.CmdResult(0, json.dumps([{"id": 999001, "label": "unrelated"}]), "")
            if cmd[0] == "ssh":
                remote_part = cmd[-1]
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in payloads.items():
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src:
                    dst.write_bytes(payloads[src.split(":", 1)[1]])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("destroyed=False", str(ctx.exception))
            self.assertIn("ownership_status=unresolved_destroy_unconfirmed", str(ctx.exception))
            self.assertEqual(destroy_count["count"], 8)
            # Seven retry ownership checks and the final absence cross-check follow the initial DELETE.
            self.assertEqual(detail_crosschecked["count"], 8)
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["verdict_verification"]["verified"])
            self.assertFalse(receipt["destroy_acknowledged"])
            self.assertEqual(len(receipt["destroy_attempt_timestamps_s"]), 8)
            self.assertFalse(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "unresolved_destroy_unconfirmed")
            self.assertTrue(receipt["followup_required"])
            self.assertEqual(receipt["followup_run_label"], receipt["run_label"])
            self.assertTrue(receipt["detail_crosscheck"]["checked"])
            self.assertEqual(receipt["detail_crosscheck"]["status"], "live")

    def test_destroy_http_503_with_stale_lists_and_unavailable_detail_stays_unresolved(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()
        destroy_count = {"count": 0, "label": ""}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                destroy_count["label"] = cmd[cmd.index("--label") + 1]
                return vr.CmdResult(0, json.dumps({"new_contract": 732002}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                if destroy_count["count"] > 0:
                    return vr.CmdResult(
                        0, "", json.dumps({"error": True, "status_code": 503, "msg": "detail unavailable"})
                    )
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 732002,
                            "label": destroy_count["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "public_ipaddr": "192.0.2.10",
                            "ports": {"22/tcp": [{"HostPort": "40576"}]},
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                destroy_count["count"] += 1
                return vr.CmdResult(0, "", json.dumps({"error": True, "status_code": 503, "msg": "busy"}))
            if cmd[:3] == ["vastai", "show", "instances"]:
                return vr.CmdResult(0, json.dumps([{"id": 999001, "label": "unrelated"}]), "")
            if cmd[0] == "ssh":
                remote_part = cmd[-1]
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in payloads.items():
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src:
                    dst.write_bytes(payloads[src.split(":", 1)[1]])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("destroyed=False", str(ctx.exception))
            self.assertIn("ownership_status=unresolved_destroy_unconfirmed", str(ctx.exception))
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt["destroy_acknowledged"])
            self.assertFalse(receipt["confirmed_absent"])
            self.assertTrue(receipt["followup_required"])
            self.assertTrue(receipt["detail_crosscheck"]["checked"])
            self.assertEqual(receipt["detail_crosscheck"]["status"], "unavailable")

    def test_destroy_transient_503_retries_and_confirms_actual_removal(self):
        self.assertEqual(
            vr._classify_destroy_response(vr.CmdResult(0, json.dumps({"success": False, "msg": "busy"}), ""))[0],
            "error",
        )
        self.assertEqual(
            vr._classify_destroy_response(
                vr.CmdResult(0, "", json.dumps({"error": True, "status_code": 404, "msg": "not found"}))
            )[0],
            "not_found",
        )
        self.assertEqual(
            vr._classify_destroy_response(vr.CmdResult(0, "", "")),
            ("silent_unconfirmed", "vast_cli_rc0_empty_unconfirmed"),
        )

        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()
        state = {"alive": False, "destroy_calls": 0, "label": ""}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                state["alive"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 732003}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                if not state["alive"]:
                    return vr.CmdResult(0, json.dumps({"instances": None}), "")
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 732003,
                            "label": state["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "public_ipaddr": "192.0.2.10",
                            "ports": {"22/tcp": [{"HostPort": "40576"}]},
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                state["destroy_calls"] += 1
                if state["destroy_calls"] == 1:
                    return vr.CmdResult(
                        0, "", json.dumps({"error": True, "status_code": 503, "msg": "transient 503"})
                    )
                state["alive"] = False
                # Real Vast CLI `destroy instance --raw` prints empty stdout and empty stderr on HTTP 200.
                return vr.CmdResult(0, "", "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 732003}] if state["alive"] else []
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[0] == "ssh":
                remote_part = cmd[-1]
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in payloads.items():
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src:
                    dst.write_bytes(payloads[src.split(":", 1)[1]])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            receipt = vr.execute_single_contract(
                offer_budget=budget,
                pin_profile=self.pin,
                confirm_launch_review="att-5562419e",
                artifacts_dir=art_dir,
                disk_gb=200.0,
                hard_cap_usd=3.50,
                max_lifetime_minutes=60,
                exec_fn=fake_exec,
                sleep_fn=lambda _: None,
                clock_fn=lambda: 100.0,
            )
            self.assertFalse(state["alive"])
            self.assertEqual(len(receipt["destroy_attempt_timestamps_s"]), 2)
            self.assertFalse(receipt["destroy_acknowledged"])
            self.assertTrue(receipt["destroy_silent_unconfirmed"])
            self.assertEqual(receipt["destroy_state"], "silent_unconfirmed")
            self.assertTrue(receipt["detail_crosscheck"]["checked"])
            self.assertEqual(receipt["detail_crosscheck"]["status"], "absent")
            self.assertTrue(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "confirmed_absent")
            self.assertFalse(receipt["followup_required"])
            self.assertTrue(receipt["verdict_verification"]["verified"])

    def test_silent_destroy_declined_with_stale_lists_and_live_or_unavailable_detail_stays_unresolved(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()

        for detail_mode in ("live", "unavailable"):
            state = {"label": "", "destroy_calls": 0, "detail_after_destroy": 0}

            def fake_exec(cmd, timeout=120, _mode=detail_mode, _state=state):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return self._fake_show_ssh_keys_ok()
                if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                    return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                if cmd[:3] == ["vastai", "create", "instance"]:
                    _state["label"] = cmd[cmd.index("--label") + 1]
                    return vr.CmdResult(0, json.dumps({"new_contract": 732001}), "")
                if cmd[:3] == ["vastai", "show", "instance"]:
                    if _state["destroy_calls"] > 0:
                        _state["detail_after_destroy"] += 1
                        if _mode == "unavailable":
                            return vr.CmdResult(
                                0, "", json.dumps({"error": True, "status_code": 503, "msg": "detail unavailable"})
                            )
                    return vr.CmdResult(
                        0,
                        json.dumps(
                            {
                                "id": 732001,
                                "label": _state["label"],
                                "actual_status": "running",
                                "dph_total": 1.0,
                                "public_ipaddr": "192.0.2.10",
                                "ports": {"22/tcp": [{"HostPort": "40576"}]},
                            }
                        ),
                        "",
                    )
                if cmd[:2] == ["vastai", "ssh-url"]:
                    return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
                if cmd[:3] == ["vastai", "attach", "ssh"]:
                    return vr.CmdResult(0, "{'success': True}\n", "")
                if cmd[:3] == ["vastai", "destroy", "instance"]:
                    _state["destroy_calls"] += 1
                    # Silent empty rc=0 from Vast CLI destroy__instance even when API returned success=false.
                    return vr.CmdResult(0, "", "")
                if cmd[:3] == ["vastai", "show", "instances"]:
                    # Stale valid account lists omit active instance 732001.
                    return vr.CmdResult(0, json.dumps([{"id": 999001, "label": "unrelated"}]), "")
                if cmd[0] == "ssh":
                    remote_part = cmd[-1]
                    if "test -f " in remote_part and "sha256sum" in remote_part:
                        for rpath, data in payloads.items():
                            if rpath in remote_part:
                                d = hashlib.sha256(data).hexdigest()
                                return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                    return vr.CmdResult(0, "ok\n", "")
                if cmd[0] == "scp":
                    src = cmd[-2]
                    dst = Path(cmd[-1])
                    if ":" in src:
                        dst.write_bytes(payloads[src.split(":", 1)[1]])
                    return vr.CmdResult(0, "", "")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with tempfile.TemporaryDirectory() as td:
                art_dir = Path(td)
                with self.assertRaises(RuntimeError) as ctx:
                    vr.execute_single_contract(
                        offer_budget=budget,
                        pin_profile=self.pin,
                        confirm_launch_review="att-5562419e",
                        artifacts_dir=art_dir,
                        disk_gb=200.0,
                        hard_cap_usd=3.50,
                        max_lifetime_minutes=60,
                        exec_fn=fake_exec,
                        sleep_fn=lambda _: None,
                        clock_fn=lambda: 100.0,
                    )
                self.assertIn("destroyed=False", str(ctx.exception), msg=detail_mode)
                self.assertIn("ownership_status=unresolved_destroy_unconfirmed", str(ctx.exception), msg=detail_mode)
                self.assertGreaterEqual(state["detail_after_destroy"], 1, msg=detail_mode)
                receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
                self.assertTrue(receipt["verdict_verification"]["verified"], msg=detail_mode)
                self.assertFalse(receipt["destroy_acknowledged"], msg=detail_mode)
                self.assertTrue(receipt["destroy_silent_unconfirmed"], msg=detail_mode)
                self.assertEqual(receipt["destroy_state"], "silent_unconfirmed", msg=detail_mode)
                self.assertFalse(receipt["confirmed_absent"], msg=detail_mode)
                self.assertEqual(receipt["ownership_status"], "unresolved_destroy_unconfirmed", msg=detail_mode)
                self.assertTrue(receipt["followup_required"], msg=detail_mode)
                self.assertEqual(receipt["followup_run_label"], receipt["run_label"], msg=detail_mode)
                self.assertTrue(receipt["detail_crosscheck"]["checked"], msg=detail_mode)
                self.assertEqual(receipt["detail_crosscheck"]["status"], detail_mode, msg=detail_mode)

    def test_silent_destroy_genuine_removal_closes_with_affirmative_detail_absence(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()

        for absent_detail in (
            vr.CmdResult(0, json.dumps({"instances": None}), ""),
            vr.CmdResult(0, "", json.dumps({"error": True, "status_code": 404, "msg": "not found"})),
        ):
            state = {"label": "", "alive": False, "destroy_calls": 0}

            def fake_exec(cmd, timeout=120, _absent=absent_detail, _state=state):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return self._fake_show_ssh_keys_ok()
                if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                    return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                if cmd[:3] == ["vastai", "create", "instance"]:
                    _state["label"] = cmd[cmd.index("--label") + 1]
                    _state["alive"] = True
                    return vr.CmdResult(0, json.dumps({"new_contract": 732004}), "")
                if cmd[:3] == ["vastai", "show", "instance"]:
                    if not _state["alive"]:
                        return _absent
                    return vr.CmdResult(
                        0,
                        json.dumps(
                            {
                                "id": 732004,
                                "label": _state["label"],
                                "actual_status": "running",
                                "dph_total": 1.0,
                                "public_ipaddr": "192.0.2.10",
                                "ports": {"22/tcp": [{"HostPort": "40576"}]},
                            }
                        ),
                        "",
                    )
                if cmd[:2] == ["vastai", "ssh-url"]:
                    return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
                if cmd[:3] == ["vastai", "attach", "ssh"]:
                    return vr.CmdResult(0, "{'success': True}\n", "")
                if cmd[:3] == ["vastai", "destroy", "instance"]:
                    _state["destroy_calls"] += 1
                    _state["alive"] = False
                    return vr.CmdResult(0, "", "")
                if cmd[:3] == ["vastai", "show", "instances"]:
                    rows = [{"id": 732004, "label": _state["label"]}] if _state["alive"] else []
                    return vr.CmdResult(0, json.dumps(rows), "")
                if cmd[0] == "ssh":
                    remote_part = cmd[-1]
                    if "test -f " in remote_part and "sha256sum" in remote_part:
                        for rpath, data in payloads.items():
                            if rpath in remote_part:
                                d = hashlib.sha256(data).hexdigest()
                                return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                    return vr.CmdResult(0, "ok\n", "")
                if cmd[0] == "scp":
                    src = cmd[-2]
                    dst = Path(cmd[-1])
                    if ":" in src:
                        dst.write_bytes(payloads[src.split(":", 1)[1]])
                    return vr.CmdResult(0, "", "")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with tempfile.TemporaryDirectory() as td:
                art_dir = Path(td)
                receipt = vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
                self.assertEqual(state["destroy_calls"], 1)
                self.assertFalse(state["alive"])
                self.assertFalse(receipt["destroy_acknowledged"])
                self.assertTrue(receipt["destroy_silent_unconfirmed"])
                self.assertTrue(receipt["detail_crosscheck"]["checked"])
                self.assertEqual(receipt["detail_crosscheck"]["status"], "absent")
                self.assertTrue(receipt["confirmed_absent"])
                self.assertEqual(receipt["ownership_status"], "confirmed_absent")
                self.assertFalse(receipt["followup_required"])
                self.assertTrue(receipt["verdict_verification"]["verified"])

    def test_clean_create_foreign_label_aborts_before_ssh_and_reconciles_owned_label(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        state = {
            "label": "",
            "owned_active": False,
            "peer_active": True,
            "ssh_calls": 0,
            "scp_calls": 0,
            "ssh_url_calls": 0,
            "attach_calls": 0,
            "destroy_ids": [],
        }

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                state["owned_active"] = True
                # Mismatched foreign contract ID 732002 returned while 732001 bears our exact run_label.
                return vr.CmdResult(0, json.dumps({"success": True, "new_contract": 732002}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                req_id = int(cmd[3])
                if req_id == 732002:
                    return vr.CmdResult(
                        0,
                        json.dumps(
                            {
                                "id": 732002,
                                "label": "other-project-fixture",
                                "actual_status": "running",
                                "dph_total": 1.0,
                                "public_ipaddr": "192.0.2.10",
                                "ports": {"22/tcp": [{"HostPort": "40576"}]},
                            }
                        ),
                        "",
                    )
                if req_id == 732001:
                    if not state["owned_active"]:
                        return vr.CmdResult(0, json.dumps({"instances": None}), "")
                    return vr.CmdResult(
                        0,
                        json.dumps({"id": 732001, "label": state["label"], "actual_status": "running"}),
                        "",
                    )
                raise AssertionError(f"Unexpected show instance id: {req_id}")
            if cmd[:2] == ["vastai", "ssh-url"]:
                state["ssh_url_calls"] += 1
                return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                state["attach_calls"] += 1
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 732002, "label": "other-project-fixture"}]
                if state["owned_active"]:
                    rows.append({"id": 732001, "label": state["label"]})
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                state["destroy_ids"].append(cmd[3])
                self.assertEqual(cmd[3], "732001")
                state["owned_active"] = False
                return vr.CmdResult(0, "", "")
            if cmd[0] == "ssh":
                state["ssh_calls"] += 1
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                state["scp_calls"] += 1
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("Ownership mismatch on created instance 732002", str(ctx.exception))
            self.assertIn("destroyed=True", str(ctx.exception))
            self.assertEqual(state["ssh_calls"], 0)
            self.assertEqual(state["scp_calls"], 0)
            self.assertEqual(state["ssh_url_calls"], 0)
            self.assertEqual(state["attach_calls"], 0)
            self.assertEqual(state["destroy_ids"], ["732001"])
            self.assertTrue(state["peer_active"])
            self.assertFalse(state["owned_active"])
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt["ownership_verified"])
            self.assertFalse(receipt["ssh_key_attach"]["attempted"])
            self.assertEqual(receipt["ownership_mismatch"]["returned_instance_id"], 732002)
            self.assertEqual(receipt["ownership_mismatch"]["observed_label"], "other-project-fixture")
            self.assertEqual(receipt["discovered_orphan_ids"], [732001])
            self.assertTrue(receipt["confirmed_absent"])
            self.assertEqual(receipt["ownership_status"], "confirmed_absent")
            self.assertFalse(receipt["followup_required"])

    def test_clean_create_foreign_or_unlabeled_without_owned_contract_keeps_run_label_unresolved(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )

        for mode, detail_payload, expected_reason_prefix in (
            (
                "foreign_label_no_owned",
                {
                    "id": 732002,
                    "label": "other-project-fixture",
                    "actual_status": "running",
                    "dph_total": 1.0,
                    "public_ipaddr": "192.0.2.10",
                    "ports": {"22/tcp": [{"HostPort": "40576"}]},
                },
                "label_mismatch:",
            ),
            (
                "missing_label_no_owned",
                {
                    "id": 732002,
                    "actual_status": "running",
                    "dph_total": 1.0,
                    "public_ipaddr": "192.0.2.10",
                    "ports": {"22/tcp": [{"HostPort": "40576"}]},
                },
                "missing_or_empty_label",
            ),
        ):
            state = {"ssh_calls": 0, "scp_calls": 0, "ssh_url_calls": 0, "attach_calls": 0, "destroy_ids": []}

            def fake_exec(cmd, timeout=120, _detail=detail_payload, _state=state):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return self._fake_show_ssh_keys_ok()
                if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                    return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                if cmd[:3] == ["vastai", "create", "instance"]:
                    return vr.CmdResult(0, json.dumps({"success": True, "new_contract": 732002}), "")
                if cmd[:3] == ["vastai", "show", "instance"]:
                    self.assertEqual(cmd[3], "732002")
                    return vr.CmdResult(0, json.dumps(_detail), "")
                if cmd[:2] == ["vastai", "ssh-url"]:
                    _state["ssh_url_calls"] += 1
                    return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
                if cmd[:3] == ["vastai", "attach", "ssh"]:
                    _state["attach_calls"] += 1
                    return vr.CmdResult(0, "{'success': True}\n", "")
                if cmd[:3] == ["vastai", "show", "instances"]:
                    return vr.CmdResult(0, json.dumps([{"id": 732002, "label": "other-project-fixture"}]), "")
                if cmd[:3] == ["vastai", "destroy", "instance"]:
                    _state["destroy_ids"].append(cmd[3])
                    return vr.CmdResult(0, "", "")
                if cmd[0] == "ssh":
                    _state["ssh_calls"] += 1
                    return vr.CmdResult(0, "ok\n", "")
                if cmd[0] == "scp":
                    _state["scp_calls"] += 1
                    return vr.CmdResult(0, "", "")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with tempfile.TemporaryDirectory() as td:
                art_dir = Path(td)
                with self.assertRaises(RuntimeError) as ctx:
                    vr.execute_single_contract(
                        offer_budget=budget,
                        pin_profile=self.pin,
                        confirm_launch_review="att-5562419e",
                        artifacts_dir=art_dir,
                        disk_gb=200.0,
                        hard_cap_usd=3.50,
                        max_lifetime_minutes=60,
                        exec_fn=fake_exec,
                        sleep_fn=lambda _: None,
                        clock_fn=lambda: 100.0,
                    )
                self.assertIn("ownership_status=unresolved_ambiguous_creation", str(ctx.exception), msg=mode)
                self.assertEqual(state["ssh_calls"], 0, msg=mode)
                self.assertEqual(state["scp_calls"], 0, msg=mode)
                self.assertEqual(state["ssh_url_calls"], 0, msg=mode)
                self.assertEqual(state["attach_calls"], 0, msg=mode)
                self.assertEqual(state["destroy_ids"], [], msg=mode)
                receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
                self.assertFalse(receipt["ownership_verified"], msg=mode)
                self.assertFalse(receipt["ssh_key_attach"]["attempted"], msg=mode)
                self.assertTrue(
                    receipt["ownership_mismatch"]["reason"].startswith(expected_reason_prefix),
                    msg=mode,
                )
                self.assertFalse(receipt["confirmed_absent"], msg=mode)
                self.assertEqual(receipt["ownership_status"], "unresolved_ambiguous_creation", msg=mode)
                self.assertTrue(receipt["followup_required"], msg=mode)
                self.assertEqual(receipt["followup_run_label"], receipt["run_label"], msg=mode)
                self.assertEqual(receipt["reconciliation_polls"], vr.RECONCILE_MAX_POLLS, msg=mode)

    def test_late_ownership_conflict_disowns_invalidates_ssh_skips_salvage_and_reconciles_owned(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )

        for has_owned_replacement in (True, False):
            state = {
                "label": "",
                "uploaded": False,
                "disowned": False,
                "old_id_active": True,
                "owned_active": has_owned_replacement,
                "ssh_calls": 0,
                "scp_calls": 0,
                "ssh_after_disown": 0,
                "scp_after_disown": 0,
                "destroy_ids": [],
            }

            def fake_exec(cmd, timeout=120, _has_owned=has_owned_replacement, _state=state):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return self._fake_show_ssh_keys_ok()
                if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                    return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                if cmd[:3] == ["vastai", "create", "instance"]:
                    _state["label"] = cmd[cmd.index("--label") + 1]
                    return vr.CmdResult(0, json.dumps({"success": True, "new_contract": 732001}), "")
                if cmd[:3] == ["vastai", "show", "instance"]:
                    req_id = int(cmd[3])
                    if req_id == 732001:
                        if _state["uploaded"]:
                            _state["disowned"] = True
                            obs_label = "other-project-fixture"
                        else:
                            obs_label = _state["label"]
                        return vr.CmdResult(
                            0,
                            json.dumps(
                                {
                                    "id": 732001,
                                    "label": obs_label,
                                    "actual_status": "running",
                                    "dph_total": 1.0,
                                    "public_ipaddr": "192.0.2.10",
                                    "ports": {"22/tcp": [{"HostPort": "40576"}]},
                                }
                            ),
                            "",
                        )
                    if req_id == 732002:
                        if not _state["owned_active"]:
                            return vr.CmdResult(0, json.dumps({"instances": None}), "")
                        return vr.CmdResult(
                            0,
                            json.dumps({"id": 732002, "label": _state["label"], "actual_status": "running"}),
                            "",
                        )
                    raise AssertionError(f"Unexpected show instance id: {req_id}")
                if cmd[:2] == ["vastai", "ssh-url"]:
                    return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
                if cmd[:3] == ["vastai", "attach", "ssh"]:
                    return vr.CmdResult(0, "{'success': True}\n", "")
                if cmd[:3] == ["vastai", "show", "instances"]:
                    rows = [{"id": 732001, "label": "other-project-fixture"}]
                    if _state["owned_active"]:
                        rows.append({"id": 732002, "label": _state["label"]})
                    return vr.CmdResult(0, json.dumps(rows), "")
                if cmd[:3] == ["vastai", "destroy", "instance"]:
                    _state["destroy_ids"].append(cmd[3])
                    self.assertEqual(cmd[3], "732002")
                    _state["owned_active"] = False
                    return vr.CmdResult(0, "", "")
                if cmd[0] == "ssh":
                    _state["ssh_calls"] += 1
                    if _state["disowned"]:
                        _state["ssh_after_disown"] += 1
                    return vr.CmdResult(0, "ok\n", "")
                if cmd[0] == "scp":
                    _state["scp_calls"] += 1
                    if _state["disowned"]:
                        _state["scp_after_disown"] += 1
                    else:
                        _state["uploaded"] = True
                    return vr.CmdResult(0, "", "")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with tempfile.TemporaryDirectory() as td:
                art_dir = Path(td)
                with self.assertRaises(RuntimeError) as ctx:
                    vr.execute_single_contract(
                        offer_budget=budget,
                        pin_profile=self.pin,
                        confirm_launch_review="att-5562419e",
                        artifacts_dir=art_dir,
                        disk_gb=200.0,
                        hard_cap_usd=3.50,
                        max_lifetime_minutes=60,
                        exec_fn=fake_exec,
                        sleep_fn=lambda _: None,
                        clock_fn=lambda: 100.0,
                    )
                self.assertIn("Ownership mismatch on created instance 732001", str(ctx.exception))
                self.assertGreaterEqual(state["ssh_calls"], 2)
                self.assertEqual(state["scp_calls"], 1)
                self.assertEqual(state["ssh_after_disown"], 0)
                self.assertEqual(state["scp_after_disown"], 0)
                self.assertTrue(state["old_id_active"])
                self.assertFalse(state["owned_active"])
                receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
                self.assertFalse(receipt["ownership_verified"])
                self.assertTrue(receipt["ssh_key_attach"]["attached"])
                self.assertEqual(receipt["ownership_mismatch"]["returned_instance_id"], 732001)
                self.assertEqual(receipt["ownership_mismatch"]["observed_label"], "other-project-fixture")
                self.assertIsNone(receipt["ssh_selected_endpoint"])
                self.assertEqual(receipt["collected_artifacts"], [])
                if has_owned_replacement:
                    self.assertIn("destroyed=True", str(ctx.exception))
                    self.assertEqual(state["destroy_ids"], ["732002"])
                    self.assertEqual(receipt["discovered_orphan_ids"], [732002])
                    self.assertTrue(receipt["confirmed_absent"])
                    self.assertEqual(receipt["ownership_status"], "confirmed_absent")
                    self.assertFalse(receipt["followup_required"])
                    self.assertEqual(receipt["detail_crosscheck"]["status"], "absent")
                else:
                    self.assertIn("ownership_status=unresolved_ambiguous_creation", str(ctx.exception))
                    self.assertEqual(state["destroy_ids"], [])
                    self.assertFalse(receipt["confirmed_absent"])
                    self.assertEqual(receipt["ownership_status"], "unresolved_ambiguous_creation")
                    self.assertTrue(receipt["followup_required"])
                    self.assertEqual(receipt["followup_run_label"], receipt["run_label"])

    def test_excluded_host_ip_rejects_failed_host_by_default_and_via_cli_flag(self):
        failed_offer = _make_good_offer(id=62003019, public_ipaddr="174.78.228.101")
        failed_au_offer = _make_good_offer(id=62588623, public_ipaddr="162.43.170.108")
        failed_nj_offer = _make_good_offer(id=59348989, public_ipaddr="138.89.46.158")
        failed_reip_m1 = _make_good_offer(id=62599901, public_ipaddr="203.0.113.50", machine_id=42607)
        failed_reip_m2 = _make_good_offer(id=62599902, public_ipaddr="203.0.113.50", machine_id=144531)
        failed_reip_m3 = _make_good_offer(id=62599905, public_ipaddr="203.0.113.50", machine_id=154836)
        failed_reip_h1 = _make_good_offer(id=62599903, public_ipaddr="203.0.113.51", host_id=93835)
        failed_reip_h2 = _make_good_offer(id=62599904, public_ipaddr="203.0.113.51", host_id=540159)
        failed_reip_h3 = _make_good_offer(id=62599906, public_ipaddr="203.0.113.51", host_id=582923)
        healthy_offer = _make_good_offer(id=62003099, public_ipaddr="203.0.113.99")

        b_def = vr.compute_contract_budget(
            failed_offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        self.assertFalse(b_def["accepted"])
        self.assertEqual(b_def["reject_reasons"], ["excluded_host_ip:174.78.228.101"])
        self.assertEqual(b_def["public_ipaddr"], "174.78.228.101")

        b_au = vr.compute_contract_budget(
            failed_au_offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        self.assertFalse(b_au["accepted"])
        self.assertEqual(b_au["reject_reasons"], ["excluded_host_ip:162.43.170.108"])

        b_nj = vr.compute_contract_budget(
            failed_nj_offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        self.assertFalse(b_nj["accepted"])
        self.assertEqual(b_nj["reject_reasons"], ["excluded_host_ip:138.89.46.158"])

        for bad_offer, expected_reason in (
            (failed_reip_m1, "excluded_machine_id:42607"),
            (failed_reip_m2, "excluded_machine_id:144531"),
            (failed_reip_m3, "excluded_machine_id:154836"),
            (failed_reip_h1, "excluded_host_id:93835"),
            (failed_reip_h2, "excluded_host_id:540159"),
            (failed_reip_h3, "excluded_host_id:582923"),
        ):
            with self.subTest(offer_id=bad_offer["id"], expected_reason=expected_reason):
                res = vr.compute_contract_budget(
                    bad_offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
                )
                self.assertFalse(res["accepted"])
                self.assertEqual(res["reject_reasons"], [expected_reason])

        b_nj_all = vr.compute_contract_budget(
            _make_good_offer(
                id=59348989,
                public_ipaddr="138.89.46.158",
                machine_id=154836,
                host_id=582923,
            ),
            primary_weights_bytes=self.weights_bytes,
            account_credit_usd=15.0,
        )
        self.assertFalse(b_nj_all["accepted"])
        self.assertEqual(
            b_nj_all["reject_reasons"],
            [
                "excluded_host_ip:138.89.46.158",
                "excluded_machine_id:154836",
                "excluded_host_id:582923",
            ],
        )

        for changes in (
            {"public_ipaddr": None},
            {"machine_id": None},
            {"machine_id": False},
            {"machine_id": 0},
            {"host_id": None},
            {"host_id": "invalid"},
            {"dph_base": float("nan")},
            {"storage_cost": -1},
        ):
            with self.subTest(changes=changes):
                self.assertFalse(vr.compute_contract_budget(
                    _make_good_offer(**changes), primary_weights_bytes=self.weights_bytes,
                )["accepted"])

        b_opt_out = vr.compute_contract_budget(
            failed_offer,
            primary_weights_bytes=self.weights_bytes,
            account_credit_usd=15.0,
            excluded_host_ips=(),
        )
        self.assertTrue(b_opt_out["accepted"])

        accepted, rejected = vr.evaluate_offers(
            [
                failed_offer,
                failed_au_offer,
                failed_nj_offer,
                failed_reip_m2,
                failed_reip_m3,
                failed_reip_h2,
                failed_reip_h3,
                healthy_offer,
            ],
            primary_weights_bytes=self.weights_bytes,
            hard_cap_usd=3.50,
            max_lifetime_minutes=60,
            disk_gb=200.0,
            other_ingress_gb=6.0,
            egress_gb=1.0,
            safety_buffer_usd=0.25,
            account_credit_usd=15.0,
        )
        self.assertEqual([o["offer_id"] for o in accepted], [62003099])
        self.assertEqual(
            sorted(o["offer_id"] for o in rejected),
            [59348989, 62003019, 62588623, 62599902, 62599904, 62599905, 62599906],
        )

        buf = io.StringIO()
        with (
            mock.patch.object(vr, "query_vast_user_and_offers") as q,
            contextlib.redirect_stdout(buf),
        ):
            q.return_value = ({"credit": 15.0}, [failed_offer, healthy_offer])
            rc = vr.main(["--exclude-host-ip", "203.0.113.99", "--json"])
        self.assertEqual(rc, 1)
        out_cli = json.loads(buf.getvalue())
        self.assertEqual(out_cli["accepted_count"], 0)
        self.assertEqual(
            out_cli["policy"]["excluded_host_ips"],
            ["174.78.228.101", "162.43.170.108", "138.89.46.158", "203.0.113.99"],
        )
        self.assertEqual(out_cli["policy"]["excluded_machine_ids"], [42607, 144531, 154836])
        self.assertEqual(out_cli["policy"]["excluded_host_ids"], [93835, 540159, 582923, 464552, 151822])

        for extra_flag, exp_key, exp_val in (
            (["--exclude-machine-id", "900001"], "excluded_machine_ids", [42607, 144531, 154836, 900001]),
            (["--exclude-host-id", "900002"], "excluded_host_ids", [93835, 540159, 582923, 464552, 151822, 900002]),
        ):
            buf_id = io.StringIO()
            with (
                mock.patch.object(vr, "query_vast_user_and_offers") as q_id,
                contextlib.redirect_stdout(buf_id),
            ):
                q_id.return_value = ({"credit": 15.0}, [healthy_offer])
                rc_id = vr.main([*extra_flag, "--json"])
            self.assertEqual(rc_id, 1)
            out_id = json.loads(buf_id.getvalue())
            self.assertEqual(out_id["accepted_count"], 0)
            self.assertEqual(out_id["policy"][exp_key], exp_val)

        with (
            mock.patch.object(vr, "query_vast_user_and_offers", return_value=({"credit": 15.0}, [healthy_offer])),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(vr.main(["--exclude-machine-id", "not-an-int", "--json"]), 2)

        buf_no_def = io.StringIO()
        with (
            mock.patch.object(vr, "query_vast_user_and_offers") as q2,
            contextlib.redirect_stdout(buf_no_def),
        ):
            q2.return_value = ({"credit": 15.0}, [failed_offer, failed_au_offer, failed_nj_offer, healthy_offer])
            rc2 = vr.main(["--no-default-excluded-host-ips", "--json"])
        self.assertEqual(rc2, 0)
        out_no_def = json.loads(buf_no_def.getvalue())
        self.assertEqual(out_no_def["accepted_count"], 4)
        self.assertEqual(out_no_def["policy"]["excluded_host_ips"], [])
        self.assertEqual(out_no_def["policy"]["excluded_machine_ids"], [])
        self.assertEqual(out_no_def["policy"]["excluded_host_ids"], [])

    def test_existing_key_response_must_match_provider_acknowledgement(self):
        message = "SSH key already associated with instance."
        payload = {"success": False, "msg": message}
        self.assertTrue(vr._classify_attach_ssh_response(vr.CmdResult(0, json.dumps(payload), ""))[0])
        for rc, body, stderr in (
            (1, payload, ""), (0, payload, "provider warning"), (0, dict(payload, status_code=503), ""),
            (0, dict(payload, error=True), ""), (0, dict(payload, success=0), ""),
            (0, {"msg": message}, ""), (0, dict(payload, msg=message + " Unknown key."), ""),
        ):
            with self.subTest(rc=rc, body=body, stderr=stderr):
                self.assertFalse(vr._classify_attach_ssh_response(vr.CmdResult(rc, json.dumps(body), stderr))[0])

    def test_attach_ssh_failure_aborts_before_probing_and_destroys_verified_instance(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        failure_modes = (
            (
                "stderr_503",
                vr.CmdResult(0, "", json.dumps({"error": True, "status_code": 503, "msg": "attach 503"})),
                "attach_ssh_stderr_error:503",
            ),
            (
                "python_dict_false",
                vr.CmdResult(0, "{'success': False, 'msg': 'invalid ssh key'}\n", ""),
                "attach_ssh_stdout_error:invalid ssh key",
            ),
            (
                "timeout_stderr",
                subprocess.TimeoutExpired(
                    cmd=["vastai", "attach", "ssh"], timeout=30, stderr=b"attach ssh timed out"
                ),
                "attach_ssh_exception:TimeoutExpired",
            ),
        )

        with tempfile.TemporaryDirectory() as key_td:
            id_path = Path(key_td) / "test_attach_ed25519"
            self.generate_identity(id_path)
            pub_text = Path(f"{id_path}.pub").read_text().strip()
            expected_pub_sha = hashlib.sha256(pub_text.encode("utf-8")).hexdigest()

            for mode_name, attach_outcome, expected_reason in failure_modes:
                state = {"label": "", "alive": False, "attach_calls": 0, "ssh_calls": 0, "scp_calls": 0, "destroy_ids": []}

                def fake_exec(cmd, timeout=120, _outcome=attach_outcome, _state=state):
                    if cmd[:3] == ["vastai", "show", "user"]:
                        return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                    if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                        return self._fake_show_ssh_keys_ok(pub_text)
                    if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                        return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                    if cmd[:3] == ["vastai", "create", "instance"]:
                        _state["label"] = cmd[cmd.index("--label") + 1]
                        _state["alive"] = True
                        return vr.CmdResult(0, json.dumps({"new_contract": 732001}), "")
                    if cmd[:3] == ["vastai", "show", "instance"]:
                        if not _state["alive"]:
                            return vr.CmdResult(0, json.dumps({"instances": None}), "")
                        return vr.CmdResult(
                            0,
                            json.dumps(
                                {
                                    "id": 732001,
                                    "label": _state["label"],
                                    "actual_status": "running",
                                    "dph_total": 1.0,
                                    "public_ipaddr": "192.0.2.10",
                                    "ports": {"22/tcp": [{"HostPort": "40576"}]},
                                }
                            ),
                            "",
                        )
                    if cmd[:2] == ["vastai", "ssh-url"]:
                        return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
                    if cmd[:3] == ["vastai", "attach", "ssh"]:
                        _state["attach_calls"] += 1
                        self.assertEqual(cmd[3], "732001")
                        self.assertEqual(cmd[4], pub_text)
                        if isinstance(_outcome, Exception):
                            raise _outcome
                        return _outcome
                    if cmd[:3] == ["vastai", "destroy", "instance"]:
                        _state["destroy_ids"].append(cmd[3])
                        _state["alive"] = False
                        return vr.CmdResult(0, "", "")
                    if cmd[:3] == ["vastai", "show", "instances"]:
                        rows = [{"id": 732001, "label": _state["label"]}] if _state["alive"] else []
                        return vr.CmdResult(0, json.dumps(rows), "")
                    if cmd[0] == "ssh":
                        _state["ssh_calls"] += 1
                        return vr.CmdResult(0, "ok\n", "")
                    if cmd[0] == "scp":
                        _state["scp_calls"] += 1
                        return vr.CmdResult(0, "", "")
                    raise AssertionError(f"Unexpected cmd: {cmd}")

                with tempfile.TemporaryDirectory() as td:
                    art_dir = Path(td)
                    with self.assertRaises(RuntimeError) as ctx:
                        vr.execute_single_contract(
                            offer_budget=budget,
                            pin_profile=self.pin,
                            confirm_launch_review="att-5562419e",
                            artifacts_dir=art_dir,
                            disk_gb=200.0,
                            hard_cap_usd=3.50,
                            max_lifetime_minutes=60,
                            ssh_identity_file=id_path,
                            exec_fn=fake_exec,
                            sleep_fn=lambda _: None,
                            clock_fn=lambda: 100.0,
                        )
                    self.assertIn("vastai attach ssh failed", str(ctx.exception), msg=mode_name)
                    self.assertIn("destroyed=True", str(ctx.exception), msg=mode_name)
                    self.assertEqual(state["attach_calls"], 1, msg=mode_name)
                    self.assertEqual(state["ssh_calls"], 0, msg=mode_name)
                    self.assertEqual(state["scp_calls"], 0, msg=mode_name)
                    self.assertEqual(state["destroy_ids"], ["732001"], msg=mode_name)
                    self.assertFalse(state["alive"], msg=mode_name)
                    receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
                    self.assertTrue(receipt["ownership_verified"], msg=mode_name)
                    self.assertTrue(receipt["ssh_key_attach"]["attempted"], msg=mode_name)
                    self.assertFalse(receipt["ssh_key_attach"]["attached"], msg=mode_name)
                    self.assertEqual(receipt["ssh_key_attach"]["instance_id"], 732001, msg=mode_name)
                    self.assertEqual(receipt["ssh_key_attach"]["public_key_sha256"], expected_pub_sha, msg=mode_name)
                    self.assertEqual(receipt["ssh_key_attach"]["reason"], expected_reason, msg=mode_name)
                    self.assertTrue(receipt["confirmed_absent"], msg=mode_name)
                    self.assertEqual(receipt["ownership_status"], "confirmed_absent", msg=mode_name)
                    self.assertFalse(receipt["followup_required"], msg=mode_name)

    def test_lost_ownership_before_attach_ssh_never_attaches_or_probes_and_reconciles_owned(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )

        for has_owned_replacement, detail_failure in (
            (True, None), (False, None), (False, "stderr"), (False, "missing_id"),
            (False, "timeout"), (False, "bad_json"), (False, "empty"), (False, "returncode"),
        ):
            state = {
                "label": "",
                "boot_done": False,
                "old_id_active": True,
                "owned_active": has_owned_replacement,
                "attach_calls": 0,
                "ssh_calls": 0,
                "scp_calls": 0,
                "destroy_ids": [],
            }

            def fake_exec(cmd, timeout=120, _state=state):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return self._fake_show_ssh_keys_ok()
                if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                    return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
                if cmd[:3] == ["vastai", "create", "instance"]:
                    _state["label"] = cmd[cmd.index("--label") + 1]
                    return vr.CmdResult(0, json.dumps({"success": True, "new_contract": 732001}), "")
                if cmd[:3] == ["vastai", "show", "instance"]:
                    req_id = int(cmd[3])
                    if req_id == 732001:
                        if _state["boot_done"] and detail_failure is not None:
                            expected = json.dumps({"id": req_id, "label": _state["label"]})
                            if detail_failure == "timeout":
                                raise subprocess.TimeoutExpired(cmd[:3], timeout)
                            return {
                                "stderr": vr.CmdResult(0, expected, '{"error":true,"status_code":503}'),
                                "missing_id": vr.CmdResult(0, json.dumps({"label": _state["label"]}), ""),
                                "bad_json": vr.CmdResult(0, "truncated", ""),
                                "empty": vr.CmdResult(0, "", ""),
                                "returncode": vr.CmdResult(1, expected, ""),
                            }[detail_failure]
                        obs_label = "other-project-fixture" if _state["boot_done"] else _state["label"]
                        return vr.CmdResult(
                            0,
                            json.dumps(
                                {
                                    "id": 732001,
                                    "label": obs_label,
                                    "actual_status": "running",
                                    "dph_total": 1.0,
                                    "public_ipaddr": "192.0.2.10",
                                    "ports": {"22/tcp": [{"HostPort": "40576"}]},
                                }
                            ),
                            "",
                        )
                    if req_id == 732002:
                        if not _state["owned_active"]:
                            return vr.CmdResult(0, json.dumps({"instances": None}), "")
                        return vr.CmdResult(
                            0,
                            json.dumps({"id": 732002, "label": _state["label"], "actual_status": "running"}),
                            "",
                        )
                    raise AssertionError(f"Unexpected show instance id: {req_id}")
                if cmd[:2] == ["vastai", "ssh-url"]:
                    _state["boot_done"] = True
                    return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
                if cmd[:3] == ["vastai", "attach", "ssh"]:
                    _state["attach_calls"] += 1
                    return vr.CmdResult(0, "{'success': True}\n", "")
                if cmd[:3] == ["vastai", "show", "instances"]:
                    rows = [{"id": 732001, "label": "other-project-fixture"}]
                    if _state["owned_active"]:
                        rows.append({"id": 732002, "label": _state["label"]})
                    return vr.CmdResult(0, json.dumps(rows), "")
                if cmd[:3] == ["vastai", "destroy", "instance"]:
                    _state["destroy_ids"].append(cmd[3])
                    self.assertEqual(cmd[3], "732002")
                    _state["owned_active"] = False
                    return vr.CmdResult(0, "", "")
                if cmd[0] == "ssh":
                    _state["ssh_calls"] += 1
                    return vr.CmdResult(0, "ok\n", "")
                if cmd[0] == "scp":
                    _state["scp_calls"] += 1
                    return vr.CmdResult(0, "", "")
                raise AssertionError(f"Unexpected cmd: {cmd}")

            with tempfile.TemporaryDirectory() as td:
                art_dir = Path(td)
                with self.assertRaises(RuntimeError) as ctx:
                    vr.execute_single_contract(
                        offer_budget=budget,
                        pin_profile=self.pin,
                        confirm_launch_review="att-5562419e",
                        artifacts_dir=art_dir,
                        disk_gb=200.0,
                        hard_cap_usd=3.50,
                        max_lifetime_minutes=60,
                        exec_fn=fake_exec,
                        sleep_fn=lambda _: None,
                        clock_fn=lambda: 100.0,
                    )
                self.assertIn("Ownership mismatch on created instance 732001", str(ctx.exception))
                self.assertEqual(state["attach_calls"], 0)
                self.assertEqual(state["ssh_calls"], 0)
                self.assertEqual(state["scp_calls"], 0)
                self.assertTrue(state["old_id_active"])
                self.assertFalse(state["owned_active"])
                receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
                self.assertFalse(receipt["ownership_verified"])
                self.assertFalse(receipt["ssh_key_attach"]["attempted"])
                self.assertEqual(receipt["ownership_mismatch"]["returned_instance_id"], 732001)
                if has_owned_replacement:
                    self.assertEqual(state["destroy_ids"], ["732002"])
                    self.assertEqual(receipt["discovered_orphan_ids"], [732002])
                    self.assertTrue(receipt["confirmed_absent"])
                    self.assertEqual(receipt["ownership_status"], "confirmed_absent")
                    self.assertFalse(receipt["followup_required"])
                else:
                    self.assertEqual(state["destroy_ids"], [])
                    self.assertFalse(receipt["confirmed_absent"])
                    self.assertEqual(receipt["ownership_status"], "unresolved_ambiguous_creation")
                    self.assertTrue(receipt["followup_required"])

    def test_label_guard_on_delete_retries(self):
        for detail in ({"id": 17, "label": "another-run"}, {"instances": None}):
            with self.subTest(detail=detail):
                attempts = []

                def fake_exec(cmd, timeout):
                    if cmd[:3] == ["vastai", "show", "instance"]:
                        row = detail if attempts else {"id": 17, "label": "this-run"}
                        return vr.CmdResult(0, json.dumps(row), "")
                    if cmd[:3] == ["vastai", "show", "instances"]:
                        rows = [detail] if "id" in detail else []
                        return vr.CmdResult(0, json.dumps(rows), "")
                    self.assertEqual(cmd[:4], ["vastai", "destroy", "instance", "17"])
                    attempts.append(17)
                    return vr.CmdResult(1, "", "temporary error")

                receipt = vr.destroy_instance_verified(17, run_label="this-run", exec_fn=fake_exec,
                                                        sleep_fn=lambda _: None, clock_fn=lambda: 10.0)
                self.assertEqual(attempts, [17])
                self.assertEqual(receipt["confirmed_absent"], "id" not in detail)

    def test_mismatched_companion_key_stops_before_any_provider_call(self):
        with tempfile.TemporaryDirectory() as td:
            identity = Path(td) / "id_ed25519"
            self.generate_identity(identity)
            companion = Path(f"{identity}.pub")
            original = companion.read_text().split()
            companion.unlink()
            derived, _ = vr._resolve_ssh_public_key(identity)
            self.assertEqual(derived.split()[:2], original[:2])
            companion.write_text(" ".join([*original[:2], "different-comment"]) + "\n")
            self.assertEqual(vr._resolve_ssh_public_key(identity)[0].split()[:2], original[:2])
            companion.write_bytes(Path(f"{self.test_identity}.pub").read_bytes())
            with self.assertRaisesRegex(ValueError, "does not match"):
                vr.execute_single_contract(
                    offer_budget=vr.compute_contract_budget(_make_good_offer(), primary_weights_bytes=self.weights_bytes),
                    pin_profile=self.pin, confirm_launch_review="att-5562419e",
                    artifacts_dir=Path(td) / "artifacts", disk_gb=200, hard_cap_usd=3.50,
                    max_lifetime_minutes=60, ssh_identity_file=identity,
                    exec_fn=lambda *args, **kwargs: self.fail("Unexpected provider call"),
                )

    def test_lost_ownership_after_attach_before_first_ssh_probe_and_missing_pubkey_fail_closed(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )

        # Subcase A: attach succeeds on verified 732001, then probe round 1 detects label mismatch before SSH.
        state = {
            "label": "",
            "attached": False,
            "old_id_active": True,
            "owned_active": True,
            "attach_calls": 0,
            "ssh_calls": 0,
            "scp_calls": 0,
            "destroy_ids": [],
        }

        def fake_exec_a(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                return vr.CmdResult(0, json.dumps({"success": True, "new_contract": 732001}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                req_id = int(cmd[3])
                if req_id == 732001:
                    obs_label = "other-project-fixture" if state["attached"] else state["label"]
                    return vr.CmdResult(
                        0,
                        json.dumps(
                            {
                                "id": 732001,
                                "label": obs_label,
                                "actual_status": "running",
                                "dph_total": 1.0,
                                "public_ipaddr": "192.0.2.10",
                                "ports": {"22/tcp": [{"HostPort": "40576"}]},
                            }
                        ),
                        "",
                    )
                if req_id == 732002:
                    if not state["owned_active"]:
                        return vr.CmdResult(0, json.dumps({"instances": None}), "")
                    return vr.CmdResult(
                        0,
                        json.dumps({"id": 732002, "label": state["label"], "actual_status": "running"}),
                        "",
                    )
                raise AssertionError(f"Unexpected show instance id: {req_id}")
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@192.0.2.10:40576\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                state["attach_calls"] += 1
                state["attached"] = True
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 732001, "label": "other-project-fixture"}]
                if state["owned_active"]:
                    rows.append({"id": 732002, "label": state["label"]})
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                state["destroy_ids"].append(cmd[3])
                self.assertEqual(cmd[3], "732002")
                state["owned_active"] = False
                return vr.CmdResult(0, "", "")
            if cmd[0] == "ssh":
                state["ssh_calls"] += 1
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                state["scp_calls"] += 1
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx_a:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec_a,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("Ownership mismatch on created instance 732001", str(ctx_a.exception))
            self.assertEqual(state["attach_calls"], 1)
            self.assertEqual(state["ssh_calls"], 0)
            self.assertEqual(state["scp_calls"], 0)
            self.assertEqual(state["destroy_ids"], ["732002"])
            self.assertTrue(state["old_id_active"])
            self.assertFalse(state["owned_active"])
            receipt_a = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt_a["ownership_verified"])
            self.assertTrue(receipt_a["ssh_key_attach"]["attempted"])
            self.assertTrue(receipt_a["ssh_key_attach"]["attached"])
            self.assertTrue(receipt_a["confirmed_absent"])

        # Subcase B: private key exists without companion .pub and ssh-keygen -y fails -> fail closed before create.
        calls_b = {"create": 0, "attach": 0, "ssh": 0}

        def fake_exec_b(cmd, timeout=120):
            if cmd[:2] == ["ssh-keygen", "-y"]:
                return vr.CmdResult(1, "", "Load key: invalid format")
            if cmd[:3] == ["vastai", "create", "instance"]:
                calls_b["create"] += 1
            elif cmd[:3] == ["vastai", "attach", "ssh"]:
                calls_b["attach"] += 1
            elif cmd[0] == "ssh":
                calls_b["ssh"] += 1
            raise AssertionError(f"Should fail before any Vast/SSH call, got: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            priv_only = Path(td) / "no_pub_ed25519"
            priv_only.write_text("CORRUPT_PRIVATE_KEY\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=Path(td) / "arts",
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    ssh_identity_file=priv_only,
                    exec_fn=fake_exec_b,
                )
            self.assertEqual(calls_b, {"create": 0, "attach": 0, "ssh": 0})

    def test_pre_create_account_ssh_key_validation_fails_closed_before_create(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        my_pub = Path(f"{self.test_identity}.pub").read_text(encoding="utf-8").strip()
        with tempfile.TemporaryDirectory() as other_td:
            other_id = Path(other_td) / "other_ed25519"
            self.generate_identity(other_id)
            other_pub = Path(f"{other_id}.pub").read_text(encoding="utf-8").strip()

        subcases = [
            (
                "unregistered_key",
                vr.CmdResult(0, json.dumps({"credit": 15.0, "ssh_key": other_pub}), ""),
                vr.CmdResult(0, json.dumps([{"id": 999, "deleted_at": None, "public_key": other_pub}]), ""),
            ),
            (
                "soft_deleted_matching_key",
                vr.CmdResult(0, json.dumps({"credit": 15.0, "ssh_key": my_pub}), ""),
                vr.CmdResult(
                    0,
                    json.dumps([{"id": 2038286, "deleted_at": 1795500000.0, "public_key": my_pub}]),
                    "",
                ),
            ),
            (
                "empty_key_list",
                vr.CmdResult(0, json.dumps({"credit": 15.0}), ""),
                vr.CmdResult(0, "[]", ""),
            ),
            (
                "ssh_keys_http_503_rc0_stderr",
                vr.CmdResult(0, json.dumps({"credit": 15.0, "ssh_key": my_pub}), ""),
                vr.CmdResult(0, "", json.dumps({"error": True, "status_code": 503, "msg": "upstream 503"})),
            ),
            (
                "ssh_keys_rc1",
                vr.CmdResult(0, json.dumps({"credit": 15.0, "ssh_key": my_pub}), ""),
                vr.CmdResult(1, "", "network error"),
            ),
            (
                "ssh_keys_bad_json",
                vr.CmdResult(0, json.dumps({"credit": 15.0, "ssh_key": my_pub}), ""),
                vr.CmdResult(0, "not-json", ""),
            ),
            (
                "ssh_keys_non_list_json",
                vr.CmdResult(0, json.dumps({"credit": 15.0, "ssh_key": my_pub}), ""),
                vr.CmdResult(0, "{}", ""),
            ),
            (
                "show_user_http_503_rc0_stderr",
                vr.CmdResult(0, "", json.dumps({"error": True, "status_code": 503, "msg": "user 503"})),
                self._fake_show_ssh_keys_ok(my_pub),
            ),
        ]

        for name, user_res, keys_res in subcases:
            calls = {"create": 0}

            def fake_exec(cmd, timeout=120, _ur=user_res, _kr=keys_res, _calls=calls):
                if cmd[:3] == ["vastai", "show", "user"]:
                    return _ur
                if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                    return _kr
                if cmd[:3] == ["vastai", "create", "instance"]:
                    _calls["create"] += 1
                raise AssertionError(f"Should fail before create/other provider calls ({name}): {cmd}")

            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(RuntimeError, msg=name):
                    vr.execute_single_contract(
                        offer_budget=budget,
                        pin_profile=self.pin,
                        confirm_launch_review="att-5562419e",
                        artifacts_dir=Path(td),
                        disk_gb=200.0,
                        hard_cap_usd=3.50,
                        max_lifetime_minutes=60,
                        exec_fn=fake_exec,
                        sleep_fn=lambda _: None,
                        clock_fn=lambda: 100.0,
                    )
                self.assertEqual(calls["create"], 0, msg=name)

    def test_persistent_publickey_denied_aborts_early_captures_verbose_diag_and_destroys(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        now = [0.0]
        state = {
            "label": "",
            "alive": False,
            "normal_ssh_calls": 0,
            "diag_ssh_calls": 0,
            "show_instance_after_probes": False,
            "destroy_ids": [],
        }
        diag_trace = "\n".join(
            [
                "OpenSSH_9.6p1 Ubuntu-3ubuntu13.14, OpenSSL 3.0.13 30 Jan 2024",
                "debug1: Remote protocol version 2.0, remote software version OpenSSH_9.6p1",
                "debug1: Local version string SSH-2.0-OpenSSH_9.6p1",
                "debug1: identity file /home/orwel/.ssh/id_ed25519 type 3",
                "debug2: we sent a publickey packet, wait for reply",
                "debug1: Authentications that can continue: publickey",
                "debug1: Trying private key: /home/orwel/.ssh/id_ed25519",
                "debug1: Offering public key: /home/orwel/.ssh/id_ed25519 ED25519 SHA256:abc explicit",
                "debug3: unrelated noise send packet type 50",
                "-----BEGIN OPENSSH PRIVATE KEY-----",
                "root@198.51.100.10: Permission denied (publickey).",
            ]
        )

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0, "ssh_key": Path(f"{self.test_identity}.pub").read_text().strip()}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                state["alive"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 732901}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                if state["normal_ssh_calls"] >= vr.SSH_AUTH_DENIED_CONSECUTIVE_ROUNDS * 2 and state["diag_ssh_calls"] == 0:
                    state["show_instance_after_probes"] = True
                if not state["alive"]:
                    return vr.CmdResult(0, json.dumps({"instances": None}), "")
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 732901,
                            "label": state["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "public_ipaddr": "198.51.100.10",
                            "ports": {"22/tcp": [{"HostPort": "29844"}]},
                            "ssh_host": "ssh4.vast.ai",
                            "ssh_port": 37998,
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@198.51.100.10:29844\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': False, 'msg': 'SSH key already associated with instance.'}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                state["destroy_ids"].append(cmd[3])
                state["alive"] = False
                return vr.CmdResult(0, "", "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 732901, "label": state["label"]}] if state["alive"] else []
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[0] == "ssh":
                now[0] += 1.0
                if "-v" in cmd:
                    self.assertTrue(state["show_instance_after_probes"])
                    state["diag_ssh_calls"] += 1
                    return vr.CmdResult(255, "", diag_trace)
                state["normal_ssh_calls"] += 1
                target = cmd[-2]
                return vr.CmdResult(
                    255,
                    "",
                    f"Welcome to vast.ai.\n{target}: Permission denied (publickey).",
                )
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda dt: now.__setitem__(0, now[0] + float(dt)),
                    clock_fn=lambda: now[0],
                )
            self.assertIn("persistent_publickey_denied", str(ctx.exception))
            self.assertIn("destroyed=True", str(ctx.exception))
            self.assertEqual(state["normal_ssh_calls"], vr.SSH_AUTH_DENIED_CONSECUTIVE_ROUNDS * 2)
            self.assertEqual(state["diag_ssh_calls"], 1)
            self.assertEqual(state["destroy_ids"], ["732901"])
            self.assertFalse(state["alive"])
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertTrue(receipt["ssh_account_key_validation"]["validated"])
            self.assertEqual(receipt["ssh_account_key_validation"]["matched_key_ids"], [2038286])
            self.assertEqual(len(receipt["ssh_probe_first_errors"]), 2)
            self.assertEqual([e["round"] for e in receipt["ssh_probe_first_errors"]], [1, 1])
            self.assertEqual(len(receipt["ssh_probe_errors"]), vr.SSH_AUTH_DENIED_CONSECUTIVE_ROUNDS * 2)
            diag = receipt["ssh_auth_diagnostic"]
            self.assertIsNotNone(diag)
            self.assertEqual(diag["consecutive_rounds"], vr.SSH_AUTH_DENIED_CONSECUTIVE_ROUNDS)
            self.assertIn("debug1: Offering public key:", diag["auth_trace"])
            self.assertIn("Permission denied (publickey).", diag["auth_trace"])
            self.assertNotIn("debug3: unrelated noise", diag["auth_trace"])
            self.assertNotIn("BEGIN OPENSSH PRIVATE KEY", diag["auth_trace"])

    def test_persistent_publickey_denied_late_ownership_conflict_skips_verbose_diag(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        state = {
            "label": "",
            "old_id_active": True,
            "owned_active": True,
            "normal_ssh_calls": 0,
            "diag_ssh_calls": 0,
            "destroy_ids": [],
        }

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                return vr.CmdResult(0, json.dumps({"new_contract": 732001}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                req_id = int(cmd[3])
                if req_id == 732001:
                    # Flip ownership right after the 6th round completes (after 12 normal SSH probes), before ssh -v.
                    obs_label = (
                        "other-project-fixture"
                        if state["normal_ssh_calls"] >= vr.SSH_AUTH_DENIED_CONSECUTIVE_ROUNDS * 2
                        else state["label"]
                    )
                    return vr.CmdResult(
                        0,
                        json.dumps(
                            {
                                "id": 732001,
                                "label": obs_label,
                                "actual_status": "running",
                                "dph_total": 1.0,
                                "public_ipaddr": "198.51.100.10",
                                "ports": {"22/tcp": [{"HostPort": "29844"}]},
                                "ssh_host": "ssh4.vast.ai",
                                "ssh_port": 37998,
                            }
                        ),
                        "",
                    )
                if req_id == 732002:
                    if not state["owned_active"]:
                        return vr.CmdResult(0, json.dumps({"instances": None}), "")
                    return vr.CmdResult(
                        0,
                        json.dumps({"id": 732002, "label": state["label"], "actual_status": "running"}),
                        "",
                    )
                raise AssertionError(f"Unexpected show instance id: {req_id}")
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@198.51.100.10:29844\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 732001, "label": "other-project-fixture"}]
                if state["owned_active"]:
                    rows.append({"id": 732002, "label": state["label"]})
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                state["destroy_ids"].append(cmd[3])
                self.assertEqual(cmd[3], "732002")
                state["owned_active"] = False
                return vr.CmdResult(0, "", "")
            if cmd[0] == "ssh":
                if "-v" in cmd:
                    state["diag_ssh_calls"] += 1
                    return vr.CmdResult(255, "", "should never run")
                state["normal_ssh_calls"] += 1
                target = cmd[-2]
                return vr.CmdResult(255, "", f"{target}: Permission denied (publickey).")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("Ownership mismatch on created instance 732001", str(ctx.exception))
            self.assertEqual(state["normal_ssh_calls"], vr.SSH_AUTH_DENIED_CONSECUTIVE_ROUNDS * 2)
            self.assertEqual(state["diag_ssh_calls"], 0)
            self.assertEqual(state["destroy_ids"], ["732002"])
            self.assertTrue(state["old_id_active"])
            self.assertFalse(state["owned_active"])
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertFalse(receipt["ownership_verified"])
            self.assertIsNone(receipt["ssh_auth_diagnostic"])
            self.assertTrue(receipt["confirmed_absent"])
            self.assertEqual(receipt["discovered_orphan_ids"], [732002])

    def test_transient_connection_refused_resets_auth_denied_streak_and_recovers(self):
        offer = _make_good_offer()
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=15.0
        )
        payloads = _make_remote_artifact_payloads()
        state = {
            "label": "",
            "alive": False,
            "probe_round_calls": 0,
            "diag_ssh_calls": 0,
        }

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 15.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": [], "next_token": None}), "")
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["label"] = cmd[cmd.index("--label") + 1]
                state["alive"] = True
                return vr.CmdResult(0, json.dumps({"new_contract": 732902}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                if not state["alive"]:
                    return vr.CmdResult(0, json.dumps({"instances": None}), "")
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 732902,
                            "label": state["label"],
                            "actual_status": "running",
                            "dph_total": 1.0,
                            "public_ipaddr": "198.51.100.11",
                            "ports": {"22/tcp": [{"HostPort": "29844"}]},
                            "ssh_host": "ssh4.vast.ai",
                            "ssh_port": 37998,
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@198.51.100.11:29844\n", "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, "{'success': True}\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                state["alive"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 732902, "label": state["label"]}] if state["alive"] else []
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[0] == "ssh":
                if "-v" in cmd:
                    state["diag_ssh_calls"] += 1
                remote_part = cmd[-1]
                if "echo ready" in remote_part:
                    state["probe_round_calls"] += 1
                    round_idx = (state["probe_round_calls"] - 1) // 2 + 1
                    if round_idx in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11):
                        return vr.CmdResult(255, "", f"{cmd[-2]}: Permission denied (publickey).")
                    if round_idx == 6:
                        return vr.CmdResult(255, "", f"ssh: connect to host {cmd[-2]}: Connection refused")
                    return vr.CmdResult(0, "ready\n", "")
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in payloads.items():
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src and "bundle.tar.gz" not in dst.name:
                    dst.write_bytes(payloads[src.split(":", 1)[1]])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            receipt = vr.execute_single_contract(
                offer_budget=budget,
                pin_profile=self.pin,
                confirm_launch_review="att-5562419e",
                artifacts_dir=art_dir,
                disk_gb=200.0,
                hard_cap_usd=3.50,
                max_lifetime_minutes=60,
                exec_fn=fake_exec,
                sleep_fn=lambda _: None,
                clock_fn=lambda: 100.0,
            )
            self.assertEqual(state["diag_ssh_calls"], 0)
            self.assertEqual(state["probe_round_calls"], 23)
            self.assertTrue(receipt["confirmed_absent"])
            self.assertTrue(receipt["verdict_verification"]["verified"])
            self.assertIsNone(receipt["ssh_auth_diagnostic"])
            self.assertEqual(len(receipt["ssh_probe_first_errors"]), 2)
            self.assertEqual(receipt["ssh_selected_endpoint"]["target"], "root@198.51.100.11")

    def _make_valid_stage2b_reports(self):
        contract = vr.load_stage2b_contract()
        msha = EXPECTED_MAYA_XS_MANIFEST_SHA256
        orev = contract["oracle"]["revision"]
        rt_id = contract["oracle"]["runtime_id"]
        tsha = contract["tokenizer"]["tokenizer_json_sha256"]
        ref_m = {
            "schema_version": 2,
            "runtime_id": rt_id,
            "oracle_repo": contract["oracle"]["repo"],
            "oracle_revision": orev,
            "checkpoint_manifest_sha256": msha,
            "tokenizer_sha256": tsha,
            "positions_checked": 127,
            "moe_routing_probes_checked": 16,
        }
        arm1, arm2 = _make_valid_arm_reports()
        for doc in (arm1, arm2):
            doc["diagnostic_smoke"] = False
            doc["diagnostic_passed"] = True
            doc["qualified"] = True
            doc["qualification_reason"] = "qualified_phase2_full"
            doc["missing_qualification_evidence"] = []
            doc["throughput"].update(
                {
                    "generated_tokens": 64,
                    "reference_parity_checked": True,
                    "ref_median_abs_diff": 0.41,
                    "ref_min_cosine": 0.88,
                    "ref_kl_p99": 0.12,
                    "greedy_top1_agreement": 0.84,
                }
            )
            doc["reference"] = {
                "bundle_bound": True,
                "runtime_id": rt_id,
                "oracle_revision": orev,
                "tokenizer_sha256": tsha,
                "positions_checked": 127,
                "moe_routing_checked": True,
                "moe_routing_probes_checked": 16,
                "routing_scores_bound": True,
                "routing_tie_rule": contract["routing_tie_rules"]["rule_id"],
                "reference_routing_scores_sha256": "1" * 64,
                "moe_routing_exact_match_rate": 0.995,
                "moe_routing_tie_resolved_match_rate": 1.0,
                "moe_routing_first_layer_exact_match_rate": 1.0,
                "moe_routing_first_layer_tie_resolved_match_rate": 1.0,
                "moe_routing_exact_ties_count": 1,
                "moe_routing_boundary_flips_count": 2,
                "moe_routing_unexplained_flips_count": 0,
                "greedy_64tok_ref_checked": True,
                "greedy_non_monotonic_divergence_ok": True,
                "tool_thinking_contract_checked": True,
                "tool_thinking_contract_passed": True,
                "tool_thinking_live_checked": True,
                "tool_thinking_live_parity_passed": True,
                "tool_thinking_got_logits_sha256": "5" * 64,
                "tool_thinking_got_tokens_sha256": "6" * 64,
                "tool_thinking_ref_median_abs_diff": 0.44,
                "tool_thinking_ref_min_cosine": 0.87,
                "tool_thinking_got_tokens_count": 48,
                "tool_thinking_cross_arm_logits_match": False,
                "tool_thinking_cross_arm_tokens_match": False,
            }
        arm2["reference"]["tool_thinking_cross_arm_logits_match"] = True
        arm2["reference"]["tool_thinking_cross_arm_tokens_match"] = True
        return contract, arm1, arm2, ref_m

    def test_stage2b_contract_pin_and_inventory_bundling(self):
        contract = vr.load_stage2b_contract()
        self.assertEqual(contract["oracle"]["revision"], "2eb2530ec4da95453e8ea7d68f937da174dfe799")
        self.assertEqual(contract["model"]["expected_manifest_sha256"], EXPECTED_MAYA_XS_MANIFEST_SHA256)
        self.assertEqual(contract["nl_case"]["prompt_ids_count"], 128)
        self.assertEqual(contract["tool_thinking_case"]["prompt_ids_count"], 237)
        inv = vr.build_reproducible_inventory(REPO_ROOT)
        for rel in (
            vr.DEFAULT_STAGE2B_CONTRACT_REL,
            vr.DEFAULT_STAGE2B_EXPORTER_REL,
            vr.DEFAULT_STAGE2B_NL_TEXT_REL,
            vr.DEFAULT_STAGE2B_NL_IDS_REL,
            vr.DEFAULT_STAGE2B_TT_TEXT_REL,
            vr.DEFAULT_STAGE2B_TT_IDS_REL,
            vr.DEFAULT_STAGE2B_DIAG_PATCH_REL,
        ):
            self.assertTrue(inv["pinned_files"][rel]["present"], msg=rel)

    def test_stage2b_remote_commands_and_driver_filter(self):
        contract = vr.load_stage2b_contract()
        cmds = vr.build_remote_commands(
            pin_profile=self.pin, cuda_arch="120a", stage="2b", stage2b_contract=contract
        )
        self.assertEqual(cmds["stage"], "2b")
        self.assertIn(contract["oracle"]["revision"], cmds["build_oracle"])
        self.assertNotIn("realugbun_diag_no_mmvq.patch", cmds["build_oracle"])
        self.assertIn(contract["tokenizer"]["tokenizer_json_sha256"], cmds["download_tokenizer"])
        self.assertIn("--contract-pin", cmds["stage2b_ref_export"])
        self.assertIn("ref_bundle_primary.tar.gz", cmds["stage2b_ref_export"])
        self.assertNotIn("--diagnostic-smoke", cmds["stage2b_arm1_allhot"])
        self.assertNotIn("--diagnostic-smoke", cmds["stage2b_arm2_constrained"])
        self.assertIn("--reference-manifest", cmds["stage2b_arm1_allhot"])
        self.assertIn("--diag-dump-dir", cmds["stage2b_arm1_allhot"])
        self.assertIn("--tokenizer-json", cmds["stage2b_arm2_constrained"])
        self.assertEqual(len(cmds["artifacts"]), 9)
        self.assertIn("/workspace/phase2/ref_bundle_primary.tar.gz", cmds["artifacts"])
        self.assertIn("/workspace/phase2/native_diag_dump/native_routing_scores.f32", cmds["artifacts"])

        # Paired single-factor 2b-diag commands keep primary oracle unpatched and isolate patch in oracle-llama-diag
        dcmds = vr.build_remote_commands(
            pin_profile=self.pin, cuda_arch="120a", stage="2b-diag", stage2b_contract=contract
        )
        self.assertEqual(dcmds["stage"], "2b-diag")
        self.assertNotIn("realugbun_diag_no_mmvq.patch", dcmds["build_oracle"])
        self.assertIn("realugbun_diag_no_mmvq.patch", dcmds["build_oracle_diag"])
        self.assertIn(vr.EXPECTED_STAGE2B_DIAG_PATCH_SHA256, dcmds["build_oracle_diag"])
        self.assertIn("oracle-llama-diag", dcmds["build_oracle_diag"])
        self.assertIn("GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32", dcmds["stage2b_ref_export_f32_cublas"])
        self.assertIn("GGML_CUDA_NO_MMVQ=0", dcmds["stage2b_ref_export_f32_cublas"])
        self.assertIn("-u GGML_CUDA_CUBLAS_COMPUTE_TYPE", dcmds["stage2b_ref_export_default_nommvq"])
        self.assertIn("GGML_CUDA_NO_MMVQ=1", dcmds["stage2b_ref_export_default_nommvq"])
        self.assertIn("GGML_CUDA_CUBLAS_COMPUTE_TYPE=f32", dcmds["stage2b_ref_export_f32_nommvq"])
        self.assertIn("GGML_CUDA_NO_MMVQ=1", dcmds["stage2b_ref_export_f32_nommvq"])
        self.assertIn("--diag-reference", dcmds["stage2b_diag_arm1_allhot"])
        self.assertIn("f32_cublas=", dcmds["stage2b_diag_arm1_allhot"])
        self.assertIn("default_nommvq=", dcmds["stage2b_diag_arm1_allhot"])
        self.assertIn("f32_nommvq=", dcmds["stage2b_diag_arm1_allhot"])
        self.assertEqual(len(dcmds["artifacts"]), 17)

        self.assertIn(464552, vr.DEFAULT_EXCLUDED_HOST_IDS)
        self.assertIn(151822, vr.DEFAULT_EXCLUDED_HOST_IDS)
        ok_drv = _make_good_offer(driver_version="580.178.04")
        bad_drv = _make_good_offer(driver_version="615.71.09")
        b_ok = vr.compute_contract_budget(
            ok_drv, primary_weights_bytes=self.weights_bytes, max_driver_version="610.57.99"
        )
        b_bad = vr.compute_contract_budget(
            bad_drv, primary_weights_bytes=self.weights_bytes, max_driver_version="610.57.99"
        )
        self.assertTrue(b_ok["accepted"], msg=str(b_ok["reject_reasons"]))
        self.assertFalse(b_bad["accepted"])
        self.assertIn("driver_version", " ".join(b_bad["reject_reasons"]))

    def test_stage2b_synced_reports_positive_and_missing_reference_negatives(self):
        contract, arm1, arm2, ref_m = self._make_valid_stage2b_reports()
        kw = dict(
            expected_manifest_sha256=EXPECTED_MAYA_XS_MANIFEST_SHA256,
            expected_oracle_revision=contract["oracle"]["revision"],
            expected_runtime_id=contract["oracle"]["runtime_id"],
            expected_tokenizer_sha256=contract["tokenizer"]["tokenizer_json_sha256"],
        )
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p1, p2, pr = td / "arm1.json", td / "arm2.json", td / "ref_manifest.json"
            p1.write_text(json.dumps(arm1), encoding="utf-8")
            p2.write_text(json.dumps(arm2), encoding="utf-8")
            pr.write_text(json.dumps(ref_m), encoding="utf-8")

            res = vr.verify_stage2b_synced_reports(p1, p2, pr, **kw)
            self.assertTrue(res["verified"], msg=str(res["errors"]))

            # Missing reference manifest
            res_missing_ref = vr.verify_stage2b_synced_reports(p1, p2, td / "absent.json", **kw)
            self.assertFalse(res_missing_ref["verified"])

            # Negatives: diagnostic_smoke=True, qualified=False, unexplained routing flip, missing live tool/thinking, cross-arm TT mismatch
            for label, mut in (
                ("smoke_true", lambda a1, a2, rm: a1.__setitem__("diagnostic_smoke", True)),
                ("causal_replay_only", lambda a1, a2, rm: a1.__setitem__("causal_replay_only", True)),
                ("skipped_legacy_suite3", lambda a1, a2, rm: a2.__setitem__("skipped_legacy_suite3_checks", ["suite3_836_park_weights_vram_free_and_post_park_bitwise_parity"])),
                ("unqualified", lambda a1, a2, rm: a2.__setitem__("qualified", False)),
                ("bad_oracle", lambda a1, a2, rm: rm.__setitem__("oracle_revision", "0" * 40)),
                ("unexp_flip", lambda a1, a2, rm: a1["reference"].__setitem__("moe_routing_unexplained_flips_count", 1)),
                ("missing_tt_live", lambda a1, a2, rm: a2["reference"].__setitem__("tool_thinking_live_parity_passed", False)),
                ("tt_xarm_mismatch", lambda a1, a2, rm: a2["reference"].__setitem__("tool_thinking_got_tokens_sha256", "9" * 64)),
            ):
                m1 = json.loads(json.dumps(arm1))
                m2 = json.loads(json.dumps(arm2))
                mr = json.loads(json.dumps(ref_m))
                mut(m1, m2, mr)
                p1.write_text(json.dumps(m1), encoding="utf-8")
                p2.write_text(json.dumps(m2), encoding="utf-8")
                pr.write_text(json.dumps(mr), encoding="utf-8")
                rneg = vr.verify_stage2b_synced_reports(p1, p2, pr, **kw)
                self.assertFalse(rneg["verified"], msg=f"expected fail-closed for {label}")

    def _make_raw_oracle_tar_bytes(self, contract):
        """Build a valid gzipped ref_bundle tarball with all 8 binary files + SHA-256 manifest."""
        import io as _io
        import tarfile as _tarfile

        raw_files = {
            "prompt_ids.i32": b"\x01\x00\x00\x00" * 16,
            "reference_logits.f32": b"\x00\x00\x80\x3f" * 16,
            "reference_routing.i32": b"\x02\x00\x00\x00" * 8,
            "reference_routing_scores.f32": b"\x00\x00\x00\x3f" * 8,
            "reference_greedy_tokens.i32": b"\x03\x00\x00\x00" * 64,
            "tool_thinking_prompt_ids.i32": b"\x04\x00\x00\x00" * 12,
            "reference_tool_thinking_logits.f32": b"\x00\x00\x40\x3f" * 12,
            "reference_tool_thinking_tokens.i32": b"\x05\x00\x00\x00" * 8,
        }
        ref_m = {
            "schema_version": 2,
            "checkpoint_manifest_sha256": EXPECTED_MAYA_XS_MANIFEST_SHA256,
            "oracle_revision": contract["oracle"]["revision"],
            "runtime_id": contract["oracle"]["runtime_id"],
            "tokenizer_sha256": contract["tokenizer"]["tokenizer_json_sha256"],
            "prompt_ids_file": "prompt_ids.i32",
            "prompt_ids_sha256": hashlib.sha256(raw_files["prompt_ids.i32"]).hexdigest(),
            "reference_logits_file": "reference_logits.f32",
            "reference_logits_sha256": hashlib.sha256(raw_files["reference_logits.f32"]).hexdigest(),
            "reference_routing_file": "reference_routing.i32",
            "reference_routing_sha256": hashlib.sha256(raw_files["reference_routing.i32"]).hexdigest(),
            "reference_routing_scores_file": "reference_routing_scores.f32",
            "reference_routing_scores_sha256": hashlib.sha256(raw_files["reference_routing_scores.f32"]).hexdigest(),
            "reference_greedy_tokens_file": "reference_greedy_tokens.i32",
            "reference_greedy_tokens_sha256": hashlib.sha256(raw_files["reference_greedy_tokens.i32"]).hexdigest(),
            "tool_thinking_prompt_ids_file": "tool_thinking_prompt_ids.i32",
            "tool_thinking_prompt_ids_sha256": hashlib.sha256(raw_files["tool_thinking_prompt_ids.i32"]).hexdigest(),
            "tool_thinking_logits_file": "reference_tool_thinking_logits.f32",
            "tool_thinking_logits_sha256": hashlib.sha256(raw_files["reference_tool_thinking_logits.f32"]).hexdigest(),
            "tool_thinking_tokens_file": "reference_tool_thinking_tokens.i32",
            "tool_thinking_tokens_sha256": hashlib.sha256(raw_files["reference_tool_thinking_tokens.i32"]).hexdigest(),
        }
        buf = _io.BytesIO()
        with _tarfile.open(fileobj=buf, mode="w:gz") as tf:
            mbytes = json.dumps(ref_m).encode("utf-8")
            ti = _tarfile.TarInfo("ref_bundle/reference_manifest.json")
            ti.size = len(mbytes)
            tf.addfile(ti, _io.BytesIO(mbytes))
            for fname, data in raw_files.items():
                ti = _tarfile.TarInfo(f"ref_bundle/{fname}")
                ti.size = len(data)
                tf.addfile(ti, _io.BytesIO(data))
        return buf.getvalue(), ref_m

    def _make_native_dump_payloads(self):
        blobs = {
            "native_routing.i32": b"\x07\x00\x00\x00" * 8,
            "native_routing_scores.f32": b"\x00\x00\x20\x3f" * 8,
            "native_greedy_tokens.i32": b"\x08\x00\x00\x00" * 64,
            "native_tool_thinking_tokens.i32": b"\x09\x00\x00\x00" * 8,
        }
        manifest = {
            "schema_version": 1,
            "checkpoint_manifest_sha256": EXPECTED_MAYA_XS_MANIFEST_SHA256,
            "native_routing_file": "native_routing.i32",
            "native_routing_sha256": hashlib.sha256(blobs["native_routing.i32"]).hexdigest(),
            "native_routing_scores_file": "native_routing_scores.f32",
            "native_routing_scores_sha256": hashlib.sha256(blobs["native_routing_scores.f32"]).hexdigest(),
            "native_greedy_tokens_file": "native_greedy_tokens.i32",
            "native_greedy_tokens_sha256": hashlib.sha256(blobs["native_greedy_tokens.i32"]).hexdigest(),
            "native_tool_thinking_tokens_file": "native_tool_thinking_tokens.i32",
            "native_tool_thinking_tokens_sha256": hashlib.sha256(blobs["native_tool_thinking_tokens.i32"]).hexdigest(),
        }
        out = {"/workspace/phase2/native_diag_dump/native_dump_manifest.json": json.dumps(manifest).encode("utf-8")}
        for k, v in blobs.items():
            out[f"/workspace/phase2/native_diag_dump/{k}"] = v
        return out

    def test_stage2b_execute_single_contract_e2e_mocked(self):
        contract, arm1, arm2, _ = self._make_valid_stage2b_reports()
        raw_tar_bytes, ref_m = self._make_raw_oracle_tar_bytes(contract)
        offer = _make_good_offer(id=777001, public_ipaddr="198.51.100.22", driver_version="580.178.04")
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=25.0, max_driver_version="610.57.99"
        )
        self.assertTrue(budget["accepted"])
        payloads = {
            "/workspace/phase2/glm5_stage2b_maya_xs_allhot.json": json.dumps(arm1).encode("utf-8"),
            "/workspace/phase2/glm5_stage2b_maya_xs_22g.json": json.dumps(arm2).encode("utf-8"),
            "/workspace/phase2/ref_bundle/reference_manifest.json": json.dumps(ref_m).encode("utf-8"),
            "/workspace/phase2/ref_bundle_primary.tar.gz": raw_tar_bytes,
            **self._make_native_dump_payloads(),
        }
        state = {"alive": False, "label": None}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 25.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["alive"] = True
                state["label"] = cmd[cmd.index("--label") + 1]
                return vr.CmdResult(0, json.dumps({"success": True, "new_contract": 777001}), "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                if not state["alive"]:
                    return vr.CmdResult(0, json.dumps({"instances": None}), "")
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 777001,
                            "label": state["label"],
                            "actual_status": "running",
                            "public_ipaddr": "198.51.100.22",
                            "ssh_host": "ssh4.vast.ai",
                            "ssh_port": 31022,
                            "ports": {"22/tcp": [{"HostPort": "40122"}]},
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@198.51.100.22:40122\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                state["alive"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 777001, "label": state["label"]}] if state["alive"] else []
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": []}), "")
            if cmd[0] == "ssh":
                remote_part = cmd[-1]
                if "echo ready" in remote_part:
                    return vr.CmdResult(0, "ready\n", "")
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in sorted(payloads.items(), key=lambda kv: -len(kv[0])):
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                    return vr.CmdResult(1, "", "missing")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src and "bundle.tar.gz" not in dst.name:
                    dst.write_bytes(payloads[src.split(":", 1)[1]])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            receipt = vr.execute_single_contract(
                offer_budget=budget,
                pin_profile=self.pin,
                confirm_launch_review="att-5562419e",
                artifacts_dir=art_dir,
                disk_gb=200.0,
                hard_cap_usd=3.50,
                max_lifetime_minutes=60,
                stage="2b",
                stage2b_contract=contract,
                exec_fn=fake_exec,
                sleep_fn=lambda _: None,
                clock_fn=lambda: 100.0,
            )
            step_names = [s["step"] for s in receipt["remote_steps"]]
            for req in ("download_tokenizer", "build_oracle", "stage2b_ref_export", "stage2b_arm1_allhot", "stage2b_arm2_constrained"):
                self.assertIn(req, step_names)
            self.assertTrue(receipt["confirmed_absent"])
            self.assertTrue(receipt["verdict_verification"]["verified"])
            self.assertTrue(receipt["verdict_verification"]["raw_oracle_bundle"]["verified"])
            self.assertEqual(receipt["verdict_verification"]["raw_oracle_bundle"]["files_verified_count"], 8)
            self.assertEqual(receipt["verdict_verification"]["stage"], "2b")
            self.assertEqual(len(receipt["collected_artifacts"]), 9)
            self.assertTrue((art_dir / "raw_oracle_primary" / "ref_bundle" / "reference_routing_scores.f32").is_file())

    def test_stage2b_failure_syncs_and_extracts_raw_oracle_bundle(self):
        contract, arm1, _, _ = self._make_valid_stage2b_reports()
        arm1["qualified"] = False
        arm1["total_failures"] = 1
        arm1["reference"]["moe_routing_unexplained_flips_count"] = 81
        raw_tar_bytes, ref_m = self._make_raw_oracle_tar_bytes(contract)
        offer = _make_good_offer(id=777002, public_ipaddr="198.51.100.23", driver_version="580.178.04")
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=25.0, max_driver_version="610.57.99"
        )
        payloads = {
            "/workspace/phase2/glm5_stage2b_maya_xs_allhot.json": json.dumps(arm1).encode("utf-8"),
            "/workspace/phase2/ref_bundle/reference_manifest.json": json.dumps(ref_m).encode("utf-8"),
            "/workspace/phase2/ref_bundle_primary.tar.gz": raw_tar_bytes,
            **self._make_native_dump_payloads(),
        }
        state = {"alive": False, "label": None}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 25.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["alive"] = True
                state["label"] = cmd[cmd.index("--label") + 1]
                return vr.CmdResult(0, json.dumps({"success": True, "new_contract": 777002}), "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                if not state["alive"]:
                    return vr.CmdResult(0, json.dumps({"instances": None}), "")
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 777002,
                            "label": state["label"],
                            "actual_status": "running",
                            "public_ipaddr": "198.51.100.23",
                            "ssh_host": "ssh4.vast.ai",
                            "ssh_port": 31022,
                            "ports": {"22/tcp": [{"HostPort": "40122"}]},
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@198.51.100.23:40122\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                state["alive"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 777002, "label": state["label"]}] if state["alive"] else []
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": []}), "")
            if cmd[0] == "ssh":
                remote_part = cmd[-1]
                if "echo ready" in remote_part:
                    return vr.CmdResult(0, "ready\n", "")
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in sorted(payloads.items(), key=lambda kv: -len(kv[0])):
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                    return vr.CmdResult(1, "", "missing")
                if "--expect-tier-mode all-hot" in remote_part:
                    return vr.CmdResult(1, "qualified=false", "FAIL: MoE routing")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src and "bundle.tar.gz" not in dst.name:
                    dst.write_bytes(payloads[src.split(":", 1)[1]])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            with self.assertRaises(RuntimeError):
                vr.execute_single_contract(
                    offer_budget=budget,
                    pin_profile=self.pin,
                    confirm_launch_review="att-5562419e",
                    artifacts_dir=art_dir,
                    disk_gb=200.0,
                    hard_cap_usd=3.50,
                    max_lifetime_minutes=60,
                    stage="2b",
                    stage2b_contract=contract,
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            receipt = json.loads((art_dir / "teardown_receipt.json").read_text(encoding="utf-8"))
            self.assertTrue(receipt["confirmed_absent"])
            self.assertTrue(receipt["verdict_verification"]["collected_on_failure"])
            self.assertTrue(receipt["verdict_verification"]["raw_oracle_bundle"]["verified"])
            self.assertEqual(receipt["verdict_verification"]["raw_oracle_bundle"]["files_verified_count"], 8)
            self.assertTrue((art_dir / "raw_oracle_primary" / "ref_bundle" / "reference_logits.f32").is_file())
            self.assertTrue((art_dir / "native_routing_scores.f32").is_file())

    def test_stage2b_diag_execute_e2e_mocked_and_dispatch_counter_negatives(self):
        contract, arm1, _, _ = self._make_valid_stage2b_reports()
        # Simulate primary frozen qualification failure (81 unexplained flips) while paired diag completes cleanly
        arm1["qualified"] = False
        arm1["diagnostic_passed"] = False
        arm1["qualification_reason"] = "unit_or_suite_check_failures"
        arm1["total_failures"] = 1
        arm1["suites"]["suite3_real_model"]["passed"] = False
        arm1["reference"]["moe_routing_unexplained_flips_count"] = 81
        arm1["reference"]["got_routing_sha256"] = "e" * 64
        arm1["reference"]["moe_routing_first_any_flip_by_layer"] = {"present": True, "layer_id": 3, "position": 1}
        arm1["reference"]["moe_routing_first_unexplained_flip_by_layer"] = {"present": True, "layer_id": 4, "position": 0}
        arm1["reference"]["moe_routing_per_layer"] = [{"moe_layer_idx": 0, "layer_id": 3}]
        arm1["reference"]["tool_thinking_got_decoded_tools"] = [{"id": "g1", "name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}]
        arm1["reference"]["tool_thinking_ref_decoded_tools"] = [{"id": "r1", "name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}]
        raw_tar_bytes, ref_m = self._make_raw_oracle_tar_bytes(contract)

        def mk_counts(
            no_mmvq,
            ctype,
            *,
            f32_calls,
            f32_quant,
            bf16_calls,
            bf16_quant,
            f16_calls,
            f16_quant,
            mmvq_dense,
            mmvq_id,
            mmvq_fused,
            fb_calls,
            fb_slices,
        ):
            return {
                "patch_id": "realugbun_diag_no_mmvq_v1",
                "force_cublas_compiled": True,
                "no_mmvq_env": no_mmvq,
                "cublas_compute_type_env": ctype,
                "cublas_f32_calls": f32_calls,
                "cublas_f32_quant_calls": f32_quant,
                "cublas_bf16_calls": bf16_calls,
                "cublas_bf16_quant_calls": bf16_quant,
                "cublas_f16_calls": f16_calls,
                "cublas_f16_quant_calls": f16_quant,
                "mmvq_total_calls": mmvq_dense + mmvq_id,
                "mmvq_dense_calls": mmvq_dense,
                "mmvq_id_calls": mmvq_id,
                "mmvq_fused_calls": mmvq_fused,
                "mmq_calls": 0,
                "mmq_few_calls": 0,
                "mul_mat_id_fallback_calls": fb_calls,
                "mul_mat_id_fallback_slices": fb_slices,
            }

        def mk_cmp(arm_name, unexp):
            return {
                "schema_version": 1,
                "diagnostic_comparison_only": True,
                "primary_qualification_record": False,
                "arm_label": arm_name,
                "manifest_sha256": EXPECTED_MAYA_XS_MANIFEST_SHA256,
                "frozen_gate_eval": {"would_pass_routing_gate": (unexp == 0)},
                "reference": {
                    "runtime_id": f"{contract['oracle']['runtime_id']}+diag_{arm_name}",
                    "got_logits_sha256": arm1["outputs"]["eval_logits_sha256"],
                    "got_routing_sha256": arm1["reference"]["got_routing_sha256"],
                    "moe_routing_checked": True,
                    "routing_scores_bound": True,
                    "moe_routing_unexplained_flips_count": unexp,
                    "moe_routing_tie_resolved_match_rate": 1.0 if unexp == 0 else 0.9,
                    "moe_routing_exact_match_rate": 0.995 if unexp == 0 else 0.88,
                    "greedy_ref_prefix_match": 64 if unexp == 0 else 30,
                    "tool_thinking_tool_names_match": True,
                    "tool_thinking_tool_calls_exact_match": (unexp == 0),
                },
            }

        counts_map = {
            "f32_cublas": mk_counts(
                False,
                "f32",
                f32_calls=21444,
                f32_quant=19750,
                bf16_calls=0,
                bf16_quant=0,
                f16_calls=0,
                f16_quant=0,
                mmvq_dense=192355,
                mmvq_id=420,
                mmvq_fused=815,
                fb_calls=1386,
                fb_slices=203502,
            ),
            "default_nommvq": mk_counts(
                True,
                "unset",
                f32_calls=1452,
                f32_quant=0,
                bf16_calls=242,
                bf16_quant=0,
                f16_calls=373322,
                f16_quant=373322,
                mmvq_dense=0,
                mmvq_id=0,
                mmvq_fused=0,
                fb_calls=14616,
                fb_slices=309294,
            ),
            "f32_nommvq": mk_counts(
                True,
                "f32",
                f32_calls=375151,
                f32_quant=373457,
                bf16_calls=0,
                bf16_quant=0,
                f16_calls=0,
                f16_quant=0,
                mmvq_dense=0,
                mmvq_id=0,
                mmvq_fused=0,
                fb_calls=14616,
                fb_slices=309429,
            ),
        }
        payloads = {
            "/workspace/phase2/glm5_stage2b_maya_xs_allhot.json": json.dumps(arm1).encode("utf-8"),
            "/workspace/phase2/ref_bundle/reference_manifest.json": json.dumps(ref_m).encode("utf-8"),
            "/workspace/phase2/ref_bundle_primary.tar.gz": raw_tar_bytes,
            **self._make_native_dump_payloads(),
        }
        for arm_name, unexp in (("f32_cublas", 40), ("default_nommvq", 12), ("f32_nommvq", 0)):
            payloads[f"/workspace/phase2/diag_compare/diag_compare_{arm_name}.json"] = json.dumps(
                mk_cmp(arm_name, unexp)
            ).encode("utf-8")
            payloads[f"/workspace/phase2/oracle_counts_{arm_name}.json"] = json.dumps(counts_map[arm_name]).encode("utf-8")
            payloads[f"/workspace/phase2/ref_bundle_{arm_name}_compact.tar.gz"] = raw_tar_bytes

        offer = _make_good_offer(id=777003, public_ipaddr="198.51.100.24", driver_version="580.178.04")
        budget = vr.compute_contract_budget(
            offer, primary_weights_bytes=self.weights_bytes, account_credit_usd=25.0, max_driver_version="610.57.99"
        )
        state = {"alive": False, "label": None}

        def fake_exec(cmd, timeout=120):
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 25.0}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:3] == ["vastai", "create", "instance"]:
                state["alive"] = True
                state["label"] = cmd[cmd.index("--label") + 1]
                return vr.CmdResult(0, json.dumps({"success": True, "new_contract": 777003}), "")
            if cmd[:3] == ["vastai", "attach", "ssh"]:
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instance"]:
                if not state["alive"]:
                    return vr.CmdResult(0, json.dumps({"instances": None}), "")
                return vr.CmdResult(
                    0,
                    json.dumps(
                        {
                            "id": 777003,
                            "label": state["label"],
                            "actual_status": "running",
                            "public_ipaddr": "198.51.100.24",
                            "ssh_host": "ssh4.vast.ai",
                            "ssh_port": 31022,
                            "ports": {"22/tcp": [{"HostPort": "40122"}]},
                        }
                    ),
                    "",
                )
            if cmd[:2] == ["vastai", "ssh-url"]:
                return vr.CmdResult(0, "ssh://root@198.51.100.24:40122\n", "")
            if cmd[:3] == ["vastai", "destroy", "instance"]:
                state["alive"] = False
                return vr.CmdResult(0, json.dumps({"success": True}), "")
            if cmd[:3] == ["vastai", "show", "instances"]:
                rows = [{"id": 777003, "label": state["label"]}] if state["alive"] else []
                return vr.CmdResult(0, json.dumps(rows), "")
            if cmd[:3] == ["vastai", "show", "invoices-v1"]:
                return vr.CmdResult(0, json.dumps({"results": []}), "")
            if cmd[0] == "ssh":
                remote_part = cmd[-1]
                if "echo ready" in remote_part:
                    return vr.CmdResult(0, "ready\n", "")
                if "test -f " in remote_part and "sha256sum" in remote_part:
                    for rpath, data in sorted(payloads.items(), key=lambda kv: -len(kv[0])):
                        if rpath in remote_part:
                            d = hashlib.sha256(data).hexdigest()
                            return vr.CmdResult(0, f"{d}  {rpath}\n", "")
                    return vr.CmdResult(1, "", "missing")
                if "--diag-compare-dir" in remote_part:
                    # Expected rc=1 because primary frozen arm failed with 81 flips
                    return vr.CmdResult(1, "qualified=false", "FAIL: MoE routing 81 unexplained flips")
                return vr.CmdResult(0, "ok\n", "")
            if cmd[0] == "scp":
                src = cmd[-2]
                dst = Path(cmd[-1])
                if ":" in src and "bundle.tar.gz" not in dst.name:
                    dst.write_bytes(payloads[src.split(":", 1)[1]])
                return vr.CmdResult(0, "", "")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art_dir = Path(td)
            receipt = vr.execute_single_contract(
                offer_budget=budget,
                pin_profile=self.pin,
                confirm_launch_review="att-5562419e",
                artifacts_dir=art_dir,
                disk_gb=200.0,
                hard_cap_usd=3.50,
                max_lifetime_minutes=60,
                stage="2b-diag",
                stage2b_contract=contract,
                exec_fn=fake_exec,
                sleep_fn=lambda _: None,
                clock_fn=lambda: 100.0,
            )
            self.assertTrue(receipt["confirmed_absent"])
            vv = receipt["verdict_verification"]
            self.assertTrue(vv["verified"], msg=str(vv.get("errors")))
            self.assertEqual(vv["verifier_schema"], "stage2b_diag_observed_dispatch_v2")
            self.assertEqual(vv["stage"], "2b-diag")
            self.assertFalse(vv["primary_qualified"])
            self.assertEqual(vv["expected_pinned_artifact_count"], 17)
            self.assertEqual(vv["verified_pinned_artifact_count"], 17)
            self.assertEqual(vv["arms"]["primary_frozen"]["arm1_returncode"], 1)
            self.assertEqual(vv["arms"]["primary_frozen"]["dispatch_provenance"], "source_inferred_uninstrumented")
            self.assertFalse(vv["arms"]["primary_frozen"]["has_atomic_dispatch_counters"])
            for inst_arm in ("f32_cublas", "default_nommvq", "f32_nommvq"):
                self.assertEqual(vv["arms"][inst_arm]["dispatch_provenance"], "instrumented_atomic_counters")
                self.assertTrue(vv["arms"][inst_arm]["has_atomic_dispatch_counters"])
            self.assertEqual(
                vv["arms"]["default_nommvq"]["observed_dispatch_label"],
                "fp16_quant_cublas_373322_bf16_nonquant_242_bf16_quant_0_f32_quant_0_mmvq_0",
            )
            self.assertEqual(vv["arms"]["f32_nommvq"]["unexplained_flips"], 0)
            self.assertEqual(len(receipt["collected_artifacts"]), 17)

            # Negative check: fail closed if f32_nommvq dispatch counter shows nonzero MMVQ calls
            bad_cnt = json.loads((art_dir / "oracle_counts_f32_nommvq.json").read_text(encoding="utf-8"))
            bad_cnt["mmvq_total_calls"] = 5
            bad_cnt["mmvq_dense_calls"] = 5
            (art_dir / "oracle_counts_f32_nommvq.json").write_text(json.dumps(bad_cnt), encoding="utf-8")
            vv_bad = vr.verify_stage2b_diag_synced_artifacts(
                art_dir,
                expected_manifest_sha256=EXPECTED_MAYA_XS_MANIFEST_SHA256,
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_runtime_id=contract["oracle"]["runtime_id"],
                expected_tokenizer_sha256=contract["tokenizer"]["tokenizer_json_sha256"],
                arm1_returncode=1,
            )
            self.assertFalse(vv_bad["verified"])
            self.assertIn("oracle_counts_mmvq_nonzero:f32_nommvq", vv_bad["errors"])

    def test_stage2b_diag_observed_dispatch_verifier_regressions_and_offline_cli(self):
        import io as _io
        import shutil as _shutil
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock

        contract, arm1, _, _ = self._make_valid_stage2b_reports()
        arm1["qualified"] = False
        arm1["diagnostic_passed"] = False
        arm1["qualification_reason"] = "unit_or_suite_check_failures"
        arm1["total_failures"] = 1
        arm1["suites"]["suite3_real_model"]["passed"] = False
        arm1["reference"]["moe_routing_unexplained_flips_count"] = 81
        arm1["reference"]["got_routing_sha256"] = "e" * 64
        arm1["reference"]["moe_routing_first_any_flip_by_layer"] = {"present": True, "layer_id": 3, "position": 1}
        arm1["reference"]["moe_routing_first_unexplained_flip_by_layer"] = {"present": True, "layer_id": 4, "position": 0}
        arm1["reference"]["moe_routing_per_layer"] = [{"moe_layer_idx": 0, "layer_id": 3}]
        arm1["reference"]["tool_thinking_got_decoded_tools"] = [{"id": "g1", "name": "get_weather", "arguments": "{}"}]
        arm1["reference"]["tool_thinking_ref_decoded_tools"] = [{"id": "r1", "name": "get_weather", "arguments": "{}"}]
        raw_tar_bytes, ref_m = self._make_raw_oracle_tar_bytes(contract)

        base_counts = {
            "f32_cublas": {
                "patch_id": "realugbun_diag_no_mmvq_v1",
                "force_cublas_compiled": True,
                "no_mmvq_env": False,
                "cublas_compute_type_env": "f32",
                "cublas_f32_calls": 21444,
                "cublas_f32_quant_calls": 19750,
                "cublas_bf16_calls": 0,
                "cublas_bf16_quant_calls": 0,
                "cublas_f16_calls": 0,
                "cublas_f16_quant_calls": 0,
                "mmvq_total_calls": 192775,
                "mmvq_dense_calls": 192355,
                "mmvq_id_calls": 420,
                "mmvq_fused_calls": 815,
                "mmq_calls": 0,
                "mmq_few_calls": 0,
                "mul_mat_id_fallback_calls": 1386,
                "mul_mat_id_fallback_slices": 203502,
            },
            "default_nommvq": {
                "patch_id": "realugbun_diag_no_mmvq_v1",
                "force_cublas_compiled": True,
                "no_mmvq_env": True,
                "cublas_compute_type_env": "unset",
                "cublas_f32_calls": 1452,
                "cublas_f32_quant_calls": 0,
                "cublas_bf16_calls": 242,
                "cublas_bf16_quant_calls": 0,
                "cublas_f16_calls": 373322,
                "cublas_f16_quant_calls": 373322,
                "mmvq_total_calls": 0,
                "mmvq_dense_calls": 0,
                "mmvq_id_calls": 0,
                "mmvq_fused_calls": 0,
                "mmq_calls": 0,
                "mmq_few_calls": 0,
                "mul_mat_id_fallback_calls": 14616,
                "mul_mat_id_fallback_slices": 309294,
            },
            "f32_nommvq": {
                "patch_id": "realugbun_diag_no_mmvq_v1",
                "force_cublas_compiled": True,
                "no_mmvq_env": True,
                "cublas_compute_type_env": "f32",
                "cublas_f32_calls": 375151,
                "cublas_f32_quant_calls": 373457,
                "cublas_bf16_calls": 0,
                "cublas_bf16_quant_calls": 0,
                "cublas_f16_calls": 0,
                "cublas_f16_quant_calls": 0,
                "mmvq_total_calls": 0,
                "mmvq_dense_calls": 0,
                "mmvq_id_calls": 0,
                "mmvq_fused_calls": 0,
                "mmq_calls": 0,
                "mmq_few_calls": 0,
                "mul_mat_id_fallback_calls": 14616,
                "mul_mat_id_fallback_slices": 309429,
            },
        }

        def populate_dir(dst: Path) -> None:
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "glm5_stage2b_maya_xs_allhot.json").write_text(json.dumps(arm1), encoding="utf-8")
            (dst / "reference_manifest.json").write_text(json.dumps(ref_m), encoding="utf-8")
            (dst / "ref_bundle_primary.tar.gz").write_bytes(raw_tar_bytes)
            for k, v in self._make_native_dump_payloads().items():
                (dst / Path(k).name).write_bytes(v)
            for arm_name, unexp in (("f32_cublas", 98), ("default_nommvq", 88), ("f32_nommvq", 33)):
                cmp_doc = {
                    "schema_version": 1,
                    "diagnostic_comparison_only": True,
                    "primary_qualification_record": False,
                    "arm_label": arm_name,
                    "manifest_sha256": EXPECTED_MAYA_XS_MANIFEST_SHA256,
                    "frozen_gate_eval": {"would_pass_routing_gate": False},
                    "reference": {
                        "runtime_id": f"{contract['oracle']['runtime_id']}+diag_{arm_name}",
                        "got_logits_sha256": arm1["outputs"]["eval_logits_sha256"],
                        "got_routing_sha256": arm1["reference"]["got_routing_sha256"],
                        "moe_routing_checked": True,
                        "routing_scores_bound": True,
                        "moe_routing_unexplained_flips_count": unexp,
                        "moe_routing_tie_resolved_match_rate": 0.9,
                        "moe_routing_exact_match_rate": 0.88,
                        "greedy_ref_prefix_match": 30,
                        "tool_thinking_tool_names_match": True,
                        "tool_thinking_tool_calls_exact_match": True,
                    },
                }
                (dst / f"diag_compare_{arm_name}.json").write_text(json.dumps(cmp_doc), encoding="utf-8")
                (dst / f"oracle_counts_{arm_name}.json").write_text(json.dumps(base_counts[arm_name]), encoding="utf-8")
                (dst / f"ref_bundle_{arm_name}_compact.tar.gz").write_bytes(raw_tar_bytes)
            collected = []
            for pname in vr.STAGE2B_DIAG_PINNED_ARTIFACT_NAMES:
                psha, pbytes = vr.sha256_file(dst / pname)
                collected.append(
                    {
                        "remote_path": f"/workspace/phase2/{pname}",
                        "local_path": str(dst / pname),
                        "verified": True,
                        "remote_sha256": psha,
                        "local_sha256": psha,
                        "byte_size": pbytes,
                    }
                )
            hist_receipt = {
                "instance_id": 62684412,
                "run_label": "ingine-glm5-p2-att-f284a7d1-1795692473-2695488",
                "confirm_launch_review": "att-f284a7d1",
                "collected_artifacts": collected,
                "verdict_verification": {
                    "verified": False,
                    "errors": ["oracle_counts_bf16_quant_not_positive:default_nommvq"],
                    "arms": {"primary_frozen": {"arm1_returncode": 1}},
                },
            }
            (dst / "teardown_receipt.json").write_text(json.dumps(hist_receipt), encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            clean_dir = root / "pinned"
            populate_dir(clean_dir)
            receipt_sha_before, _ = vr.sha256_file(clean_dir / "teardown_receipt.json")

            # Offline CLI mode: zero Vast API calls, read-only (does not create raw_oracle_primary/), receipt stays immutable
            out_json = clean_dir / "observed_dispatch_verification_v2.json"
            stdout_buf = _io.StringIO()
            with mock.patch.object(
                vr, "query_vast_user_and_offers", side_effect=AssertionError("offline verify must not call Vast API")
            ), redirect_stdout(stdout_buf):
                rc = vr.main(
                    [
                        "--verify-stage2b-diag-dir",
                        str(clean_dir),
                        "--verify-out",
                        str(out_json),
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0, msg=stdout_buf.getvalue())
            self.assertFalse((clean_dir / "raw_oracle_primary").exists())
            receipt_sha_after, _ = vr.sha256_file(clean_dir / "teardown_receipt.json")
            self.assertEqual(receipt_sha_before, receipt_sha_after)
            ver = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(ver["verified"])
            self.assertEqual(ver["vast_api_calls"], 0)
            self.assertEqual(ver["spend_usd"], 0.0)
            self.assertTrue(ver["raw_oracle_bundle"]["read_only_stream_verified"])
            self.assertEqual(ver["source_teardown_receipt"]["sha256"], receipt_sha_before)
            self.assertFalse(ver["source_teardown_receipt"]["historical_verified"])
            self.assertEqual(ver["arms"]["primary_frozen"]["arm1_returncode"], 1)
            self.assertEqual(ver["arms"]["primary_frozen"]["dispatch_provenance"], "source_inferred_uninstrumented")
            self.assertEqual(
                ver["arms"]["default_nommvq"]["observed_dispatch_label"],
                "fp16_quant_cublas_373322_bf16_nonquant_242_bf16_quant_0_f32_quant_0_mmvq_0",
            )

            # Refuse overwriting immutable receipt or pinned artifacts
            for forbidden in ("teardown_receipt.json", "oracle_counts_default_nommvq.json", "glm5_stage2b_maya_xs_allhot.json"):
                err_buf = _io.StringIO()
                with redirect_stderr(err_buf):
                    rc_bad_out = vr.main(
                        ["--verify-stage2b-diag-dir", str(clean_dir), "--verify-out", str(clean_dir / forbidden)]
                    )
                self.assertEqual(rc_bad_out, 2, msg=forbidden)
                self.assertIn("Refusing to overwrite immutable", err_buf.getvalue())
            self.assertEqual(vr.sha256_file(clean_dir / "teardown_receipt.json")[0], receipt_sha_before)

            # Negative regressions across all 3 instrumented arms and standalone manifest
            negative_cases = [
                ("def_f16_quant_zero", "default_nommvq", lambda c: c.update({"cublas_f16_calls": 0, "cublas_f16_quant_calls": 0}), "oracle_counts_f16_quant_not_positive:default_nommvq"),
                ("def_bf16_quant_nonzero", "default_nommvq", lambda c: c.update({"cublas_bf16_quant_calls": 1}), "oracle_counts_bf16_quant_nonzero:default_nommvq"),
                ("def_f32_quant_nonzero", "default_nommvq", lambda c: c.update({"cublas_f32_quant_calls": 1}), "oracle_counts_f32_quant_nonzero:default_nommvq"),
                ("def_mmvq_nonzero", "default_nommvq", lambda c: c.update({"mmvq_total_calls": 1, "mmvq_dense_calls": 1}), "oracle_counts_mmvq_nonzero:default_nommvq"),
                ("def_mmvq_id_mismatch", "default_nommvq", lambda c: c.update({"mmvq_id_calls": 1}), "oracle_counts_mmvq_sum_mismatch:default_nommvq"),
                ("def_fb_calls_zero", "default_nommvq", lambda c: c.update({"mul_mat_id_fallback_calls": 0}), "oracle_counts_mul_mat_id_fallback_not_positive:default_nommvq"),
                ("def_fb_slices_zero", "default_nommvq", lambda c: c.update({"mul_mat_id_fallback_slices": 0}), "oracle_counts_mul_mat_id_fallback_slices_not_positive:default_nommvq"),
                ("def_fb_slices_lt_calls", "default_nommvq", lambda c: c.update({"mul_mat_id_fallback_slices": 10}), "oracle_counts_mul_mat_id_fallback_slices_lt_calls:default_nommvq"),
                ("def_wrong_ctype_env", "default_nommvq", lambda c: c.update({"cublas_compute_type_env": "f32"}), "oracle_counts_cublas_compute_type_env_mismatch:default_nommvq"),
                ("def_wrong_no_mmvq_env", "default_nommvq", lambda c: c.update({"no_mmvq_env": False}), "oracle_counts_no_mmvq_env_mismatch:default_nommvq"),
                ("def_wrong_patch_id", "default_nommvq", lambda c: c.update({"patch_id": "other"}), "oracle_counts_bad_patch_header:default_nommvq"),
                ("def_force_cublas_false", "default_nommvq", lambda c: c.update({"force_cublas_compiled": False}), "oracle_counts_bad_patch_header:default_nommvq"),
                ("def_missing_counter", "default_nommvq", lambda c: c.pop("cublas_f16_quant_calls"), "oracle_counts_missing_key:default_nommvq:cublas_f16_quant_calls"),
                ("def_negative_counter", "default_nommvq", lambda c: c.update({"cublas_bf16_calls": -1}), "oracle_counts_invalid_int:default_nommvq:cublas_bf16_calls"),
                ("def_bool_counter", "default_nommvq", lambda c: c.update({"cublas_f16_quant_calls": True}), "oracle_counts_invalid_int:default_nommvq:cublas_f16_quant_calls"),
                ("def_f16_total_lt_quant", "default_nommvq", lambda c: c.update({"cublas_f16_calls": 10, "cublas_f16_quant_calls": 100}), "oracle_counts_f16_total_lt_quant:default_nommvq"),
                ("def_mmq_nonzero", "default_nommvq", lambda c: c.update({"mmq_calls": 1}), "oracle_counts_mmq_nonzero:default_nommvq"),
                ("f32c_f32_quant_zero", "f32_cublas", lambda c: c.update({"cublas_f32_quant_calls": 0}), "oracle_counts_f32_quant_not_positive:f32_cublas"),
                ("f32c_bf16_nonzero", "f32_cublas", lambda c: c.update({"cublas_bf16_calls": 1}), "oracle_counts_bf16_nonzero:f32_cublas"),
                ("f32c_f16_nonzero", "f32_cublas", lambda c: c.update({"cublas_f16_calls": 1}), "oracle_counts_f16_nonzero:f32_cublas"),
                ("f32c_mmvq_zero", "f32_cublas", lambda c: c.update({"mmvq_total_calls": 0, "mmvq_dense_calls": 0, "mmvq_id_calls": 0, "mmvq_fused_calls": 0}), "oracle_counts_mmvq_not_positive:f32_cublas"),
                ("f32c_wrong_ctype_env", "f32_cublas", lambda c: c.update({"cublas_compute_type_env": "unset"}), "oracle_counts_cublas_compute_type_env_mismatch:f32_cublas"),
                ("f32c_missing_mmvq_id", "f32_cublas", lambda c: c.pop("mmvq_id_calls"), "oracle_counts_missing_key:f32_cublas:mmvq_id_calls"),
                ("f32n_f32_quant_zero", "f32_nommvq", lambda c: c.update({"cublas_f32_quant_calls": 0}), "oracle_counts_f32_quant_not_positive:f32_nommvq"),
                ("f32n_bf16_nonzero", "f32_nommvq", lambda c: c.update({"cublas_bf16_calls": 2}), "oracle_counts_bf16_nonzero:f32_nommvq"),
                ("f32n_f16_nonzero", "f32_nommvq", lambda c: c.update({"cublas_f16_calls": 2, "cublas_f16_quant_calls": 2}), "oracle_counts_f16_nonzero:f32_nommvq"),
                ("f32n_mmvq_nonzero", "f32_nommvq", lambda c: c.update({"mmvq_total_calls": 2, "mmvq_dense_calls": 2}), "oracle_counts_mmvq_nonzero:f32_nommvq"),
                ("f32n_fb_zero", "f32_nommvq", lambda c: c.update({"mul_mat_id_fallback_calls": 0}), "oracle_counts_mul_mat_id_fallback_not_positive:f32_nommvq"),
            ]
            for name, arm_name, mutator, expected_err in negative_cases:
                case_dir = root / f"neg_{name}"
                _shutil.copytree(clean_dir, case_dir)
                (case_dir / "observed_dispatch_verification_v2.json").unlink(missing_ok=True)
                cnt_path = case_dir / f"oracle_counts_{arm_name}.json"
                cnt = json.loads(cnt_path.read_text(encoding="utf-8"))
                mutator(cnt)
                cnt_path.write_text(json.dumps(cnt), encoding="utf-8")
                res = vr.run_offline_stage2b_diag_verification(
                    case_dir, stage2b_contract=contract, require_receipt_pins=False
                )
                self.assertFalse(res["verified"], msg=f"expected failure for {name}")
                self.assertIn(expected_err, res["errors"], msg=f"{name}: got {res['errors']}")

            # Standalone reference_manifest.json mismatch against primary tarball
            bad_m_dir = root / "neg_manifest_mismatch"
            _shutil.copytree(clean_dir, bad_m_dir)
            (bad_m_dir / "observed_dispatch_verification_v2.json").unlink(missing_ok=True)
            (bad_m_dir / "reference_manifest.json").write_text('{"tampered": true}\n', encoding="utf-8")
            res_m = vr.run_offline_stage2b_diag_verification(
                bad_m_dir, stage2b_contract=contract, require_receipt_pins=False
            )
            self.assertFalse(res_m["verified"])
            self.assertIn("standalone_reference_manifest_sha256_mismatch", res_m["errors"])

            # Archival receipt-pin binding regressions (default require_receipt_pins=True):
            # 1) Appending a single extra newline to oracle_counts_default_nommvq.json must FAIL CLOSED!
            nl_dir = root / "neg_single_newline_drift"
            _shutil.copytree(clean_dir, nl_dir)
            (nl_dir / "observed_dispatch_verification_v2.json").unlink(missing_ok=True)
            oc_p = nl_dir / "oracle_counts_default_nommvq.json"
            oc_p.write_bytes(oc_p.read_bytes() + b"\n")
            nl_stdout = _io.StringIO()
            with redirect_stdout(nl_stdout):
                rc_nl = vr.main(["--verify-stage2b-diag-dir", str(nl_dir), "--json"])
            self.assertEqual(rc_nl, 1)
            nl_res = json.loads(nl_stdout.getvalue())
            self.assertFalse(nl_res["verified"])
            self.assertFalse(nl_res["receipt_pin_binding"]["bound"])
            self.assertEqual(nl_res["receipt_pin_binding"]["matched_count"], 16)
            self.assertEqual(nl_res["verified_pinned_artifact_count"], 16)
            self.assertIn("receipt_pin_sha256_mismatch:oracle_counts_default_nommvq.json", nl_res["errors"])
            self.assertIn("receipt_pin_byte_size_mismatch:oracle_counts_default_nommvq.json", nl_res["errors"])

            # 2) Same-length single-byte flip in a pinned artifact must fail closed on SHA-256 pin
            flip_dir = root / "neg_same_len_byte_flip"
            _shutil.copytree(clean_dir, flip_dir)
            (flip_dir / "observed_dispatch_verification_v2.json").unlink(missing_ok=True)
            nr_p = flip_dir / "native_routing.i32"
            nr_b = bytearray(nr_p.read_bytes())
            nr_b[0] ^= 0x01
            nr_p.write_bytes(bytes(nr_b))
            res_flip = vr.run_offline_stage2b_diag_verification(flip_dir, stage2b_contract=contract)
            self.assertFalse(res_flip["verified"])
            self.assertEqual(res_flip["verified_pinned_artifact_count"], 16)
            self.assertIn("receipt_pin_sha256_mismatch:native_routing.i32", res_flip["errors"])

            # 3) Missing teardown_receipt.json fails closed under default receipt-pin binding
            no_rcpt_dir = root / "neg_missing_receipt"
            _shutil.copytree(clean_dir, no_rcpt_dir)
            (no_rcpt_dir / "observed_dispatch_verification_v2.json").unlink(missing_ok=True)
            (no_rcpt_dir / "teardown_receipt.json").unlink()
            res_no_rcpt = vr.run_offline_stage2b_diag_verification(no_rcpt_dir, stage2b_contract=contract)
            self.assertFalse(res_no_rcpt["verified"])
            self.assertEqual(res_no_rcpt["verified_pinned_artifact_count"], 0)
            self.assertIn("receipt_missing_or_unreadable:teardown_receipt.json", res_no_rcpt["errors"])

            # 4) Receipt remote_sha256 != local_sha256 or missing entry fails closed
            bad_pin_dir = root / "neg_receipt_remote_local_mismatch"
            _shutil.copytree(clean_dir, bad_pin_dir)
            (bad_pin_dir / "observed_dispatch_verification_v2.json").unlink(missing_ok=True)
            rcpt_p = bad_pin_dir / "teardown_receipt.json"
            rcpt_doc = json.loads(rcpt_p.read_text(encoding="utf-8"))
            rcpt_doc["collected_artifacts"][0]["remote_sha256"] = "a" * 64
            rcpt_p.write_text(json.dumps(rcpt_doc), encoding="utf-8")
            res_bad_pin = vr.run_offline_stage2b_diag_verification(bad_pin_dir, stage2b_contract=contract)
            self.assertFalse(res_bad_pin["verified"])
            self.assertIn(
                f"receipt_pin_remote_local_sha256_mismatch:{vr.STAGE2B_DIAG_PINNED_ARTIFACT_NAMES[0]}",
                res_bad_pin["errors"],
            )

    def test_causal_replay_remote_commands_and_verifier(self):
        contract = vr.load_stage2b_contract()
        cmds = vr.build_remote_commands(
            pin_profile=self.pin, cuda_arch="120a", stage="causal-replay", stage2b_contract=contract
        )
        self.assertEqual(cmds["stage"], "causal-replay")
        self.assertIn("python3", cmds["install_deps"])
        self.assertNotIn("build_oracle", cmds)
        self.assertIn("build_oracle_diag", cmds)
        step_a = cmds["causal_step_a_export"]
        self.assertIn("--export-ffn-norm", step_a)
        self.assertIn("--skip-tool-thinking", step_a)
        self.assertIn("--no-mmap", step_a)
        self.assertIn("python3 -I -c", step_a)
        self.assertIn("78679040", step_a)
        step_b = cmds["causal_step_b_replay"]
        self.assertIn("--decode-tokens 64", step_b)
        self.assertIn(vr.CAUSAL_REPLAY_EXPECTED_C0_SHA256, step_b)
        self.assertIn("--causal-expect-c0-counts 637,2,33", step_b)
        for dcmd in cmds["download_commands"]:
            self.assertIn("--speed-limit 41943040 --speed-time 90", dcmd)

        with tempfile.TemporaryDirectory() as td:
            art = Path(td)
            counts = {
                "patch_id": "realugbun_diag_no_mmvq_v1",
                "force_cublas_compiled": True,
                "no_mmvq_env": True,
                "cublas_compute_type_env": "f32",
                "cublas_f32_quant_calls": 420,
                "cublas_f16_calls": 0,
                "cublas_f16_quant_calls": 0,
                "cublas_bf16_calls": 0,
                "cublas_bf16_quant_calls": 0,
                "mmvq_total_calls": 0,
                "mmvq_dense_calls": 0,
                "mmvq_id_calls": 0,
                "mul_mat_id_fallback_calls": 42,
                "mul_mat_id_fallback_slices": 42,
            }
            (art / "oracle_counts_f32_nommvq.json").write_text(json.dumps(counts), encoding="utf-8")

            import hashlib as _hl, io as _io, tarfile as _tf
            members = {
                "prompt_ids.i32": b"\x01" * 512,
                "reference_routing.i32": b"\x02" * 21504,
                "reference_routing_scores.f32": b"\x03" * 774144,
                "reference_routing_logits.f32": b"\x04" * 774144,
                "reference_routing_weights.f32": b"\x05" * 21504,
                "reference_ffn_norm.f32": b"\x06" * 11010048,
                "reference_greedy_tokens.i32": b"\x07" * 256,
            }
            man = {
                "checkpoint_manifest_sha256": self.pin["expected_manifest_sha256"],
                "oracle_revision": contract["oracle"]["revision"],
                "positions_checked": 127,
                "moe_routing_probes_checked": 16,
                "greedy_decode_tokens": 64,
                "reference_ffn_norm_shape": [16, 42, 4096],
                "reference_routing_weights_paired_with_reference_routing": True,
                "prompt_ids_sha256": _hl.sha256(members["prompt_ids.i32"]).hexdigest(),
                "reference_routing_sha256": _hl.sha256(members["reference_routing.i32"]).hexdigest(),
                "reference_routing_scores_sha256": _hl.sha256(members["reference_routing_scores.f32"]).hexdigest(),
                "reference_routing_logits_sha256": _hl.sha256(members["reference_routing_logits.f32"]).hexdigest(),
                "reference_routing_weights_sha256": _hl.sha256(members["reference_routing_weights.f32"]).hexdigest(),
                "reference_ffn_norm_sha256": _hl.sha256(members["reference_ffn_norm.f32"]).hexdigest(),
                "reference_greedy_tokens_sha256": _hl.sha256(members["reference_greedy_tokens.i32"]).hexdigest(),
                "reference_logits_sha256": "22f635d13b225b2f8332631857922c254905fd776b460b7e9854120db98ee7bb",
            }
            (art / "reference_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            with _tf.open(art / "ref_f32_nommvq_ffn_norm_compact.tar.gz", "w:gz") as tf:
                for fn, payload in members.items():
                    ti = _tf.TarInfo(name=fn)
                    ti.size = len(payload)
                    tf.addfile(ti, _io.BytesIO(payload))

            def _arm(ex, bd, un):
                return {
                    "free_exact_rows": ex,
                    "free_boundary_flip_rows": bd,
                    "free_unexplained_flip_rows": un,
                    "nl_logit_parity": {"positions_checked": 127},
                    "greedy_64tok_parity": {"generated_tokens": 64},
                    "negative_control": {
                        "all_prefix_positions_bitwise_equal": True,
                        "target_topk_bitwise_equal_vs_control": True,
                        "target_scores_bitwise_equal_vs_control": True,
                        "target_expected_id_diff_matched": True,
                    },
                }

            rep = {
                "readouts_complete": True,
                "c0_baseline_verified": True,
                "control_native_routing_sha256": vr.CAUSAL_REPLAY_EXPECTED_C0_SHA256,
                "experiment_2_causal_route_imposition": {
                    k: _arm(637, 2, 33) for k in vr.CAUSAL_REPLAY_ARM_KEYS
                },
            }
            (art / "causal_replay_report.json").write_text(json.dumps(rep), encoding="utf-8")

            ok = vr.verify_causal_replay_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
            )
            self.assertTrue(ok["verified"], ok)

            # Fail closed on C0 SHA drift or bad dispatch counters
            rep["control_native_routing_sha256"] = "0" * 64
            (art / "causal_replay_report.json").write_text(json.dumps(rep), encoding="utf-8")
            bad = vr.verify_causal_replay_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
            )
            self.assertFalse(bad["verified"])
            self.assertIn("causal_c0_routing_sha256_mismatch", bad["errors"])

    def test_verify_causal_replay_v2_l20_pos8_and_gated_c5(self):
        import hashlib as _hl
        import io as _io
        import tarfile as _tf

        contract = vr.load_stage2b_contract()
        with tempfile.TemporaryDirectory() as td:
            art = Path(td)
            counts = {
                "patch_id": "realugbun_diag_no_mmvq_v1",
                "force_cublas_compiled": True,
                "no_mmvq_env": True,
                "cublas_compute_type_env": "f32",
                "cublas_f32_calls": 158546,
                "cublas_f32_quant_calls": 158084,
                "cublas_f16_calls": 0,
                "cublas_f16_quant_calls": 0,
                "cublas_bf16_calls": 0,
                "cublas_bf16_quant_calls": 0,
                "mmvq_total_calls": 0,
                "mmvq_dense_calls": 0,
                "mmvq_id_calls": 0,
                "mul_mat_id_fallback_calls": 8442,
                "mul_mat_id_fallback_slices": 121101,
            }
            (art / "oracle_counts_f32_nommvq.json").write_text(json.dumps(counts), encoding="utf-8")
            members = {
                "prompt_ids.i32": b"\x00" * 512,
                "reference_routing.i32": b"\x01" * 21504,
                "reference_routing_scores.f32": b"\x02" * 774144,
                "reference_routing_logits.f32": b"\x03" * 774144,
                "reference_routing_weights.f32": b"\x04" * 21504,
                "reference_ffn_norm.f32": b"\x05" * 11010048,
                "reference_greedy_tokens.i32": b"\x06" * 256,
            }
            man = {
                "checkpoint_manifest_sha256": self.pin["expected_manifest_sha256"],
                "oracle_revision": contract["oracle"]["revision"],
                "positions_checked": 127,
                "moe_routing_probes_checked": 16,
                "greedy_decode_tokens": 64,
                "reference_ffn_norm_shape": [16, 42, 4096],
                "reference_routing_weights_paired_with_reference_routing": True,
                "prompt_ids_sha256": _hl.sha256(members["prompt_ids.i32"]).hexdigest(),
                "reference_routing_sha256": _hl.sha256(members["reference_routing.i32"]).hexdigest(),
                "reference_routing_scores_sha256": _hl.sha256(members["reference_routing_scores.f32"]).hexdigest(),
                "reference_routing_logits_sha256": _hl.sha256(members["reference_routing_logits.f32"]).hexdigest(),
                "reference_routing_weights_sha256": _hl.sha256(members["reference_routing_weights.f32"]).hexdigest(),
                "reference_ffn_norm_sha256": _hl.sha256(members["reference_ffn_norm.f32"]).hexdigest(),
                "reference_greedy_tokens_sha256": _hl.sha256(members["reference_greedy_tokens.i32"]).hexdigest(),
                "reference_logits_sha256": "22f635d13b225b2f8332631857922c254905fd776b460b7e9854120db98ee7bb",
            }
            (art / "reference_manifest.json").write_text(json.dumps(man), encoding="utf-8")
            with _tf.open(art / "ref_f32_nommvq_ffn_norm_compact.tar.gz", "w:gz") as tf:
                for fn, payload in members.items():
                    ti = _tf.TarInfo(name=fn)
                    ti.size = len(payload)
                    tf.addfile(ti, _io.BytesIO(payload))

            def _exp1_sub():
                return {
                    "weight_error_metrics_declared_separately": True,
                    "overall_rank_slot_weight_residual": {"max_abs": 0.0855},
                    "overall_expert_id_aligned_weight_residual": {"alignment_mode": "matched_expert_id"},
                }

            def _arm(ex, bd, un, ctrl_id, *, greedy_sha="0" * 64, still_rows=None, new_rows=None):
                return {
                    "control_arm_id": ctrl_id,
                    "all_imposed_sites_matched_ref": True,
                    "free_exact_rows": ex,
                    "free_boundary_flip_rows": bd,
                    "free_unexplained_flip_rows": un,
                    "intervention_effect_vs_control": {
                        "still_mismatched_rows": list(still_rows or []),
                        "newly_introduced_rows": list(new_rows or []),
                    },
                    "nl_logit_parity": {"positions_checked": 127},
                    "greedy_64tok_parity": {"generated_tokens": 64, "greedy_tokens_sha256": greedy_sha},
                    "negative_control": {
                        "all_prefix_positions_bitwise_equal": True,
                        "all_prefix_layers_bitwise_equal": True,
                        "same_layer_free_positions_bitwise_equal": True,
                        "target_topk_bitwise_equal_vs_control": True,
                        "target_scores_bitwise_equal_vs_control": True,
                        "target_expected_id_diff_matched": True,
                    },
                }

            # Synthetic 76 C3 mismatch rows (21 still + 55 newly_introduced)
            c3_still = [
                {"layer_id": 10 + i, "position": 5, "native_only_ids": [i + 1], "oracle_only_ids": [i + 100]}
                for i in range(21)
            ]
            c3_new = [
                {"layer_id": 20 + (i % 25), "position": 8 + (i // 25), "native_only_ids": [i + 2], "oracle_only_ids": [i + 200]}
                for i in range(55)
            ]
            c3_arm = _arm(
                594,
                3,
                73,
                "C0_control_free",
                greedy_sha=vr.CAUSAL_REPLAY_V2_EXPECTED_C3_GREEDY_SHA256,
                still_rows=c3_still,
                new_rows=c3_new,
            )
            syn_c3_n, syn_c3_sig = vr.compute_c3_mismatch_signature_sha256(c3_arm)
            self.assertEqual(syn_c3_n, 76)

            c4_arm = _arm(665, 0, 4, "C3_paired_control_l11_pos5_pos14_ids")
            c4_arm["audit_vs_c0"] = _arm(665, 0, 4, "C0_control_free")
            rep = {
                "schema_version": 3,
                "plan_id": "glm5_stage2b_causal_replay_v2_l20_pos8",
                "profile": "v2-l20-pos8",
                "diagnostic_only_non_qualifying": True,
                "readouts_complete": True,
                "c0_baseline_verified": True,
                "control_native_routing_sha256": vr.CAUSAL_REPLAY_EXPECTED_C0_SHA256,
                "c3_paired_control_verified": True,
                "c3_paired_control_routing_sha256": "a" * 64,
                "c3_paired_control_mismatch_signature_sha256": syn_c3_sig,
                "c5_l41_pos5_warrant_decision": {
                    "warranted": True,
                    "gated_c5_enabled_by_profile": False,
                    "c5_executed": False,
                },
                "experiment_1_shared_router_inputs": {
                    "native_cuda_vs_reference": _exp1_sub(),
                    "native_cpu_f64acc_vs_reference": _exp1_sub(),
                    "native_cuda_vs_native_cpu": _exp1_sub(),
                },
                "experiment_2_causal_route_imposition": {
                    "C0_control_free": _arm(637, 2, 33, "C0_control_free"),
                    "C3_paired_control_l11_pos5_pos14_ids": c3_arm,
                    "C4_impose_c3_plus_l20_pos8_ids": c4_arm,
                },
            }
            (art / "causal_replay_report.json").write_text(json.dumps(rep), encoding="utf-8")
            ok_s1 = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
            )
            self.assertTrue(ok_s1["verified"], ok_s1)

            # Fail closed: default predeclared archived C3 signature rejects different 76 sites with identical 594/3/73 counts!
            bad_diff_sites = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
            )
            self.assertFalse(bad_diff_sites["verified"])
            self.assertTrue(
                any(e.startswith("causal_v2_c3_mismatch_signature_mismatch:") for e in bad_diff_sites["errors"]),
                bad_diff_sites["errors"],
            )

            # Fail closed: C3 greedy SHA drift rejected even when counts + mismatch signature match
            rep["experiment_2_causal_route_imposition"]["C3_paired_control_l11_pos5_pos14_ids"]["greedy_64tok_parity"][
                "greedy_tokens_sha256"
            ] = "f" * 64
            (art / "causal_replay_report.json").write_text(json.dumps(rep), encoding="utf-8")
            bad_greedy = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
            )
            self.assertFalse(bad_greedy["verified"])
            self.assertTrue(
                any(e.startswith("causal_v2_c3_greedy_sha256_mismatch:") for e in bad_greedy["errors"]),
                bad_greedy["errors"],
            )
            rep["experiment_2_causal_route_imposition"]["C3_paired_control_l11_pos5_pos14_ids"]["greedy_64tok_parity"][
                "greedy_tokens_sha256"
            ] = vr.CAUSAL_REPLAY_V2_EXPECTED_C3_GREEDY_SHA256

            # Gated C5 executed cleanly with warrant=true passes
            c5_arm = _arm(667, 0, 1, "C4_impose_c3_plus_l20_pos8_ids")
            c5_arm["audit_vs_c0"] = _arm(667, 0, 1, "C0_control_free")
            rep["c5_l41_pos5_warrant_decision"]["c5_executed"] = True
            rep["experiment_2_causal_route_imposition"][vr.CAUSAL_REPLAY_V2_GATED_C5_ARM_KEY] = c5_arm
            (art / "causal_replay_report.json").write_text(json.dumps(rep), encoding="utf-8")
            ok_s2 = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
            )
            self.assertTrue(ok_s2["verified"], ok_s2)

            # Fail closed: C5 executed when warranted=False
            rep["c5_l41_pos5_warrant_decision"]["warranted"] = False
            (art / "causal_replay_report.json").write_text(json.dumps(rep), encoding="utf-8")
            bad_w = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
            )
            self.assertFalse(bad_w["verified"])
            self.assertIn("causal_v2_c5_executed_without_warrant", bad_w["errors"])

            # Fail closed: C4 violates same-layer causal-cone invariance vs C3, or Exp1 omits split weight metric
            rep["c5_l41_pos5_warrant_decision"]["warranted"] = True
            rep["experiment_2_causal_route_imposition"]["C4_impose_c3_plus_l20_pos8_ids"]["negative_control"][
                "same_layer_free_positions_bitwise_equal"
            ] = False
            del rep["experiment_1_shared_router_inputs"]["native_cuda_vs_reference"][
                "overall_expert_id_aligned_weight_residual"
            ]
            (art / "causal_replay_report.json").write_text(json.dumps(rep), encoding="utf-8")
            bad_nc = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
            )
            self.assertFalse(bad_nc["verified"])
            self.assertIn(
                "causal_v2_nc_failed:C4_impose_c3_plus_l20_pos8_ids:same_layer_free_positions_bitwise_equal",
                bad_nc["errors"],
            )
            self.assertIn(
                "causal_v2_exp1_missing_expert_id_aligned_weight_residual:native_cuda_vs_reference",
                bad_nc["errors"],
            )

            # Explicitly labeled routing-and-greedy-only diagnostic mode (archived 62742706 compact bytes, NL logits pending 22f635d1)
            ref_logits_pin = "22f635d13b225b2f8332631857922c254905fd776b460b7e9854120db98ee7bb"
            def _rg_arm(ex, bd, un, ctrl_id, *, greedy_sha="0" * 64, still_rows=None, new_rows=None, ev_sha="b" * 64):
                a = _arm(ex, bd, un, ctrl_id, greedy_sha=greedy_sha, still_rows=still_rows, new_rows=new_rows)
                a["nl_logit_parity"] = {
                    "status": "pending_missing_reference_logits",
                    "reference_logits_present": False,
                    "expected_reference_logits_sha256": ref_logits_pin,
                    "positions_checked": 0,
                    "eval_logits_sha256": ev_sha,
                }
                return a

            c3_rg = _rg_arm(
                594, 3, 73, "C0_control_free",
                greedy_sha=vr.CAUSAL_REPLAY_V2_EXPECTED_C3_GREEDY_SHA256,
                still_rows=c3_still, new_rows=c3_new,
            )
            c4_rg = _rg_arm(665, 0, 4, "C3_paired_control_l11_pos5_pos14_ids")
            c4_rg["audit_vs_c0"] = _rg_arm(665, 0, 4, "C0_control_free")
            c5_rg = _rg_arm(667, 0, 1, "C4_impose_c3_plus_l20_pos8_ids")
            c5_rg["audit_vs_c0"] = _rg_arm(667, 0, 1, "C0_control_free")
            rep_rg = {
                "schema_version": 3,
                "plan_id": "glm5_stage2b_causal_replay_v2_l20_pos8",
                "profile": "v2-l20-pos8-gated-c5",
                "diagnostic_only_non_qualifying": True,
                "diagnostic_mode": "routing_and_greedy_only_pending_nl_logits",
                "readouts_complete": False,
                "routing_and_greedy_readouts_complete": True,
                "nl_logit_parity_pending": True,
                "pending_reference_logits_sha256": ref_logits_pin,
                "c0_baseline_verified": True,
                "control_native_routing_sha256": vr.CAUSAL_REPLAY_EXPECTED_C0_SHA256,
                "c3_paired_control_verified": True,
                "c3_paired_control_routing_sha256": "a" * 64,
                "c3_paired_control_mismatch_signature_sha256": syn_c3_sig,
                "c5_l41_pos5_warrant_decision": {
                    "warranted": True,
                    "gated_c5_enabled_by_profile": True,
                    "c5_executed": True,
                },
                "experiment_1_shared_router_inputs": {
                    "native_cuda_vs_reference": _exp1_sub(),
                    "native_cpu_f64acc_vs_reference": _exp1_sub(),
                    "native_cuda_vs_native_cpu": _exp1_sub(),
                },
                "experiment_2_causal_route_imposition": {
                    "C0_control_free": _rg_arm(637, 2, 33, "C0_control_free"),
                    "C3_paired_control_l11_pos5_pos14_ids": c3_rg,
                    "C4_impose_c3_plus_l20_pos8_ids": c4_rg,
                    vr.CAUSAL_REPLAY_V2_GATED_C5_ARM_KEY: c5_rg,
                },
            }
            (art / "causal_replay_report.json").write_text(json.dumps(rep_rg), encoding="utf-8")

            # Fail closed: default full verifier MUST reject routing-and-greedy-only report
            rej_default = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
            )
            self.assertFalse(rej_default["verified"])
            self.assertIn("causal_v2_readouts_incomplete", rej_default["errors"])
            self.assertIn("causal_v2_unexpected_nl_logit_parity_pending", rej_default["errors"])

            # Explicit allow_routing_and_greedy_only=True MUST accept cleanly
            ok_rg = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
                allow_routing_and_greedy_only=True,
            )
            self.assertTrue(ok_rg["verified"], ok_rg)
            self.assertEqual(ok_rg["diagnostic_mode"], "routing_and_greedy_only_pending_nl_logits")
            self.assertTrue(ok_rg["nl_logit_parity_pending"])
            self.assertEqual(ok_rg["pending_reference_logits_sha256"], ref_logits_pin)

            # Fail closed: RG-only mode rejects false readouts_complete=True or wrong pending hash
            rep_rg_bad = json.loads(json.dumps(rep_rg))
            rep_rg_bad["readouts_complete"] = True
            rep_rg_bad["pending_reference_logits_sha256"] = "1" * 64
            (art / "causal_replay_report.json").write_text(json.dumps(rep_rg_bad), encoding="utf-8")
            bad_rg = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
                allow_routing_and_greedy_only=True,
            )
            self.assertFalse(bad_rg["verified"])
            self.assertIn("causal_v2_rg_only_must_mark_readouts_complete_false", bad_rg["errors"])
            self.assertIn("causal_v2_rg_only_pending_logits_sha256_mismatch", bad_rg["errors"])

            # Opt-in causal-replay-only single-backend-load mode + gate2_causal_smoke.json verification
            skipped_list = list(vr.CAUSAL_REPLAY_ONLY_REQUIRED_SKIPPED_LEGACY_SUITE3_CHECKS)
            rep_cro = json.loads(json.dumps(rep_rg))
            rep_cro["execution_mode"] = "causal_replay_only_single_backend_load"
            rep_cro["single_backend_load"] = True
            rep_cro["fresh_session_reset_per_arm"] = True
            rep_cro["skipped_legacy_suite3_checks"] = skipped_list
            rep_cro["c0_greedy_sha256"] = vr.CAUSAL_REPLAY_EXPECTED_C0_GREEDY_SHA256
            rep_cro["experiment_2_causal_route_imposition"]["C0_control_free"]["greedy_64tok_parity"][
                "greedy_tokens_sha256"
            ] = vr.CAUSAL_REPLAY_EXPECTED_C0_GREEDY_SHA256
            (art / "causal_replay_report.json").write_text(json.dumps(rep_cro), encoding="utf-8")

            g2_cro = {
                "gate": "glm5_phase2_gate2",
                "mode": "maya-xs",
                "diagnostic_smoke": True,
                "causal_replay_only": True,
                "causal_replay_executed": True,
                "diagnostic_passed": True,
                "checkpoint_pin_verified": True,
                "manifest_sha256": self.pin["expected_manifest_sha256"],
                "qualified": False,
                "qualification_reason": "causal_replay_only_diagnostic_not_for_qualification",
                "skipped_legacy_suite3_checks": skipped_list,
                "budget": {
                    "hot_experts": 12096,
                    "warm_experts": 0,
                    "cold_experts": 0,
                    "post_park_freed_bytes": 0,
                    "post_park_bitwise_equal": False,
                    "post_evict_bitwise_equal": False,
                    "post_ckpt_restore_bitwise_equal": False,
                    "cache_on_off_greedy_equal": False,
                    "cache_on_off_full_logits_bitwise_equal": False,
                    "vram_budget_enforced": True,
                },
            }
            (art / "gate2_causal_smoke.json").write_text(json.dumps(g2_cro), encoding="utf-8")
            ok_cro = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c0_greedy_sha256=vr.CAUSAL_REPLAY_EXPECTED_C0_GREEDY_SHA256,
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
                allow_routing_and_greedy_only=True,
                require_causal_replay_only_gate2_report=True,
            )
            self.assertTrue(ok_cro["verified"], ok_cro)
            self.assertEqual(ok_cro["execution_mode"], "causal_replay_only_single_backend_load")
            self.assertEqual(ok_cro["c0_greedy_tokens_sha256"], vr.CAUSAL_REPLAY_EXPECTED_C0_GREEDY_SHA256)

            # Fail closed: reject if gate2 claims qualified=True, runs park_weights, or omits skipped legacy checks
            g2_bad = json.loads(json.dumps(g2_cro))
            g2_bad["qualified"] = True
            g2_bad["budget"]["post_park_freed_bytes"] = 4096
            g2_bad["skipped_legacy_suite3_checks"] = []
            (art / "gate2_causal_smoke.json").write_text(json.dumps(g2_bad), encoding="utf-8")
            bad_cro = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c0_greedy_sha256=vr.CAUSAL_REPLAY_EXPECTED_C0_GREEDY_SHA256,
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
                allow_routing_and_greedy_only=True,
                require_causal_replay_only_gate2_report=True,
            )
            self.assertFalse(bad_cro["verified"])
            self.assertIn("causal_v2_gate2_must_not_qualify", bad_cro["errors"])
            self.assertIn("causal_v2_gate2_unexpected_park_weights_execution", bad_cro["errors"])
            self.assertIn("causal_v2_gate2_skipped_legacy_suite3_checks_mismatch", bad_cro["errors"])

            # Fail closed: reject mismatched archived C0 greedy SHA-256
            (art / "gate2_causal_smoke.json").write_text(json.dumps(g2_cro), encoding="utf-8")
            bad_c0g = vr.verify_causal_replay_v2_synced_artifacts(
                art,
                expected_manifest_sha256=self.pin["expected_manifest_sha256"],
                expected_oracle_revision=contract["oracle"]["revision"],
                expected_c0_greedy_sha256="f" * 64,
                expected_c3_mismatch_sig_sha256=syn_c3_sig,
                allow_routing_and_greedy_only=True,
                require_causal_replay_only_gate2_report=True,
            )
            self.assertFalse(bad_c0g["verified"])
            self.assertTrue(any(e.startswith("causal_v2_c0_greedy_sha256_mismatch:") for e in bad_c0g["errors"]))

    def test_pro6000_bounded_filter_and_pre_create_binding_abort(self):
        base_offer = {
            "id": 58499528,
            "gpu_name": "RTX PRO 6000 WS",
            "num_gpus": 1,
            "gpu_ram": 97887,
            "cpu_ram": 128000,
            "disk_space": 400,
            "inet_down": 2200.0,
            "inet_down_cost": 0.0026,
            "inet_up_cost": 0.0039,
            "dph_base": 1.5333,
            "storage_cost": 0.20,
            "compute_cap": 1200,
            "cuda_max_good": 13.2,
            "cpu_arch": "amd64",
            "verified": True,
            "external": False,
            "rentable": True,
            "rented": False,
            "reliability2": 0.997,
            "public_ipaddr": "198.51.100.20",
            "geolocation": "Alberta, CA",
            "machine_id": 53585,
            "host_id": 206701,
        }
        b_ok = vr.compute_contract_budget(
            base_offer,
            primary_weights_bytes=self.pin["total_bytes"],
            hard_cap_usd=3.0,
            max_lifetime_minutes=60,
            disk_gb=200.0,
            require_pro6000_sm120a=True,
        )
        self.assertTrue(b_ok["accepted"], b_ok)

        cn_offer = dict(base_offer, id=60510760, geolocation="Beijing, CN", dph_base=1.1333)
        b_cn = vr.compute_contract_budget(
            cn_offer,
            primary_weights_bytes=self.pin["total_bytes"],
            hard_cap_usd=3.0,
            max_lifetime_minutes=60,
            disk_gb=200.0,
            require_pro6000_sm120a=True,
        )
        self.assertFalse(b_cn["accepted"])
        self.assertTrue(any("CN" in r for r in b_cn["reject_reasons"]))

        slow_offer = dict(base_offer, id=62371609, geolocation="Utah, US", inet_down=900.2)
        b_slow = vr.compute_contract_budget(
            slow_offer,
            primary_weights_bytes=self.pin["total_bytes"],
            hard_cap_usd=3.0,
            max_lifetime_minutes=60,
            disk_gb=200.0,
            require_pro6000_sm120a=True,
        )
        self.assertFalse(b_slow["accepted"])
        self.assertTrue(any("1500.0 Mbps" in r for r in b_slow["reject_reasons"]))

        # Verify preferred machine_id=146922 sorts first ahead of cheaper non-CN offer
        pref_offer = dict(
            base_offer,
            id=55977098,
            gpu_name="RTX PRO 6000 S",
            geolocation="Utah, US",
            machine_id=146922,
            host_id=638374,
            dph_base=1.5733,
            inet_down=8068.1,
        )
        acc_list, rej_list = vr.evaluate_offers(
            [base_offer, cn_offer, slow_offer, pref_offer],
            primary_weights_bytes=self.pin["total_bytes"],
            hard_cap_usd=2.57,
            max_lifetime_minutes=60,
            disk_gb=200.0,
            other_ingress_gb=6.0,
            egress_gb=1.0,
            safety_buffer_usd=0.25,
            account_credit_usd=30.0,
            require_pro6000_sm120a=True,
            prefer_machine_id=146922,
        )
        self.assertEqual([x["offer_id"] for x in acc_list], [55977098, 58499528])
        self.assertEqual(len(rej_list), 2)

        a100 = dict(base_offer, id=60057421, gpu_name="A100 PCIE", compute_cap=800, gpu_ram=81920)
        b_a100 = vr.compute_contract_budget(
            a100,
            primary_weights_bytes=self.pin["total_bytes"],
            hard_cap_usd=3.0,
            max_lifetime_minutes=60,
            disk_gb=200.0,
            require_pro6000_sm120a=True,
        )
        self.assertFalse(b_a100["accepted"])
        self.assertTrue(any("gpu_name=" in r for r in b_a100["reject_reasons"]))
        self.assertTrue(any("compute_cap=" in r for r in b_a100["reject_reasons"]))

        low_rel = dict(base_offer, id=59348989, reliability2=0.954)
        b_rel = vr.compute_contract_budget(
            low_rel,
            primary_weights_bytes=self.pin["total_bytes"],
            hard_cap_usd=3.0,
            max_lifetime_minutes=60,
            disk_gb=200.0,
            require_pro6000_sm120a=True,
        )
        self.assertFalse(b_rel["accepted"])
        self.assertTrue(any("reliability=" in r for r in b_rel["reject_reasons"]))

        # Verify pre_create_binding_cmd writes quote JSON and blocks vastai create on non-zero exit
        called_cmds: list[list[str]] = []

        def fake_exec(cmd, timeout=60):
            called_cmds.append(list(cmd))
            if cmd[:3] == ["vastai", "show", "user"]:
                return vr.CmdResult(0, json.dumps({"credit": 31.74, "ssh_key": ""}), "")
            if cmd[:3] == ["vastai", "show", "ssh-keys"]:
                return self._fake_show_ssh_keys_ok()
            if cmd[:2] == ["bash", "-lc"]:
                return vr.CmdResult(1, "", "guardian ledger rejected quote")
            raise AssertionError(f"Unexpected cmd after binding failure: {cmd}")

        with tempfile.TemporaryDirectory() as td:
            art = Path(td)
            with self.assertRaises(RuntimeError) as ctx:
                vr.execute_single_contract(
                    offer_budget=b_ok,
                    pin_profile=self.pin,
                    confirm_launch_review="att-53ee333b",
                    artifacts_dir=art,
                    disk_gb=200.0,
                    hard_cap_usd=3.0,
                    max_lifetime_minutes=60,
                    stage="causal-replay",
                    contract_label="ingine-glm5-causal-834-20261126",
                    pre_create_binding_cmd="echo bind {offer_id} {machine_id} {quote_json}",
                    exec_fn=fake_exec,
                    sleep_fn=lambda _: None,
                    clock_fn=lambda: 100.0,
                )
            self.assertIn("Pre-create binding command failed", str(ctx.exception))
            self.assertFalse(any(c[:3] == ["vastai", "create", "instance"] for c in called_cmds))
            q_doc = json.loads((art / "pre_create_offer_quote.json").read_text(encoding="utf-8"))
            self.assertEqual(q_doc["run_label"], "ingine-glm5-causal-834-20261126")
            self.assertEqual(q_doc["offer_budget"]["offer_id"], 58499528)
            self.assertEqual(q_doc["offer_budget"]["machine_id"], 53585)


if __name__ == "__main__":
    unittest.main()
