"""Pure-CPU unit tests for Wave-0 infrastructure:
- planners/core.py: PLAN_IGNORE_BOX=1 backward compatibility alongside PLAN_BOX, PLAN_BALL_R, PLAN_PATCH_POW
- scripts/run_task.sh: env-capture regex (including digit-containing vars like PLAN_FP32) and shell syntax
- planners/run_client.py: uniform torch.compile across all planners, @torch.compiler.disable unwrapping,
  PLAN_PRECISION resolution, compile_meta.json sidecar, and fullgraph-traceable Turing GQA SDPA patch
- scripts/profile_predictor_batches.py: timing aggregation, optimal_batches.json planner projections,
  CSV export, and torch-free --plot-only figure generation.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from planners import core, run_client  # noqa: E402
import profile_predictor_batches as ppb  # noqa: E402


@contextlib.contextmanager
def _env_override(**updates):
    old = {}
    for k, v in updates.items():
        old[k] = os.environ.get(k)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = str(v)
    try:
        yield
    finally:
        for k, prev in old.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


# ── 1. planners/core.py: PLAN_IGNORE_BOX & action_domain ────────────────────────────────────────────────


def test_action_domain_plan_ignore_box_restores_ball_and_preserves_existing():
    # Default (PLAN_IGNORE_BOX unset): emb=2 -> box(0.05 * repeat), emb=3 -> ball(maxnorm)
    with _env_override(PLAN_IGNORE_BOX=None, PLAN_BOX=None, PLAN_BALL_R=None):
        d2 = core.action_domain(maxnorm=0.30, repeat=2, embodiment=2)
        assert d2.kind == "box" and math.isclose(d2.radius, 0.10) and math.isclose(d2.box, 0.10)

        d3 = core.action_domain(maxnorm=0.30, repeat=1, embodiment=3)
        assert d3.kind == "ball" and math.isclose(d3.radius, 0.30) and d3.box == 0.0

    # PLAN_IGNORE_BOX=0 leaves PLAN_BOX / embodiment behavior 100% intact
    with _env_override(PLAN_IGNORE_BOX="0", PLAN_BOX="0.08", PLAN_BALL_R="0.15"):
        d = core.action_domain(maxnorm=0.30, repeat=2, embodiment=2)
        assert d.kind == "box" and math.isclose(d.radius, 0.08)

    with _env_override(PLAN_IGNORE_BOX="0", PLAN_BOX="0", PLAN_BALL_R="0.12"):
        d = core.action_domain(maxnorm=0.30, repeat=2, embodiment=2)
        assert d.kind == "ball" and math.isclose(d.radius, 0.12) and d.box == 0.0

    # PLAN_IGNORE_BOX=1 ignores embodiment-2 clipping box (and any preset PLAN_BOX) -> ball(maxnorm)
    with _env_override(PLAN_IGNORE_BOX="1", PLAN_BOX="0.10", PLAN_BALL_R=None):
        d = core.action_domain(maxnorm=0.30, repeat=2, embodiment=2)
        assert d.kind == "ball" and math.isclose(d.radius, 0.30) and d.box == 0.0 and d.embodiment_id == 2

    # PLAN_IGNORE_BOX=1 + PLAN_BALL_R=0.10 -> ball(0.10)
    with _env_override(PLAN_IGNORE_BOX="1", PLAN_BOX=None, PLAN_BALL_R="0.10"):
        d = core.action_domain(maxnorm=0.30, repeat=2, embodiment=2)
        assert d.kind == "ball" and math.isclose(d.radius, 0.10) and d.box == 0.0


def test_problem_with_plan_ignore_box_and_patch_weights():
    torch.manual_seed(7)
    V, H, W, C = 2, 3, 4, 5
    goal = torch.randn(1, 1, V, H, W, C)
    obs = torch.randn(1, 1, V, H, W, C)
    wm_state = SimpleNamespace(features=obs, embodiment_ids=torch.tensor([[2]]))
    pw = core.patch_weights(wm_state, goal, q=4.0)

    with _env_override(PLAN_IGNORE_BOX="1", PLAN_BOX="0.10", PLAN_BALL_R="0.10"):
        prob = core.Problem(
            wm_state,
            goal,
            [0.5, 0.5],
            step_func=lambda *a, **kw: None,
            device="cpu",
            use_cache=True,
            maxnorm=0.30,
            repeat=2,
            embodiment=2,
            patch_w=pw,
        )
    assert prob.domain.kind == "ball"
    assert math.isclose(prob.box, 0.10) and math.isclose(prob.maxnorm, 0.10)
    F_pred = torch.randn(4, V, H * W * C)
    wfull = pw.repeat_interleave(C, dim=1)[None]
    expected_J = ((F_pred - goal.flatten(3, 5)[:, 0]).abs() * wfull).mean(-1).mean(-1)
    assert torch.allclose(prob.score.J(F_pred), expected_J, atol=1e-6)


# ── 2. scripts/run_task.sh: env-capture regex & syntax ──────────────────────────────────────────────────


def test_run_task_sh_syntax_and_env_capture_regex():
    script_path = REPO_ROOT / "scripts" / "run_task.sh"
    res = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"

    text = script_path.read_text(encoding="utf-8")
    m = re.search(r"env\s*\|\s*grep\s+-E\s+'([^']+)'", text)
    assert m is not None, "Could not find env | grep -E regex in scripts/run_task.sh"
    pattern = m.group(1)

    sample_env = "\n".join(
        [
            "PLANNER=gn_fd",
            "PLAN_FP32=0",
            "PLAN_COMPILE=1",
            "PLAN_COMPILE_MODE=default",
            "PLAN_COMPILE_DYNAMIC=1",
            "PLAN_PRECISION=fp16",
            "PLAN_PATCH_POW=4",
            "PLAN_BALL_R=0.10",
            "PLAN_IGNORE_BOX=1",
            "PLAN_BOX=0.10",
            "GN_ITERS=10",
            "GD_LR=0.3",
            "MPPI_SAMPLES=32",
            "CMA_SIGMA=0.10",
            "HOME=/tmp",
            "PATH=/usr/bin",
            "OTHER_PLAN_FP32=1",
        ]
    )
    grep_proc = subprocess.run(
        ["grep", "-E", pattern],
        input=sample_env,
        capture_output=True,
        text=True,
        check=True,
    )
    captured = set(grep_proc.stdout.strip().splitlines())
    expected_present = {
        "PLANNER=gn_fd",
        "PLAN_FP32=0",
        "PLAN_COMPILE=1",
        "PLAN_COMPILE_MODE=default",
        "PLAN_COMPILE_DYNAMIC=1",
        "PLAN_PRECISION=fp16",
        "PLAN_PATCH_POW=4",
        "PLAN_BALL_R=0.10",
        "PLAN_IGNORE_BOX=1",
        "PLAN_BOX=0.10",
        "GN_ITERS=10",
        "GD_LR=0.3",
        "MPPI_SAMPLES=32",
        "CMA_SIGMA=0.10",
    }
    assert expected_present.issubset(captured), f"Missing vars: {expected_present - captured}"
    assert "HOME=/tmp" not in captured
    assert "OTHER_PLAN_FP32=1" not in captured


# ── 3. planners/run_client.py: compile wiring, disable unwrap, precision, GQA patch ─────────────────────


def test_run_client_resolve_precision():
    assert run_client.resolve_precision("auto", capability=(7, 5)) == ("fp16", torch.float16)
    assert run_client.resolve_precision("auto", capability=(8, 0)) == ("bf16", torch.bfloat16)
    assert run_client.resolve_precision("auto", capability=(9, 0)) == ("bf16", torch.bfloat16)
    assert run_client.resolve_precision("fp16", capability=(9, 0)) == ("fp16", torch.float16)
    assert run_client.resolve_precision("bf16", capability=(7, 5)) == ("bf16", torch.bfloat16)
    with pytest.raises(ValueError, match="PLAN_PRECISION"):
        run_client.resolve_precision("int8", capability=(8, 0))


def test_run_client_uniform_compile_unwraps_compiler_disable_and_writes_meta(tmp_path: Path, capsys):
    spy_calls: list[int] = []

    def spy_backend(gm, example_inputs):
        spy_calls.append(len(example_inputs))
        return gm.forward

    class FakePredictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.action_dim = 48
            self.state_dim = 14
            self.state_tokens = 1
            self.embodiment_list = ["a", "b", "franka_omron", "franka_omron_state_delta"]
            self.is_multiembodiment = True
            self.view_map = [0, 1, 2]
            self.proj = nn.Linear(8, 8)

        def forward(self, x):
            return self.proj(x) + 1.0

    class FakeWorldModel:
        def __init__(self):
            pred = FakePredictor()
            self.transition_model = pred
            self.model = pred

        def forward(self, x):
            return self.transition_model(x)

        @torch.compiler.disable
        def step(self, x):
            return self.forward(x)

        @torch.compiler.disable
        def batched_forward(self, x):
            return self.forward(x)

        @classmethod
        def load_pretrained(cls, *args, **kwargs):
            return cls()

    run_client.patch_world_model_load_pretrained(FakeWorldModel, backend=spy_backend)
    # Idempotency check
    run_client.patch_world_model_load_pretrained(FakeWorldModel, backend=spy_backend)

    plan_log = tmp_path / "run_eager" / "plan_log.jsonl"
    x = torch.randn(3, 8)

    # PLAN_COMPILE=0 (default): stays eager, no sidecar written
    with _env_override(PLAN_COMPILE="0", PLAN_PRECISION=None, PLAN_LOG=str(plan_log)):
        wm_eager = FakeWorldModel.load_pretrained("dummy")
        y_eager = wm_eager.step(x)
    assert spy_calls == []
    assert not (plan_log.parent / "compile_meta.json").exists()

    # PLAN_COMPILE=1: compiles both transition_model & model, unwraps @torch.compiler.disable on step/batched_forward,
    # executes the compiled predictor on both wm.step (CEM path) and wm.batched_forward, and writes compile_meta.json.
    plan_log_comp = tmp_path / "run_comp" / "plan_log.jsonl"
    with _env_override(
        PLAN_COMPILE="1",
        PLAN_COMPILE_MODE="default",
        PLAN_COMPILE_DYNAMIC="1",
        PLAN_PRECISION="fp16",
        PLAN_LOG=str(plan_log_comp),
        PLANNER="cem",
    ):
        wm_comp = FakeWorldModel.load_pretrained("dummy")
        assert wm_comp.transition_model is wm_comp.model
        # Attributes remain proxied transparently through OptimizedModule
        assert wm_comp.transition_model.action_dim == 48
        assert wm_comp.model.embodiment_list[2] == "franka_omron"
        y_comp = wm_comp.step(x)
        y_batched = wm_comp.batched_forward(x)

    assert len(spy_calls) >= 1, "Expected compiled backend to actually run through wm.step!"
    assert y_comp.shape == y_eager.shape
    assert torch.allclose(y_comp, y_batched, atol=1e-6)

    meta_path = plan_log_comp.parent / "compile_meta.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["plan_compile"] is True
    assert meta["compile_status"] == "ok"
    assert meta["compile_mode"] == "default"
    assert meta["compile_dynamic"] is True
    assert meta["precision_resolved"] == "fp16"
    assert meta["compiled_targets"] == ["transition_model", "model"]
    assert set(meta["unwrapped_methods"]) == {"step", "batched_forward"}

    err_txt = capsys.readouterr().err
    assert "[run_client] predictor runtime:" in err_txt


def test_autodiff_planners_auto_select_static_compile_dynamic_false(monkeypatch):
    monkeypatch.setenv("PLAN_COMPILE", "1")
    monkeypatch.setenv("PLANNER", "lbfgs")
    monkeypatch.delenv("PLAN_COMPILE_DYNAMIC", raising=False)
    cfg = run_client.compile_config_from_env(capability=(8, 0))
    assert cfg["dynamic"] is False
    assert cfg["auto_static_autodiff"] is True

    monkeypatch.setenv("PLAN_COMPILE_DYNAMIC", "1")
    cfg = run_client.compile_config_from_env(capability=(8, 0))
    assert cfg["dynamic"] is True
    assert cfg["auto_static_autodiff"] is False

    monkeypatch.setenv("PLANNER", "cem")
    monkeypatch.delenv("PLAN_COMPILE_DYNAMIC", raising=False)
    cfg = run_client.compile_config_from_env(capability=(8, 0))
    assert cfg["dynamic"] is True
    assert cfg["auto_static_autodiff"] is False


def test_cast_large_predictor_weights_keeps_norms_fp32(monkeypatch):
    class TinyPred(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(8, 8)
            self.norm = nn.LayerNorm(8)

    class FakeWM:
        def __init__(self):
            self.transition_model = TinyPred()

    monkeypatch.delenv("PLAN_FP32", raising=False)
    monkeypatch.delenv("PLAN_HALF_WEIGHTS", raising=False)
    wm = FakeWM()
    # Below 10 GB auto threshold -> untouched
    res_skip = run_client.cast_large_predictor_weights(wm, torch.float16, threshold_gb=10.0)
    assert res_skip["half_weights_cast"] is False
    assert wm.transition_model.lin.weight.dtype == torch.float32

    # Force cast (simulating 4B/8B > 10 GB) -> Linear fp16, LayerNorm stays fp32
    res_cast = run_client.cast_large_predictor_weights(wm, torch.float16, force=True)
    assert res_cast["half_weights_cast"] is True
    assert wm.transition_model.lin.weight.dtype == torch.float16
    assert wm.transition_model.norm.weight.dtype == torch.float32


def test_turing_gqa_sdpa_patch_is_fullgraph_dynamo_traceable():
    prev_sdpa = F.scaled_dot_product_attention
    prev_pre_ampere = run_client._PRE_AMPERE
    try:
        assert run_client.install_turing_gqa_patch(force_pre_ampere=True) is True
        torch.manual_seed(0)
        q = torch.randn(2, 8, 6, 16)
        k = torch.randn(2, 2, 6, 16)
        v = torch.randn(2, 2, 6, 16)

        # Reference via manual repeat_interleave on original SDPA
        ref = run_client._ORIG_SDPA(
            q,
            k.repeat_interleave(4, dim=1),
            v.repeat_interleave(4, dim=1),
            enable_gqa=False,
        )

        class GQABlock(nn.Module):
            def forward(self, q_, k_, v_):
                return F.scaled_dot_product_attention(q_, k_, v_, enable_gqa=True)

        compiled_gqa = torch.compile(GQABlock(), backend="eager", fullgraph=True, dynamic=True)
        out = compiled_gqa(q, k, v)
        assert torch.allclose(out, ref, atol=1e-6)
    finally:
        F.scaled_dot_product_attention = prev_sdpa
        run_client._PRE_AMPERE = prev_pre_ampere


# ── 4. scripts/profile_predictor_batches.py: aggregation, optimal_batches.json & --plot-only ───────────


def _make_synthetic_profile_data() -> dict:
    """Realistic multi-size eager+compiled batch profile with saturation knees and OOM ceilings."""
    batches = [1, 8, 16, 32, 64, 128, 256, 512, 1024]
    # (size, step, launch_overhead_ms, compute_ms_per_sample, oom_batch_eager, oom_batch_comp, comp_speedup)
    specs = [
        ("22m", "150k", 3.5, 0.12, None, None, 1.35),
        ("300m", "300k", 11.0, 0.85, 512, 512, 1.45),
        ("1b", "300k", 24.0, 2.40, 128, 128, 1.50),
    ]
    rows = []
    parity = {}
    for sz, st, base_ms, slope_ms, oom_e, oom_c, sp in specs:
        for mode in ("eager", "compiled"):
            oom_b = oom_e if mode == "eager" else oom_c
            scale = 1.0 if mode == "eager" else (1.0 / sp)
            for B in batches:
                if oom_b is not None and B >= oom_b:
                    rows.append(
                        {
                            "size": sz,
                            "step": st,
                            "mode": mode,
                            "precision": "fp16",
                            "compile_mode": "default" if mode == "compiled" else "",
                            "compile_dynamic": True if mode == "compiled" else "",
                            "batch_size": B,
                            "context_len": 2,
                            "action_repeat": 2,
                            "embodiment_id": 2,
                            "oom": True,
                            "skipped_after_oom": B > oom_b,
                            "error": "CUDA out of memory" if B == oom_b else f"skipped after OOM at B={oom_b}",
                        }
                    )
                    continue
                med = (base_ms + slope_ms * B) * scale
                h1_med = 2.0 * med + 1.2
                rows.append(
                    {
                        "size": sz,
                        "step": st,
                        "mode": mode,
                        "precision": "fp16",
                        "compile_mode": "default" if mode == "compiled" else "",
                        "compile_dynamic": True if mode == "compiled" else "",
                        "batch_size": B,
                        "context_len": 2,
                        "action_repeat": 2,
                        "embodiment_id": 2,
                        "oom": False,
                        "skipped_after_oom": False,
                        "median_ms": round(med, 4),
                        "mean_ms": round(med * 1.01, 4),
                        "std_ms": round(med * 0.02, 4),
                        "p90_ms": round(med * 1.03, 4),
                        "ms_per_sample": round(med / B, 5),
                        "samples_per_sec": round(1000.0 * B / med, 2),
                        "h1_median_ms": round(h1_med, 4),
                        "h1_mean_ms": round(h1_med * 1.01, 4),
                        "h1_std_ms": round(h1_med * 0.02, 4),
                        "h1_p90_ms": round(h1_med * 1.03, 4),
                        "h1_ms_per_sample": round(h1_med / B, 5),
                        "h1_samples_per_sec": round(1000.0 * B / h1_med, 2),
                        "peak_vram_mb": round(1200.0 + 45.0 * B, 1),
                        "peak_vram_step_mb": round(1100.0 + 42.0 * B, 1),
                        "peak_vram_h1_mb": round(1200.0 + 45.0 * B, 1),
                        "compile_warmup_s": 12.5 if mode == "compiled" else 0.4,
                        "first_call_ms": round(med * (15.0 if mode == "compiled" else 1.2), 2),
                        "parity_max_abs_diff": 2.4e-3 if (mode == "compiled" and B == 8) else None,
                        "parity_mean_abs_diff": 3.1e-4 if (mode == "compiled" and B == 8) else None,
                        "error": None,
                    }
                )
        parity[sz] = {
            "batch_size": 8,
            "step_1": {"max_abs_diff": 2.4e-3, "mean_abs_diff": 3.1e-4, "rel_l2_diff": 1.2e-4},
            "h1_rollout": {"max_abs_diff": 4.1e-3, "mean_abs_diff": 5.5e-4, "rel_l2_diff": 2.1e-4},
        }
    return {
        "metadata": {
            "gpu_name": "Quadro RTX 8000",
            "gpu_capability": [7, 5],
            "gpu_total_vram_mb": 48601.0,
            "torch_version": "2.6.0+cu124",
            "cuda_version": "12.4",
            "precision_requested": "auto",
            "precision_resolved": "fp16",
            "compile_mode": "default",
            "compile_dynamic": True,
            "context_len": 2,
            "action_repeat": 2,
            "embodiment_id": 2,
        },
        "models": {},
        "parity": parity,
        "rows": rows,
    }


def test_profile_parse_step_map_and_timing_summary():
    sm = ppb.parse_step_map(["22m", "50m", "100m", "300m", "1b"])
    assert sm == {"22m": "150k", "50m": "120k", "100m": "150k", "300m": "300k", "1b": "300k"}

    sm_ov = ppb.parse_step_map(["22m", "300m"], "22m:200k,300m:400k")
    assert sm_ov == {"22m": "200k", "300m": "400k"}

    stats = ppb.summarize_timing_samples([10.0, 20.0, 30.0, 40.0, 50.0], batch_size=8)
    assert math.isclose(stats["median_ms"], 30.0)
    assert math.isclose(stats["mean_ms"], 30.0)
    assert math.isclose(stats["ms_per_sample"], 30.0 / 8.0)
    assert math.isclose(stats["samples_per_sec"], round(8000.0 / 30.0, 2))


def test_build_optimal_batches_and_planner_projections():
    data = _make_synthetic_profile_data()
    opt = ppb.build_optimal_batches(data)

    # Check 300m OOM ceiling and optimal batch size
    m300_eager = opt["sizes"]["300m"]["modes"]["eager"]
    assert m300_eager["max_non_oom_batch"] == 256
    assert m300_eager["first_oom_batch"] == 512
    assert m300_eager["optimal_batch_step"] == 256
    assert m300_eager["saturation_knee_batch"] <= 256
    assert m300_eager["speedup_vs_b1_per_sample"] > 5.0

    # Check 1b OOM ceiling
    m1b_comp = opt["sizes"]["1b"]["modes"]["compiled"]
    assert m1b_comp["max_non_oom_batch"] == 64
    assert m1b_comp["first_oom_batch"] == 128

    # Check cross-mode speedup (matches synthetic 1.45x on 300m)
    assert math.isclose(opt["sizes"]["300m"]["compiled_vs_eager"]["optimal_ms_per_sample_speedup"], 1.45, rel_tol=0.02)

    # Check all 5 projected planners exist and obey exact rollout counts & speedup invariants
    projs = m300_eager["projected_episodes"]
    assert set(projs.keys()) == {"CEM-128", "CEM-Heavy", "CEM-3", "CEM-Official", "Ray-GN"}
    assert projs["CEM-128"]["total_rollouts_per_ep"] == 640
    assert projs["CEM-Heavy"]["total_rollouts_per_ep"] == 8704
    assert projs["CEM-3"]["total_rollouts_per_ep"] == 15360
    assert projs["CEM-Official"]["total_rollouts_per_ep"] == 56320
    assert projs["Ray-GN"]["total_rollouts_per_ep"] == 365

    # Exact verification of CEM-Official on 300m eager:
    # 55 iters x pop=1024. Max non-OOM is 256 -> 4 calls/iter -> 220 seq calls at B=256.
    # At B=256: med = 11.0 + 0.85 * 256 = 228.6 ms -> h1_med = 458.4 ms -> 220 * 0.4584 = 100.848 s.
    assert projs["CEM-Official"]["batch_used_optimal"] == 256
    assert projs["CEM-Official"]["seq_calls_optimal"] == 220
    assert projs["CEM-Official"]["seq_calls_baseline"] == 3520
    assert math.isclose(projs["CEM-Official"]["projected_ep_s_optimal"], 220 * (2.0 * (11.0 + 0.85 * 256) + 1.2) / 1000.0, rel_tol=1e-3)
    assert projs["CEM-Official"]["projected_ep_s_baseline"] > projs["CEM-Official"]["projected_ep_s_optimal"]

    # Ray-GN interpolates B=6 between B=1 and B=8
    assert projs["Ray-GN"]["interpolated"] is True
    assert projs["Ray-GN"]["seq_calls_optimal"] == 65


def test_profile_plot_only_cli_end_to_end(tmp_path: Path):
    data = _make_synthetic_profile_data()
    in_json = tmp_path / "batch_profile.json"
    in_json.write_text(json.dumps(data), encoding="utf-8")
    out_dir = tmp_path / "rendered"

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "profile_predictor_batches.py"),
        "--plot-only",
        str(in_json),
        "--out-dir",
        str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "Outputs ready" in res.stderr

    csv_path = out_dir / "batch_profile.csv"
    opt_path = out_dir / "optimal_batches.json"
    png_path = out_dir / "batch_profile.png"
    pdf_path = out_dir / "batch_profile.pdf"

    assert csv_path.is_file()
    with open(csv_path, newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(data["rows"])

    assert opt_path.is_file()
    opt_loaded = json.loads(opt_path.read_text(encoding="utf-8"))
    assert set(opt_loaded["sizes"].keys()) == {"22m", "300m", "1b"}

    assert png_path.is_file() and png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert png_path.stat().st_size > 10_000
    assert pdf_path.is_file() and pdf_path.read_bytes()[:5] == b"%PDF-"
    assert pdf_path.stat().st_size > 5_000


def test_cem_roofline_bit_exact_and_no_pcie_or_gc(monkeypatch):
    import gc
    import random
    import numpy as np
    from planners import planners as pl_mod

    class FakeState:
        def __init__(self, features, to_counter=None):
            self.features = features
            self._to_counter = to_counter if to_counter is not None else [0]

        def to(self, device):
            self._to_counter[0] += 1
            return FakeState(self.features.to(device), self._to_counter)

        def repeat(self, n):
            return FakeState(self.features.repeat(n, 1, 1, 1, 1, 1), self._to_counter)

    seen_batches = []

    def fake_step(action, history, no_grad=True, device="cpu", use_cache=True, batch=100):
        seen_batches.append(batch)
        # Deterministic linear map from action [B, 1, 7] to features [B, 1, V=2, H=2, W=2, C=4]
        B = action.shape[0]
        feat = history.features[:, :1] + action[:, :1, :4].reshape(B, 1, 1, 1, 1, 4).expand(B, 1, 2, 2, 2, 4)
        return feat, FakeState(feat, history._to_counter)

    class FakeWM:
        step = staticmethod(fake_step)

    # Reference upstream CEM logic (CPU repeat + per-batch .to + gc.collect)
    def ref_upstream_cem(wm_state, goal_features, samples, num_batches, cem_steps):
        rollout = 1
        action_dim = 7
        action_repeat = 2
        mean = torch.zeros((rollout, action_dim))
        std = torch.cat([torch.ones((rollout, 6)) * 0.25, torch.ones((rollout, 1)) * 0.10], dim=1)
        std[:, 3:6] = 0.0
        wm_rep = wm_state.repeat(samples)
        V = wm_rep.features.shape[2]
        mean_list, std_list, rewards = [], [], []
        for _ in range(cem_steps):
            action_batches, reward_batches = [], []
            for _b in range(num_batches):
                action_stats = []
                rewards_sequence = torch.zeros((samples, rollout, V))
                history = wm_rep.to("cpu")
                for h in range(rollout):
                    r = np.random.uniform(size=samples)
                    th1 = np.random.uniform(size=samples) * 2 * np.pi
                    th2 = np.random.uniform(size=samples) * 2 * np.pi
                    action_samples = torch.from_numpy(
                        np.stack([r * np.cos(th1) * np.cos(th2), r * np.cos(th1) * np.sin(th2), r * np.sin(th1)], axis=1)
                    ).float()
                    rot = torch.from_numpy(np.random.normal(size=(samples, 3))).float()
                    action_samples = torch.cat([action_samples, rot], dim=1) * std[h][:6] + mean[h][:6]
                    action_samples[:, 3:6] = 0.0
                    norms = action_samples[:, :3].norm(p=2, dim=1, keepdim=True)
                    action_samples[:, :3] = torch.where(norms < 0.30, action_samples[:, :3], action_samples[:, :3] / norms * 0.30)
                    action_samples = torch.cat([action_samples, torch.zeros((samples, 1))], dim=1)
                    new_action = action_samples[:, None]
                    action_stats.append(new_action.cpu())
                    for _k in range(action_repeat):
                        state, history = fake_step(new_action / action_repeat, history, device="cpu", batch=100)
                action_batches.append(torch.cat(action_stats, dim=1))
                sims = -torch.abs(goal_features.flatten(3, 5) - state.flatten(3, 5)).mean(-1)
                rewards_sequence[:, 0:1] = sims
                reward_batches.append(rewards_sequence)
            rb = torch.cat(reward_batches, dim=0)
            acs = torch.cat(action_batches, dim=0)
            returns = rb.sum(1)
            sims_all = returns.clone()
            for j in range(V):
                returns[:, j] *= 0.5
            top = returns.sum(1).topk(4, largest=True)
            sel = acs[top.indices]
            mean = torch.cat([sel.mean(0)[:, :6], sel.mean(0)[:, 6:]], dim=1)
            std = torch.cat([sel.std(0)[:, :6] * 0.75 + std[:, :6] * 0.25, sel.std(0)[:, 6:] * 0.75 + std[:, 6:] * 0.25], dim=1)
            mean_list.append(mean.clone())
            std_list.append(std.clone())
            rewards.append(sims_all[top.indices].mean(0))
        return rewards, mean_list, std_list

    torch.manual_seed(42)
    f0 = torch.randn(1, 1, 2, 2, 2, 4)
    goal = torch.randn(1, 1, 2, 2, 2, 4)

    # Run reference
    random.seed(123); np.random.seed(123); torch.manual_seed(123)
    ref_r, ref_m, ref_s = ref_upstream_cem(FakeState(f0), goal, samples=128, num_batches=2, cem_steps=3)

    # Run cem_roofline and assert gc.collect is never called, .to() called ONCE, batch=128
    gc_calls = []
    monkeypatch.setattr(gc, "collect", lambda *a, **k: gc_calls.append(1))
    seen_batches.clear()
    to_counter = [0]
    random.seed(123); np.random.seed(123); torch.manual_seed(123)
    got_r, got_m, got_s = pl_mod.cem_roofline(
        FakeWM(),
        FakeState(f0, to_counter),
        goal,
        rollout=1,
        cem_steps=3,
        action_repeat=2,
        samples=128,
        num_batches=2,
        cutoff=4,
        maxnorm=0.30,
        robot_init_std=0.25,
        device="cpu",
        view_weights=[0.5, 0.5],
    )

    assert gc_calls == [], f"cem_roofline must never call gc.collect(), got {len(gc_calls)}"
    assert to_counter[0] == 1, f"wm_state.to(device) should be called ONCE, got {to_counter[0]}"
    assert all(b == 128 for b in seen_batches), f"Expected batch=128, got {set(seen_batches)}"
    for rr, gr in zip(ref_r, got_r):
        assert torch.equal(rr, gr)
    for rm, gm in zip(ref_m, got_m):
        assert torch.equal(rm, gm)
    for rs, gs in zip(ref_s, got_s):
        assert torch.equal(rs, gs)

