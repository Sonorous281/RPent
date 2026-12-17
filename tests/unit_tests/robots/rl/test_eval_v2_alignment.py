# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests verifying v2 unified alignment across sim rollout, real Franka, and eval/."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_registry_default_max_turns_matches_unified_tts_eval() -> None:
    from robots.rl.envs.registry import DEFAULT_MAX_TURNS, default_max_turns

    expected = {
        "robopaint": 100,
        "robodojo": 100,
        "robouniverse": 100,
        "real_dual_franka": 100,
        "libero": 100,
        "robotwin": 100,
        "robolab": 100,
        "maniskill": 100,
        "metaworld": 100,
        "real_franka": 100,
        "real_arx": 100,
        "real_dual_arx": 100,
    }
    for env_name, turns in expected.items():
        assert DEFAULT_MAX_TURNS[env_name] == turns
        assert default_max_turns(env_name) == turns


def test_rollout_cli_defaults_and_seed_passthrough(tmp_path: Path) -> None:
    from robots.rl.sft.rollout import _build_parser, run_episode

    parser = _build_parser()
    args = parser.parse_args(
        [
            "--sim-url",
            "http://127.0.0.1:28561",
            "--tasks-jsonl",
            str(tmp_path / "tasks.jsonl"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert args.keep_messages == 10
    assert args.keep_recent_images == 4
    assert args.keep_recent_thinking == 4
    assert args.preserve_opening_images is True
    assert args.temperature == pytest.approx(0.6)
    assert args.top_p == pytest.approx(0.90)
    assert args.top_k == 20
    assert args.seed is None
    assert args.max_tokens == 8192
    assert args.max_episode_steps == 25000
    assert args.context_window == 131072
    assert args.context_management == "dynamic"
    assert args.max_actions_per_call == 4
    assert args.max_parallel_read_calls == 1
    assert args.max_output_retries == 1
    assert args.thinking is True
    assert args.include_jaw_mm is True

    args_seeded = parser.parse_args(
        [
            "--sim-url",
            "http://127.0.0.1:28561",
            "--tasks-jsonl",
            str(tmp_path / "tasks.jsonl"),
            "--output-dir",
            str(tmp_path / "out"),
            "--seed",
            "12345",
        ]
    )
    assert args_seeded.seed == 12345

    # Verify seed forwarding (both None and explicit int) & trajectory rollout_config
    async def _run_with_seed(seed_val: int | None, out_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        seen_payloads: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/sessions/open"):
                return httpx.Response(
                    200,
                    json={
                        "session_id": "s1",
                        "environment": "libero",
                        "system_prompt": "sys",
                        "user_message": "usr",
                        "initial_observation": "{}",
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "view_env",
                                    "parameters": {"type": "object", "properties": {}},
                                },
                            }
                        ],
                        "done": False,
                        "success": False,
                        "truncated": False,
                        "images": [],
                    },
                )
            if url.endswith("/chat/completions"):
                body = json.loads(request.content.decode("utf-8"))
                seen_payloads.append(body)
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "reasoning_content": "plan",
                                    "tool_calls": [
                                        {
                                            "id": "c0",
                                            "type": "function",
                                            "function": {"name": "view_env", "arguments": "{}"},
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "prompt_tokens_details": {"cached_tokens": 50},
                        },
                    },
                )
            if url.endswith("/execute"):
                return httpx.Response(
                    200,
                    json={
                        "text": '{"ok":true}',
                        "images": [],
                        "done": True,
                        "success": True,
                        "truncated": False,
                    },
                )
            if "/execute_batch" in url:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "text": '{"ok":true}',
                                "images": [],
                                "done": True,
                                "success": True,
                                "truncated": False,
                            }
                        ]
                    },
                )
            if "/close" in url:
                return httpx.Response(200, json={"ok": True})
            raise AssertionError(f"Unexpected URL: {url}")

        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            await run_episode(
                model_url="http://mock-llm/v1",
                model_name="Qwen3.8-27B",
                sim_url="http://mock-sim",
                task={"environment": "libero"},
                seed=seed_val,
                provider="sglang",
                output_dir=out_dir,
                save_trajectory=True,
                client=client,
            )
        traj = json.loads((out_dir / "trajectory.json").read_text(encoding="utf-8"))
        return seen_payloads[0], traj

    p_none, t_none = asyncio.run(_run_with_seed(None, tmp_path / "ep_none"))
    assert "seed" not in p_none
    assert p_none["temperature"] == pytest.approx(0.6)
    assert p_none["top_p"] == pytest.approx(0.90)
    assert p_none["top_k"] == 20
    assert p_none["parallel_tool_calls"] is False
    assert t_none["rollout_config"]["seed"] is None
    assert t_none["rollout_config"]["context_window"] == 131072
    assert t_none["rollout_config"]["max_episode_steps"] == 25000
    assert t_none["rollout_config"]["max_turns"] == 100
    assert t_none["rollout_config"]["temperature"] == pytest.approx(0.6)
    assert t_none["rollout_config"]["top_p"] == pytest.approx(0.90)

    p_seed, t_seed = asyncio.run(_run_with_seed(777, tmp_path / "ep_seed"))
    assert p_seed["seed"] == 777
    assert t_seed["rollout_config"]["seed"] == 777


def test_real_franka_configs_and_cli_defaults() -> None:
    from robots.rl.envs.real_franka_rpc import convert_rig_yaml_to_rl_config

    single_cfg = yaml.safe_load(
        (REPO_ROOT / "robots/rl/configs/real_franka_single.example.yaml").read_text(
            encoding="utf-8"
        )
    )
    dual_cfg = yaml.safe_load(
        (REPO_ROOT / "robots/rl/configs/real_franka_dual.example.yaml").read_text(
            encoding="utf-8"
        )
    )
    for cfg, expected_turns in ((single_cfg, 100), (dual_cfg, 100)):
        inf = cfg["inference"]
        assert inf["temperature"] == pytest.approx(0.6)
        assert inf["top_p"] == pytest.approx(0.90)
        assert inf["top_k"] == 20
        assert inf["seed"] is None
        assert inf["max_tokens"] == 8192
        assert inf["max_turns"] == expected_turns
        assert inf["context_window"] == 131072
        assert inf["compaction_max_tokens"] == 115000

    rig = {
        "robot": {
            "arms": {
                "left": {"ip": "127.0.0.1", "gripper": {"type": "robotiq"}},
                "right": {"ip": "127.0.0.1", "gripper": {"type": "robotiq"}},
            }
        },
        "cameras": {},
        "perception": {},
    }
    dual_from_rig = convert_rig_yaml_to_rl_config(rig, mode_override="dual")
    assert dual_from_rig["inference"]["max_turns"] == 100
    assert dual_from_rig["inference"]["max_parallel_read_calls"] == 1
    assert dual_from_rig["inference"]["context_window"] == 131072
    assert dual_from_rig["inference"]["compaction_max_tokens"] == 115000
    assert dual_from_rig["inference"]["keep_messages"] == 10
    assert dual_from_rig["inference"]["keep_recent_images"] == 4
    assert dual_from_rig["inference"]["keep_recent_thinking"] == 4
    assert dual_from_rig["inference"]["temperature"] == pytest.approx(0.6)
    assert dual_from_rig["inference"]["top_p"] == pytest.approx(0.90)
    assert dual_from_rig["inference"]["top_k"] == 20
    assert dual_from_rig["inference"]["seed"] is None

    single_from_rig = convert_rig_yaml_to_rl_config(rig, mode_override="single")
    assert single_from_rig["inference"]["max_turns"] == 100
    assert single_from_rig["inference"]["max_parallel_read_calls"] == 1
    assert single_from_rig["inference"]["context_window"] == 131072
    assert single_from_rig["inference"]["compaction_max_tokens"] == 115000
    assert single_from_rig["inference"]["keep_messages"] == 10
    assert single_from_rig["inference"]["keep_recent_images"] == 4
    assert single_from_rig["inference"]["keep_recent_thinking"] == 4
    assert single_from_rig["inference"]["temperature"] == pytest.approx(0.6)
    assert single_from_rig["inference"]["top_p"] == pytest.approx(0.90)
    assert single_from_rig["inference"]["top_k"] == 20

    rrf = _load_module(REPO_ROOT / "tools/rl/run_real_franka.py", "run_real_franka_mod")
    ns = rrf._parse_args(
        [
            "--config",
            "dummy.yaml",
            "--task",
            "test",
            "--top-p",
            "0.92",
            "--top-k",
            "15",
            "--seed",
            "42",
        ]
    )
    assert ns.top_p == pytest.approx(0.92)
    assert ns.top_k == 15
    assert ns.seed == 42


def test_real_franka_episode_alignment_length_compaction_and_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rrf = _load_module(REPO_ROOT / "tools/rl/run_real_franka.py", "run_real_franka_ep")

    def _base_cfg(mode: str = "single") -> dict[str, Any]:
        if mode == "dual":
            cams = {
                "overview": {"raw_key": "base_0_rgb"},
                "left_wrist": {"raw_key": "left_wrist_0_rgb"},
                "right_wrist": {"raw_key": "right_wrist_0_rgb"},
            }
        else:
            cams = {
                "third_person": {"raw_key": "third_person"},
                "wrist": {"raw_key": "wrist_1"},
            }
        cfg: dict[str, Any] = {
            "mode": mode,
            "hardware": {"backend": "rpc"},
            "cameras": cams,
            "safety": {"confirm_before_move": False},
            "inference": {
                "model_url": "http://127.0.0.1:30122/v1",
                "model_name": "Qwen3.8-27B-V2-Stage1-Step80",
            },
        }
        if mode == "dual":
            cfg["t_right_from_left"] = {"xyz": [0.0, 0.575, 0.0], "quat_xyzw": [0, 0, 0, 1]}
        return cfg

    # 1) finish_reason == "length" terminates immediately as response_truncated (no retry)
    #    and defaults match T=0.6, top_p=0.90, top_k=20, seed=None, max_turns=100 (dual)
    calls_seen: list[dict[str, Any]] = []

    def fake_call_vlm_length(client, **kwargs):
        calls_seen.append(kwargs)
        return {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "long thought cut off",
                        "tool_calls": [],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 8192,
                "prompt_tokens_details": {"cached_tokens": 800},
            },
        }

    monkeypatch.setattr(rrf, "_call_vlm", fake_call_vlm_length)
    out_dir_1 = tmp_path / "ep_len"
    outcome = rrf.run_real_episode(
        _base_cfg("dual"),
        task="dual arm test",
        dry_run=True,
        confirm_override=False,
        output_dir=out_dir_1,
    )
    assert len(calls_seen) == 1  # Zero retry on finish_reason == "length"
    assert calls_seen[0]["temperature"] == pytest.approx(0.6)
    assert calls_seen[0]["top_p"] == pytest.approx(0.90)
    assert calls_seen[0]["top_k"] == 20
    assert calls_seen[0]["seed"] is None
    assert outcome["stop_reason"] == "response_truncated"
    assert outcome["turns"] == 1
    assert outcome["usage"] == {
        "prompt_tokens": 1200,
        "completion_tokens": 8192,
        "cached_tokens": 800,
    }
    assert outcome["compaction_count"] == 0
    rc = outcome["rollout_config"]
    assert rc["max_turns"] == 100
    assert rc["max_tokens"] == 8192
    assert rc["sampling"] == {
        "temperature": 0.6,
        "top_p": 0.90,
        "top_k": 20,
        "seed": None,
    }
    assert rc["compaction"] == {
        "strategy": "dynamic",
        "max_messages": None,
        "context_window": 131072,
        "max_tokens": 115000,
        "keep_messages": 10,
        "keep_recent_images": 4,
        "keep_recent_thinking": 4,
        "preserve_opening_images": True,
    }
    saved = json.loads((out_dir_1 / "outcome.json").read_text(encoding="utf-8"))
    assert saved["usage"] == outcome["usage"]
    assert saved["rollout_config"] == rc

    # 2) missing </think> classified as tool_syntax_malformed (not plain_text_early_exit)
    #    with max_output_retries=1 retrying once, then stopping cleanly.
    think_calls = 0

    def fake_call_vlm_missing_think(client, **kwargs):
        nonlocal think_calls
        think_calls += 1
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "<think>unclosed thinking without tool call",
                        "reasoning_content": None,
                        "tool_calls": [],
                    },
                }
            ],
            "usage": {"prompt_tokens": 500, "completion_tokens": 20},
        }

    monkeypatch.setattr(rrf, "_call_vlm", fake_call_vlm_missing_think)
    outcome_mt = rrf.run_real_episode(
        _base_cfg("single"),
        task="missing think test",
        dry_run=True,
        confirm_override=False,
    )
    assert think_calls == 2  # 1 retry allowed (max_output_retries=1)
    assert outcome_mt["stop_reason"] == "tool_syntax_malformed"
    assert outcome_mt["rollout_config"]["max_turns"] == 100

    # 2b) Clean plain-text completion reply stops immediately as planner_completed
    #     with ZERO OOD plain_text_early_exit retry (aligned with harness-v2-rl RL & rollout.py).
    plain_calls = 0

    def fake_call_vlm_plain_done(client, **kwargs):
        nonlocal plain_calls
        plain_calls += 1
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "<think>The cube is resting stably on the plate.</think>Task completed.",
                        "reasoning_content": None,
                        "tool_calls": [],
                    },
                }
            ],
            "usage": {"prompt_tokens": 520, "completion_tokens": 18},
        }

    monkeypatch.setattr(rrf, "_call_vlm", fake_call_vlm_plain_done)
    outcome_pt = rrf.run_real_episode(
        _base_cfg("single"),
        task="plain text completion test",
        dry_run=True,
        confirm_override=False,
    )
    assert plain_calls == 1
    assert outcome_pt["turns"] == 1
    assert outcome_pt["stop_reason"] == "planner_completed"

    # 3) Usage-driven Stage 1 dynamic compaction + Stage 2 overflow guard
    turn_counter = 0

    def fake_call_vlm_compaction(client, **kwargs):
        nonlocal turn_counter
        turn_counter += 1
        # First 6 turns run view_env so history exceeds 10/4/4 retention window, with usage
        # reporting 116,000 prompt_tokens on turn 6 to trigger usage-driven proactive compaction (> 115,000).
        if turn_counter <= 6:
            return {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "reasoning_content": "inspecting scene " * 20,
                            "tool_calls": [
                                {
                                    "id": f"c_{turn_counter}",
                                    "type": "function",
                                    "function": {"name": "view_env", "arguments": "{}"},
                                }
                            ],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 116000 if turn_counter == 6 else 1000,
                    "completion_tokens": 200,
                },
            }
        # Turn 7 stops via finish_reason=length after compaction has fired.
        return {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "done",
                        "tool_calls": [],
                    },
                }
            ],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 100},
        }

    monkeypatch.setattr(rrf, "_call_vlm", fake_call_vlm_compaction)
    outcome_cmp = rrf.run_real_episode(
        _base_cfg("single"),
        task="compaction test",
        dry_run=True,
        confirm_override=False,
        max_turns_override=8,
    )
    assert outcome_cmp["compaction_count"] >= 1
    assert outcome_cmp["usage"]["prompt_tokens"] == 1000 * 5 + 116000 + 5000

    # 4) Stage 2 overflow guard: context_window - prompt_tokens < max_tokens forces compaction,
    #    and terminates as context_length_exceeded if still over budget.
    overflow_calls = 0

    def fake_call_vlm_overflow(client, **kwargs):
        nonlocal overflow_calls
        overflow_calls += 1
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "thought",
                        "tool_calls": [
                            {
                                "id": f"ov_{overflow_calls}",
                                "type": "function",
                                "function": {"name": "view_env", "arguments": "{}"},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 60000, "completion_tokens": 500},
        }

    monkeypatch.setattr(rrf, "_call_vlm", fake_call_vlm_overflow)
    cfg_ov = _base_cfg("single")
    cfg_ov["inference"]["context_window"] = 65536
    cfg_ov["inference"]["max_tokens"] = 8192
    cfg_ov["inference"]["compaction_max_tokens"] = 65000  # Skip Stage 1, isolate Stage 2
    outcome_ov = rrf.run_real_episode(
        cfg_ov,
        task="overflow guard test",
        dry_run=True,
        confirm_override=False,
        max_turns_override=4,
    )
    assert outcome_ov["stop_reason"] == "context_length_exceeded"
    assert overflow_calls == 1


def test_eval_suite_v2_alignment_and_configs() -> None:
    run_eval_mod = _load_module(
        REPO_ROOT / "eval/scripts/run_tier1_eval.py", "run_tier1_eval_mod"
    )
    specs = run_eval_mod.ENV_SPECS
    assert tuple(run_eval_mod.DEFAULT_ENV_ORDER) == (
        "libero",
        "liberopro",
        "metaworld",
        "maniskill",
        "robopaint",
        "robotwin",
        "robolab",
        "robodojo",
        "robouniverse",
    )
    assert specs["libero"]["max_turns"] == 100
    assert specs["liberopro"]["max_turns"] == 100
    assert specs["metaworld"]["max_turns"] == 100
    assert specs["maniskill"]["max_turns"] == 100
    assert specs["robopaint"]["max_turns"] == 100
    assert specs["robotwin"]["max_turns"] == 100
    assert specs["robolab"]["max_turns"] == 100
    assert specs["robodojo"]["max_turns"] == 100
    assert specs["robouniverse"]["max_turns"] == 100
    assert specs["robolab"]["concurrency"] == 16
    assert specs["robodojo"]["concurrency"] == 18
    assert specs["libero"]["pool_group"] == specs["liberopro"]["pool_group"] == "libero"

    # Verify GPU remapping helper preserves strict Isaac/SAM3/RoboPaint isolation
    assert run_eval_mod.parse_gpu_list("0,1,2,4") == (0, 1, 2, 4)
    rp_cfg = yaml.safe_load(
        (REPO_ROOT / "eval/configs/simpool_robopaint.yaml").read_text(encoding="utf-8")
    )
    remapped_rp = run_eval_mod.remap_simpool_config(rp_cfg, (0, 2, 3, 4))
    assert remapped_rp["robopaint_reward"]["gpus"] == [3]
    assert remapped_rp["simulators"]["robopaint"]["gpus"] == [4]
    rl_cfg_raw = yaml.safe_load(
        (REPO_ROOT / "eval/configs/simpool_robolab.yaml").read_text(encoding="utf-8")
    )
    remapped_rl = run_eval_mod.remap_simpool_config(rl_cfg_raw, (0, 1, 2, 4))
    assert remapped_rl["simulators"]["robolab"]["gpus"] == [0, 1, 2]
    assert remapped_rl["sam3"]["gpus"] == [4]

    # Verify all 8 simpool YAML configs load cleanly
    for cfg_name in (
        "simpool_liberopro.yaml",
        "simpool_metaworld.yaml",
        "simpool_maniskill.yaml",
        "simpool_robopaint.yaml",
        "simpool_robotwin.yaml",
        "simpool_robolab.yaml",
        "simpool_robodojo.yaml",
        "simpool_robouniverse.yaml",
    ):
        parsed_cfg = yaml.safe_load(
            (REPO_ROOT / "eval/configs" / cfg_name).read_text(encoding="utf-8")
        )
        assert isinstance(parsed_cfg, dict) and parsed_cfg.get("simulators"), cfg_name

    robolab_cfg = yaml.safe_load(
        (REPO_ROOT / "eval/configs/simpool_robolab.yaml").read_text(encoding="utf-8")
    )
    assert robolab_cfg["simulators"]["robolab"]["workers"] == 30
    assert (
        str(robolab_cfg["simulators"]["robolab"]["env"]["RPENT_EXECUTE_RPC_TIMEOUT_S"])
        == "600"
    )

    ru_cfg = yaml.safe_load(
        (REPO_ROOT / "eval/configs/simpool_robouniverse.yaml").read_text(encoding="utf-8")
    )
    assert int(ru_cfg["simulators"]["robouniverse"]["execute_rpc_timeout_s"]) == 1800
    assert (
        str(ru_cfg["simulators"]["robouniverse"]["env"]["RPENT_EXECUTE_RPC_TIMEOUT_S"])
        == "1800"
    )
    assert (
        str(
            ru_cfg["simulators"]["robouniverse"]["env"][
                "RPENT_ROBOUNIVERSE_GRADING_TIMEOUT_S"
            ]
        )
        == "1800"
    )
    import sys as _sys
    from robots.rl.robouniverse import runtime as ru_runtime

    assert ru_runtime._GRADING_TIMEOUT_S == pytest.approx(1800.0)
    assert "embody_data.harbor.grading_runtime" not in _sys.modules
    with ru_runtime._grading_reply_timeout_override(1800.0):
        hook = _sys.modules.get("embody_data.harbor.grading_runtime")
        assert hook is not None
        assert hook.reply_timeout(300.0) == pytest.approx(1800.0)
        assert hook.reply_timeout(None) == pytest.approx(1800.0)
    assert "embody_data.harbor.grading_runtime" not in _sys.modules

    sgl_script = (REPO_ROOT / "eval/scripts/start_sglang_tp4.sh").read_text(
        encoding="utf-8"
    )
    assert "--disable-fast-image-processor" not in sgl_script
    assert "--attention-backend" in sgl_script
    assert "--mm-attention-backend" in sgl_script

    real_eval_sh = (REPO_ROOT / "tools/rl/real_franka/run_eval.sh").read_text(
        encoding="utf-8"
    )
    assert "MAX_TURNS=40" not in real_eval_sh
    assert "--top-p)" in real_eval_sh
    assert "--top-k)" in real_eval_sh
    assert "--seed)" in real_eval_sh

    real_sgl_sh = (REPO_ROOT / "tools/rl/real_franka/launch_sglang_tp4.sh").read_text(
        encoding="utf-8"
    )
    assert "--dtype bfloat16" in real_sgl_sh
    assert "--enable-cache-report" in real_sgl_sh
    assert "--mamba-full-memory-ratio" in real_sgl_sh
    assert "--mamba-radix-cache-strategy" in real_sgl_sh
    assert "--mamba-scheduler-strategy" in real_sgl_sh
    assert "--cuda-graph-max-bs-decode" in real_sgl_sh
    assert "--disable-fast-image-processor" not in real_sgl_sh

    # Compaction & 128K TTS defaults unified across CompactionConfig, real_franka YAMLs, and run_tier1_eval.py
    import inspect
    from robots.rl.protocol.conversation import CompactionConfig

    default_cmp = CompactionConfig()
    assert (
        default_cmp.keep_messages,
        default_cmp.keep_recent_images,
        default_cmp.keep_recent_thinking,
    ) == (10, 4, 4)

    for yaml_name in (
        "real_franka_single.example.yaml",
        "real_franka_dual.example.yaml",
    ):
        inf_cfg = yaml.safe_load(
            (REPO_ROOT / "robots/rl/configs" / yaml_name).read_text(encoding="utf-8")
        )["inference"]
        assert inf_cfg["context_window"] == 131072
        assert inf_cfg["compaction_max_tokens"] == 115000
        assert inf_cfg["keep_messages"] == 10
        assert inf_cfg["keep_recent_images"] == 4
        assert inf_cfg["keep_recent_thinking"] == 4
        assert inf_cfg["max_parallel_read_calls"] == 1
        assert inf_cfg["preserve_opening_images"] is True

    sig = inspect.signature(run_eval_mod.run_rollout_env)
    assert sig.parameters["context_window"].default == 131072
    assert sig.parameters["compaction_max_tokens"].default == 115000
    assert sig.parameters["keep_messages"].default == 10
    assert sig.parameters["keep_recent_images"].default == 4
    assert sig.parameters["keep_recent_thinking"].default == 4
    assert sig.parameters["temperature"].default == pytest.approx(0.6)
    assert sig.parameters["top_p"].default == pytest.approx(0.90)
    assert sig.parameters["top_k"].default == 20
    assert sig.parameters["max_episode_steps"].default == 25000
    assert sig.parameters["max_parallel_read_calls"].default == 1

    # Single-tool EpisodeConversation must NOT pre-intercept known_mask_ids at protocol level
    # (matching old harness-v2-rl where back_project errors return normally inside <tool_response>).
    from robots.rl.protocol.conversation import EpisodeConversation

    conv_single = EpisodeConversation(
        system_prompt="sys",
        user_message="usr",
        initial_observation_text='{"step": 0, "images": [{"camera": "third_person"}]}',
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "back_project",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "mask_id": {"type": "string"},
                            "camera": {"type": "string"},
                            "step": {"type": "integer"},
                        },
                    },
                },
            }
        ],
        environment="real_franka",
        max_parallel_read_calls=1,
        enforce_seen_views=False,
    )
    conv_single.known_mask_ids["m_0_third_person_1"] = (0, "third_person")
    err_k, err_m, parsed_b, retry_b = conv_single.validate_or_retry_batch(
        [
            {
                "id": "call_0_0",
                "name": "back_project",
                "arguments": '{"mask_id": "m_stale_or_wrong", "camera": "wrist", "step": 0}',
            }
        ]
    )
    assert err_k is None and err_m is None and parsed_b is not None and not retry_b
    assert conv_single.output_retries == 0
    tier1_src = (REPO_ROOT / "eval/scripts/run_tier1_eval.py").read_text(encoding="utf-8")
    assert '"--keep-messages"' in tier1_src
    assert '"--keep-recent-images"' in tier1_src
    assert '"--keep-recent-thinking"' in tier1_src

    # Verify all 9 committed simulation benchmark JSONLs match manifest.json SHA-256 digests and counts
    import hashlib

    bench_dir = REPO_ROOT / "eval/benchmarks/tier1"
    manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["num_benchmarks"] == 9
    assert manifest["total_episodes"] == 2465
    assert manifest["zero_train_overlap_verified"] is True
    expected_counts = {
        "libero": 200,
        "liberopro": 780,
        "robolab": 240,
        "robodojo": 270,
        "robouniverse": 200,
        "robotwin": 250,
        "metaworld": 275,
        "maniskill": 220,
        "robopaint": 30,
    }
    assert set(manifest["benchmarks"].keys()) == set(expected_counts.keys())
    total_lines = 0
    for env_key, info in manifest["benchmarks"].items():
        p = bench_dir / info["file"]
        assert p.is_file(), f"Missing benchmark file for {env_key}: {p}"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"]
        n_lines = sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        assert n_lines == info["count"] == expected_counts[env_key]
        total_lines += n_lines
    assert total_lines == 2465

    # Verify RoboDojo uses strictly held-out layouts 20..24 (zero overlap with 0..19 training layouts)
    assert manifest["benchmarks"]["robodojo"]["layouts"] == [20, 21, 22, 23, 24]
    # Verify MetaWorld uses mt1_seed=1000 for 45 ID tasks + 5 OOD unseen tasks
    assert manifest["benchmarks"]["metaworld"]["id_mt1_seed"] == 1000
    assert manifest["benchmarks"]["metaworld"]["by_split"] == {
        "ml45_id_unseen_seed": 225,
        "ml45_ood_unseen_task": 50,
    }


def test_metaworld_mt1_seed_forwarding_and_summarize_9env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MetaWorldBackend passes mt1_seed cleanly and summarize_eval handles all 9 envs."""
    from robots.rl.envs.registry import MetaWorldBackend

    seen: list[tuple[str, dict[str, Any]]] = []

    class FakeLocalMetaWorldEnv:
        def __init__(self, task_name, index, max_episode_steps=10000, task_language=None, *, render_quality=None, mt1_seed=0):
            seen.append(("init", {"task_name": task_name, "index": index, "mt1_seed": mt1_seed}))

        def reset_episode(self, index, max_episode_steps=10000, task_language=None, *, mt1_seed=0):
            seen.append(("reset", {"index": index, "mt1_seed": mt1_seed}))

        def close(self):
            pass

    import robots.rl.envs.metaworld as mw_mod

    monkeypatch.setattr(mw_mod, "LocalMetaWorldEnv", FakeLocalMetaWorldEnv)
    host = type("Host", (), {"render_quality": "fast"})()
    backend = MetaWorldBackend()
    backend.open_episode(host, {"task_name": "reach-v3", "seed": 2, "mt1_seed": 1000}, 500)
    backend.open_episode(host, {"task_name": "reach-v3", "seed": 3}, 500)
    assert seen == [
        ("init", {"task_name": "reach-v3", "index": 2, "mt1_seed": 1000}),
        ("reset", {"index": 3, "mt1_seed": 0}),
    ]

    # Verify summarize_eval parses RoboPaint continuous reward, MetaWorld splits, ManiSkill arms, and LIBERO split
    sum_mod = _load_module(REPO_ROOT / "eval/scripts/summarize_eval.py", "summarize_eval_9env")
    splitter = sum_mod.TokenSplitter(None)

    # Mock RoboPaint run with 2 episodes (1 pass 0.80, 1 fail 0.30)
    rp_dir = tmp_path / "m1" / "robopaint" / "episodes"
    for idx, (qid, st, rew) in enumerate(
        [
            ("robopaint:robopaint-test-ood-30-v1:stage1_ood_01:seed2026", 1, 0.80),
            ("robopaint:robopaint-test-ood-30-v1:stage2_ood_01:seed2026", 2, 0.30),
        ]
    ):
        ep_d = rp_dir / f"ep_{idx}"
        ep_d.mkdir(parents=True)
        (ep_d / "trajectory.json").write_text(
            json.dumps(
                {
                    "query_id": qid,
                    "environment": "robopaint",
                    "outcome": {
                        "query_id": qid,
                        "environment": "robopaint",
                        "task": {"stage": st},
                        "success": rew >= 0.5,
                        "reward": rew,
                        "turns": 10,
                        "termination_reason": "submit_painting",
                    },
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 500},
                    "full_messages": [],
                }
            ),
            encoding="utf-8",
        )
    rp_sum = sum_mod.summarize_env_run(
        "robopaint",
        tmp_path / "m1" / "robopaint",
        REPO_ROOT / "eval/benchmarks/tier1/robopaint_30.jsonl",
        splitter,
    )
    assert rp_sum["overall"]["completed"] == 2
    assert rp_sum["overall"]["sr_pct"] == pytest.approx(50.0)
    assert rp_sum["overall"]["score_0_100"] == pytest.approx(55.0)
    assert rp_sum["breakdown"]["by_stage"]["stage1"]["score_0_100"] == pytest.approx(80.0)
    assert rp_sum["breakdown"]["by_stage"]["stage2"]["score_0_100"] == pytest.approx(30.0)
