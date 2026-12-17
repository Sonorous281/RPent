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

"""Physical ARX5 Harness contracts against three loopback RPC services."""

import json
import sys
import zlib
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from robots.arx5.camera_server import CameraFacade
from robots.arx5.env_server import Arx5StatusFacade
from robots.arx5.motion import Arx5Motion
from robots.arx5.observation import pose_matrix
from robots.rl.envs.real_arx_config import ArxEvaluation
from robots.rl.envs.real_arx_rpc import ArxStation
from robots.rl.toolkit import RLToolkit
from rpent.utils.rpc.http_rpc import HttpRpcServer
from tools.rl import run_real_arx, run_real_franka

_CONFIGS = Path(run_real_arx.__file__).resolve().parents[2] / "robots/rl/configs"


def _serve(stack, handler):
    server = stack.enter_context(HttpRpcServer(("127.0.0.1", 0), handler))
    Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    stack.callback(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


def _command_pose(env, side, params):
    wrist = pose_matrix(
        {"tcp_xyz_m": params["xyz"], "tcp_quaternion_xyzw": params["quaternion_xyzw"]}
    )
    return env.tcp_pose(side, wrist)


def _toolkit(env, **kwargs):
    name = "real_dual_arx" if len(env.active) == 2 else "real_arx"
    return closing(RLToolkit(environment=name, runtime_kwargs={"env": env, **kwargs}))


@contextmanager
def _episode(config, arm, *, allow_motion=True, **kwargs):
    with (
        closing(ArxStation(config, arm, "task", allow_motion=allow_motion)) as env,
        _toolkit(env, **kwargs) as tk,
    ):
        yield env, tk


@pytest.fixture
def station(tmp_path):
    calls = []
    arms = {}
    poses = {}
    views = {}

    def pixels(shape, dtype):
        return np.frombuffer(zlib.compress(np.ones(shape, dtype).tobytes()), np.uint8)

    cameras = {}
    for name in ("head", "left_wrist", "right_wrist"):
        cameras[name] = {
            "serial": name,
            "size": [64, 48],
            "parent_from_camera": np.eye(4).tolist(),
        }
        views[name] = {
            "serial": name,
            "intrinsics": {"fx": 50, "fy": 50, "cx": 32, "cy": 24},
            "rgb_zlib": pixels((48, 64, 3), "u1"),
            "depth_m_zlib": pixels((48, 64), "<f4"),
        }

    def dispatch(side, method, args, kwargs):
        if side == "cameras":
            assert method == "env.get_observation"
            selected = {name: views[name] for name in kwargs["views"]}
            return {"observation_id": "test", "poses": poses, "views": selected}
        if method == "env.observe":
            return poses[side]
        if method == "env.preview_interpolated_pose":
            assert kwargs["token"] == side
            return {"status": "prepared"}
        calls.append((side, method, kwargs))
        assert kwargs["token"] == side
        return {
            "ok": True,
            "command_sent": True,
            "control": {"ready": True, "token": side},
            "status": "completed",
        }

    ports = {"left": "can1", "right": "can3"}
    with ExitStack() as stack:
        for side, port in ports.items():
            base = np.eye(4)
            base[:3, 3] = [0, 0.3 if side == "left" else -0.3, 0.18]
            arms[side] = {
                "endpoint": _serve(stack, lambda *args, s=side: dispatch(s, *args)),
                "table_from_base": base.tolist(),
            }
            poses[side] = {
                "schema": "rpent.arx5.status.v1",
                "arm": side,
                "arm_type": 0,
                "can_port": port,
                "tcp_frame": f"{side}_sdk_zero",
                "gripper_open_rad": 5,
                "gripper_closed_rad": 0,
                "control": {"ready": True, "token": side},
                "state": {
                    "tcp_xyz_m": [0.2, 0, 0.1],
                    "tcp_quaternion_xyzw": [0, 0, 0, 1],
                    "gripper_position_rad": 2.5,
                },
            }
        config = tmp_path / "eval.yaml"
        settings = yaml.safe_load((_CONFIGS / "real_arx.example.yaml").read_text())
        settings["can_ports"] = ports
        settings["inference"].update(model_name=None, model_url=None)
        config.write_text(yaml.safe_dump(settings))
        (tmp_path / "station.yaml").write_text(
            yaml.safe_dump(
                {
                    "arms": arms,
                    "cameras": cameras,
                    "j6_to_tcp_m": [0.12, 0, 0],
                    "camera_endpoint": _serve(
                        stack, lambda *args: dispatch("cameras", *args)
                    ),
                }
            )
        )
        yield config, calls, views, poses


@pytest.mark.parametrize("arm", ["left", "right", "dual"])
def test_actions_and_frames(station, arm):
    config, calls, _, _ = station
    dual = arm == "dual"
    with _episode(config, arm) as (_, tk):
        obs = tk.initial_observation()
        assert len(obs.images) == (3 if dual else 2)
        state = obs.data["state"]
        if dual:
            state = state["left"]
        np.testing.assert_allclose(state["pose"]["xyz"], [32, 30 if dual else 0, 10])
        assert state["opening"] == 0.5
        target = {"arm": "left"} if dual else {}
        tk.execute_tool(
            "execute_actions",
            {
                "actions": [
                    {
                        "action": "move_to",
                        "xyz": [35, 30 if dual else 0, 10],
                        **target,
                    },
                    {"action": "set_gripper", "opening": 0, **target},
                ]
            },
        )
        assert [c[0] for c in calls] == ["left" if dual else arm] * 2
        np.testing.assert_allclose(calls[0][2]["xyz"], [0.23, 0, 0.1], atol=1e-8)
        np.testing.assert_allclose(calls[0][2]["quaternion_xyzw"], [0, 0, 0, 1])
        assert calls[1][2]["mode"] == "close"
        assert not tk.solved()


def test_pad_center_tracks_measured_opening_in_both_directions(station):
    config, calls, _, poses = station
    settings = yaml.safe_load(config.read_text())
    settings["motion"].update(pad_shift_open_m=0.020, pad_shift_closed_m=0.030)
    config.write_text(yaml.safe_dump(settings))
    with _episode(config, "dual") as (env, tk):
        poses["left"]["state"]["gripper_position_rad"] = 5
        state = tk._primitives.robot_state()
        assert state["left"]["pose"]["xyz"][0] == pytest.approx(0.340)
        assert state["right"]["pose"]["xyz"][0] == pytest.approx(0.345)
        # At half travel the centre is 145 mm from J6. Tilt along the tool axis.
        rpy = [np.pi, 0.3, 0.1]
        target = np.array([0.20, -0.12, -0.08])
        result = tk._primitives.move_to(target.tolist(), rpy, arm="right")
        assert result.data["status"] == "ok" and len(calls) == 1
        params = calls[0][2]
        rotation = Rotation.from_euler("xyz", rpy).as_matrix()
        np.testing.assert_allclose(
            params["xyz"], target + [0, 0.30, 0] - rotation[:, 2] * 0.145, atol=1e-9
        )
        feedback = {
            "tcp_xyz_m": params["xyz"],
            "tcp_quaternion_xyzw": params["quaternion_xyzw"],
            "gripper_position_rad": 0,
        }
        error = env.pose_error(poses["right"], feedback, params)
        assert error.j6_m == pytest.approx(0)
        assert error.tcp_m == pytest.approx(0.005)
        measured, _ = tk._primitives._pose("right", poses["right"], feedback)
        np.testing.assert_allclose(
            env.coordinates.points(measured), target + rotation[:, 2] * 0.005, atol=1e-9
        )


def test_pad_shift_preserves_physical_fingertips(station):
    config, _, _, _ = station
    settings = yaml.safe_load(config.read_text())
    settings["motion"]["open_fingers"] = {
        "half_width_m": 0.055,
        "half_depth_m": 0.022,
        "extension_m": 0.040,
        "table_clearance_m": 0.008,
    }
    settings["motion"]["pad_shift_open_m"] = 0.030
    config.write_text(yaml.safe_dump(settings))
    with closing(ArxStation(config, "right")) as env:
        np.testing.assert_allclose(env.pad_offset(0.4), [0.15, 0, 0])
        for pitch in (0.0, 0.35):
            tool = Rotation.from_euler("xyz", [np.pi, pitch, 0]).as_matrix()
            floor = env.fingertip_floor(tool)
            cmd = env.wrist_pose(
                "right", np.array([0.2, -0.15, floor]), tool, open_jaws=True
            )
            tips = np.asarray(cmd["fingertip_path"]["tips_j6"])
            np.testing.assert_allclose(tips[:, 0], 0.160)
            base_tips = (
                Rotation.from_quat(cmd["quaternion_xyzw"]).apply(tips) + cmd["xyz"]
            )
            assert base_tips[:, 2].min() + 0.18 == pytest.approx(0.008)
    settings["motion"]["pad_shift_open_m"] = 0.040
    config.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="behind the fingertip"):
        ArxEvaluation.load(config)


@pytest.mark.parametrize(
    ("answer", "accepted"),
    [("", True), ("Y", True), ("yes", True), ("n", False), ("s", False)],
)
def test_confirm_command(monkeypatch, answer, accepted):
    monkeypatch.setattr("builtins.input", lambda _: answer)
    assert run_real_arx._confirm("right move_interpolated_pose") is accepted


@pytest.mark.parametrize("arm", ["right", "dual"])
def test_locked_arm_stops_before_initial_capture(station, monkeypatch, arm):
    config, calls, _, poses = station
    poses["right"]["control"] = {"ready": False, "token": None}
    with closing(ArxStation(config, arm, "test", allow_motion=True)) as env:
        monkeypatch.setattr(
            env.snapshots, "capture", lambda **kw: pytest.fail("unexpected capture")
        )
        with pytest.raises(RuntimeError, match="right motion service not ready"):
            env.capture()
    with closing(ArxStation(config, "right", "test")) as env:
        assert "third_person" in env.capture()
    with closing(ArxStation(config, "left", "test", allow_motion=True)) as env:
        assert "third_person" in env.capture()
    assert not calls


@pytest.mark.parametrize(
    "limits", [{"threshold_multiplier": 3}, {"record_pose_only": True}]
)
def test_incompatible_motion_service_is_read_only(station, limits):
    config, calls, _, poses = station
    poses["right"]["motion_limits"] = limits
    with closing(ArxStation(config, "right", "test")) as env:
        assert "third_person" in env.capture()
    with closing(ArxStation(config, "right", "test", allow_motion=True)) as env:
        with pytest.raises(RuntimeError, match="baseline thresholds"):
            env.capture()
        with pytest.raises(PermissionError):
            env.command("right", poses["right"], "set_gripper", mode="close")
        assert not env.allow_motion
    assert not calls


@pytest.mark.parametrize(
    "endpoint",
    ["http://127.0.0.1:65536", "http://example.com:8000", "shared", "missing"],
)
def test_invalid_camera_service_rejected_offline(station, endpoint):
    config, calls, _, _ = station
    path = config.parent / "station.yaml"
    data = yaml.safe_load(path.read_text())
    if endpoint == "missing":
        del data["camera_endpoint"]
    else:
        data["camera_endpoint"] = (
            data["arms"]["right"]["endpoint"] if endpoint == "shared" else endpoint
        )
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError):
        run_real_arx.main(["--config", str(config), "--check"])
    assert not calls


def test_check_and_capture(station, tmp_path):
    config, calls, views, _ = station
    args = ["--config", str(config)]
    run_real_arx.main([*args, "--check"])
    run_real_arx.main([*args, "--output-dir", str(tmp_path / "obs")])
    assert (tmp_path / "obs/observation.json").is_file()
    check = json.loads((tmp_path / "obs/station_check.json").read_text())
    assert check["spacing_m"] == pytest.approx(0.6)
    assert check["mounts_general_m"]["right"] == [0, 0, 0]
    assert max(check["max_roundtrip_error_m"].values()) < 1e-10
    meta = json.loads(
        (tmp_path / "obs/third_person_calibration.json/00.json").read_text()
    )
    assert meta["depth_valid_ratio"] == 1.0
    assert meta["capture_attempts"] == 1
    views["head"]["serial"] = "unexpected"
    with closing(ArxStation(config, "left", "test")) as env:
        with pytest.raises(ValueError, match="serial"):
            env.capture()
        with pytest.raises(PermissionError):
            env.command("left", {}, "set_gripper", mode="open")
    assert not calls


def test_arx_template_matches_v2_defaults():
    settings = ArxEvaluation.load(_CONFIGS / "real_arx.example.yaml")
    assert settings.inference.thinking is True
    for arm in ("single", "dual"):
        example = _CONFIGS / f"real_franka_{arm}.example.yaml"
        shared = yaml.safe_load(example.read_text())["inference"]
        for key in (
            "temperature",
            "top_p",
            "top_k",
            "seed",
            "max_tokens",
            "context_window",
            "compaction_max_tokens",
            "keep_messages",
            "keep_recent_images",
            "keep_recent_thinking",
            "preserve_opening_images",
            "max_actions_per_call",
            "max_parallel_read_calls",
            "max_output_retries",
        ):
            assert getattr(settings.inference, key) == shared[key]


@pytest.fixture
def inference_calls(monkeypatch):
    requests, endpoints = [], []

    def response(client, **kwargs):
        requests.append(kwargs)
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": ""},
                    "finish_reason": "length",
                }
            ]
        }

    monkeypatch.setattr(run_real_franka, "_call_vlm", response)
    monkeypatch.setattr(run_real_arx, "_build_sam3_client", endpoints.append)
    return requests, endpoints


def test_standalone_trial_and_effective_settings(station, tmp_path, inference_calls):
    config, calls, _, _ = station
    profile = yaml.safe_load(config.read_text())
    profile.update(arm="dual", task="batch task", station="../station.yaml")
    profile["inference"].update(
        model_name="batch",
        model_url="http://127.0.0.1:8001/v1",
        sam3_endpoint="http://127.0.0.1:40000",
        temperature=0.7,
        max_tokens=2048,
    )
    profile["perception"]["segment_min_score"] = 0.4
    profile["motion"]["hover_clearances_m"] = [0.09, 0.06]
    profile["depth_range_m"]["head"] = [0.1, 1.5]
    batch = tmp_path / "batches" / "trial.yaml"
    batch.parent.mkdir()
    batch.write_text(yaml.safe_dump(profile))
    before = batch.read_bytes()
    # There is no implicit overlay from a nearby eval.yaml.
    config.write_text("invalid: true")
    requests, _ = inference_calls
    output = tmp_path / "episode"
    run_real_arx.main(
        [
            "--config",
            str(batch),
            "--task",
            "CLI task",
            "--output-dir",
            str(output),
            "--observe-only",
        ]
    )
    assert requests[0]["model_name"] == "batch"
    assert requests[0]["model_url"] == "http://127.0.0.1:8001/v1"
    assert requests[0]["max_tokens"] == 2048
    record = json.loads((output / "experiment.json").read_text())
    assert record["batch"] == "trial" and record["task"] == "CLI task"
    assert record["mode"] == "observe_only"
    assert record["arm"] == "dual" and record["inference"]["max_turns"] == 100
    assert record["inference"]["sam3_endpoint"] == "http://127.0.0.1:40000"
    assert (
        record["inference"]["temperature"] == 0.7
        and record["inference"]["seed"] is None
    )
    assert record["motion"]["hover_clearances_m"] == [0.09, 0.06]
    assert record["perception"]["segment_min_score"] == 0.4
    assert record["depth_range_m"]["head"] == [0.1, 1.5]
    assert record["depth_range_m"]["left_wrist"] == [0.05, 5.0]
    assert "station" not in record and len(record["station_sha256"]) == 64
    assert before == batch.read_bytes()
    assert not calls


@pytest.mark.parametrize(
    "override",
    [
        {"station": False},
        {"can_ports": {"left": 12}},
        {"jaw_axis_j6": [1, 0]},
        {"no_confirm": True},
        {"allow_motion": True},
        {"inference": {"thinking": "false"}},
        {"inference": {"topk": 4}},
        {"inference": {"model_url": "http://127.0.0.1:8001/v1"}},
        {"inference": {"model_url": "http://127.0.0.1:8001/v1", "model_name": "  "}},
        {
            "inference": {
                "model_url": "http://example.org/v1",
                "model_name": "custom-vlm",
            }
        },
        {"inference": {"sam3_endpoint": "http://example.org"}},
        {"perception": {"warmup_min_ratio": 0.9}},
        {"motion": {"hover_clearances_m": [0.05, 0.08]}},
        {"motion": {"transport_tilts_deg": [8, 5]}},
        {"motion": {"transport_tilts_deg": [5, 13]}},
        {"motion": {"tcp_recheck_m": 0.0081}},
        {"motion": {"open_fingers": {"extension_m": 0.04}}},
        {"motion": {"placement_xy_tolerance_m": 15}},
    ],
)
def test_invalid_profile_rejected_before_capture(station, tmp_path, override):
    config, calls, _, _ = station
    profile = yaml.safe_load(config.read_text())
    for key, value in override.items():
        if isinstance(value, dict):
            profile[key].update(value)
        else:
            profile[key] = value
    config.write_text(yaml.safe_dump(profile))
    output = tmp_path / "episode"
    with pytest.raises(SystemExit) as exc:
        run_real_arx.main(["--config", str(config), "--output-dir", str(output)])
    assert exc.value.code == 2 and not output.exists() and not calls


def test_capture_only_with_configured_model(station, tmp_path, monkeypatch):
    config, calls, _, _ = station
    profile = yaml.safe_load(config.read_text())
    profile["inference"].update(
        model_name="served", model_url="http://127.0.0.1:8000/v1"
    )
    config.write_text(yaml.safe_dump(profile))
    monkeypatch.setattr(
        run_real_arx,
        "_build_sam3_client",
        lambda url: pytest.fail("unexpected SAM3 call"),
    )
    monkeypatch.setattr(
        run_real_franka,
        "_call_vlm",
        lambda *a, **kw: pytest.fail("unexpected model call"),
    )
    out = tmp_path / "capture"
    args = ["--config", str(config), "--capture-only", "--output-dir", str(out)]
    for flag in ("--confirm", "--no-confirm"):
        with pytest.raises(SystemExit):
            run_real_arx.main([*args, flag])
    run_real_arx.main(args)
    assert (out / "observation.json").is_file()
    assert (
        json.loads((out / "experiment.json").read_text())["inference"]["model_url"]
        is None
    )
    assert not calls


@pytest.mark.parametrize("override", [False, True])
def test_served_model_from_yaml_or_cli(station, tmp_path, inference_calls, override):
    config, calls, _, _ = station
    cfg = yaml.safe_load(config.read_text())
    cfg["inference"].update(
        {
            "model_name": "station-vlm",
            "model_url": "http://127.0.0.1:8000/v1",
            "sam3_endpoint": "http://127.0.0.1:9000",
            "max_tokens": 4096,
        }
    )
    config.write_text(yaml.safe_dump(cfg))
    output = tmp_path / "episode"
    args = ["--config", str(config), "--observe-only", "--output-dir", str(output)]
    if override:
        args.extend(
            [
                "--model",
                "base",
                "--model-name",
                "custom-vlm",
                "--max-turns",
                "12",
                "--max-response-tokens",
                "3072",
                "--max-parallel-read-calls",
                "2",
                "--temperature",
                "0.5",
                "--top-p",
                "0.8",
                "--top-k",
                "12",
                "--seed",
                "0",
                "--model-url",
                "http://127.0.0.1:8001/v1",
                "--sam3-endpoint",
                "http://127.0.0.1:9001",
            ]
        )
    requests, endpoints = inference_calls
    run_real_arx.main(args)
    expected = "custom-vlm" if override else "station-vlm"
    assert endpoints == [
        "http://127.0.0.1:9001" if override else "http://127.0.0.1:9000"
    ]
    assert requests[0]["model_name"] == expected
    assert requests[0]["model_url"] == (
        "http://127.0.0.1:8001/v1" if override else "http://127.0.0.1:8000/v1"
    )
    assert requests[0]["max_tokens"] == (3072 if override else 4096)
    if override:
        effective = json.loads((output / "experiment.json").read_text())["inference"]
        assert (
            effective["max_turns"] == 12 and effective["max_parallel_read_calls"] == 2
        )
        assert effective["temperature"] == 0.5 and effective["seed"] == 0
        assert effective["top_p"] == 0.8 and effective["top_k"] == 12
    assert json.loads((output / "outcome.json").read_text())["model_name"] == expected
    assert not calls


@pytest.mark.parametrize(
    ("arm", "model", "turns"),
    [("right", "v2-s80", 100), ("dual", "base", 100), ("dual", "rua-r1-step140", 100)],
)
@pytest.mark.parametrize("confirm", [False, True])
def test_v2_episode_and_operator_verdict(
    station, tmp_path, monkeypatch, arm, model, turns, confirm
):
    config, calls, _, _ = station

    def response(client, **kwargs):
        assert kwargs["max_tokens"] == 8192 and not kwargs["parallel_tool_calls"]
        call = {
            "id": "c1",
            "type": "function",
            "function": {
                "name": "execute_actions",
                "arguments": json.dumps(
                    {
                        "actions": [
                            {
                                "action": "set_gripper",
                                "opening": 1,
                                **({"arm": "left"} if arm == "dual" else {}),
                            }
                        ]
                    }
                ),
            },
        }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [call],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }

    if confirm:
        answers = iter(["", "s"])
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
    monkeypatch.setattr(run_real_franka, "_call_vlm", response)
    run_real_arx.main(
        [
            "--config",
            str(config),
            "--arm",
            arm,
            "--model",
            model,
            "--model-url",
            "http://127.0.0.1:8001/v1",
            "--confirm" if confirm else "--observe-only",
            "--output-dir",
            str(tmp_path / "run"),
        ]
    )
    outcome = json.loads((tmp_path / "run/outcome.json").read_text())
    assert (tmp_path / "run/conversation.json").is_file()
    aliases = yaml.safe_load(config.read_text())["model_aliases"]
    assert outcome["model_name"] == aliases.get(model, model)
    rollout = outcome["rollout_config"]
    assert rollout["max_turns"] == turns
    assert rollout["max_actions_per_call"] == 4
    assert rollout["max_parallel_read_calls"] == 1
    assert rollout["max_output_retries"] == 1
    assert rollout["thinking"] is True
    assert rollout["max_tokens"] == 8192
    assert rollout["compaction"] == {
        "strategy": "dynamic",
        "max_messages": None,
        "context_window": 131072,
        "max_tokens": 115000,
        "keep_messages": 10,
        "keep_recent_images": 4,
        "keep_recent_thinking": 4,
        "preserve_opening_images": True,
    }
    assert rollout["sampling"] == {
        "temperature": 0.6,
        "top_p": 0.90,
        "top_k": 20,
        "seed": None,
    }
    if confirm:
        assert outcome["stop_reason"] == "operator_success"
        assert outcome["success"] and outcome["env_steps"] == 1
        assert [c[0] for c in calls] == ["left" if arm == "dual" else arm]
    else:
        assert outcome["stop_reason"] == "observe_only_before_action"
        assert not outcome["success"] and not calls


def test_uncertain_dispatch_is_never_replayed(station, monkeypatch):
    config, _, _, _ = station
    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        reading = env.observe("right")
        attempted = []

        def timeout(method, **kwargs):
            attempted.append(method)
            raise TimeoutError

        monkeypatch.setattr(env.clients["right"].rpc, "call", timeout)
        result = env.command("right", reading, "set_gripper", mode="close")
        assert result["status"] == "execution_unknown" and not result["ok"]
        with pytest.raises(PermissionError):
            env.command("right", reading, "set_gripper", mode="close")
        assert attempted == ["env.set_gripper", "env.cancel"]


def test_stationary_contact_is_partial(station, monkeypatch):
    config, _, _, poses = station
    with _episode(config, "right") as (env, tk):
        control = {"ready": False, "token": None}

        def state(t):
            return dict(
                poses["right"]["state"],
                observed_at_s=t,
                gripper_position_rad=1,
                joint_velocities_rad_s=[0] * 6,
            )

        replies = iter(
            [
                poses["right"],
                {
                    "status": "not_reached",
                    "command_sent": True,
                    "control": control,
                    "feedback": state(1),
                },
                dict(poses["right"], control=control, state=state(2)),
                poses["right"]["control"],
                dict(poses["right"], state=state(3)),
            ]
        )
        monkeypatch.setattr(
            env.clients["right"].rpc, "call", lambda *a, **kw: next(replies)
        )
        result = tk._primitives.set_gripper(0)
        assert result.data["reason"] == "opening_differs"
        assert env.allow_motion and not tk.solved()


@pytest.mark.parametrize(
    "case",
    [
        "repeat",
        "slip",
        "stale",
        "token",
        "moving",
        "unverified",
        "closed",
        "open",
        "miss",
        "short_descent",
    ],
)
def test_contact_and_partial_batch_recovery(station, monkeypatch, case):
    config, _, _, poses = station
    reading = poses["right"]
    if case in {"open", "short_descent"}:
        reading["motion_limits"] = {
            "per_command_recheck": True,
            "partial_recheck": True,
            "hold_on_stall": True,
        }
    reading["state"].update(
        observed_at_s=0,
        joint_velocities_rad_s=[0.0] * 6,
        gripper_position_rad=2.935 if case in {"open", "unverified"} else 5.0,
    )
    emitted = []
    clock = 0
    rearmed = False
    repeat = False
    checks = 0

    def observe():
        nonlocal clock, checks
        clock += 1
        if repeat and len(emitted) == 1:
            checks += 1
            if checks == 2:
                if case == "stale":
                    clock -= 1
                if case == "token":
                    reading["control"] = {"ready": True, "token": "external"}
                if case == "moving":
                    reading["state"]["joint_velocities_rad_s"] = [0.2] * 6
                if case == "slip":
                    reading["state"]["gripper_position_rad"] = 2.3
        return dict(reading, state=dict(reading["state"], observed_at_s=clock))

    def rpc(method, **kw):
        nonlocal rearmed
        if method == "env.observe":
            return observe()
        if method == "env.acknowledge_unsettled":
            assert not rearmed
            rearmed = True
            reading["control"] = {"ready": True, "token": "ack"}
            return reading["control"]
        params = kw["kwargs"]
        if method == "env.preview_interpolated_pose":
            return {"status": "prepared"}
        emitted.append(method)
        if method == "env.move_interpolated_pose":
            if case == "short_descent":
                assert params["early_recheck"] == "hold"
                reading["state"]["tcp_xyz_m"] = (
                    np.asarray(params["xyz"]) + [0.0005, 0.0011, 0.0122]
                ).tolist()
            elif case != "miss" or len(emitted) > 1:
                return {
                    "ok": True,
                    "command_sent": True,
                    "status": "completed",
                    "control": reading["control"],
                    "feedback": observe()["state"],
                }
            else:
                reading["state"]["tcp_xyz_m"] = (
                    np.asarray(params["xyz"]) + [0.006, 0, 0]
                ).tolist()
        else:
            assert method == "env.set_gripper"
            if case == "open":
                assert params["early_recheck"] is True
            if case == "short_descent" and params["mode"] == "open":
                reading["state"]["gripper_position_rad"] = 5.0
                return {
                    "ok": True,
                    "status": "completed",
                    "command_sent": True,
                    "control": reading["control"],
                    "feedback": observe()["state"],
                }
            reading["state"]["gripper_position_rad"] = {
                "open": 5.0,
                "unverified": 2.875,
                "closed": 0.05,
            }.get(case, 2.935)
        reading["control"] = {"ready": False, "token": None}
        return {
            "ok": False,
            "status": "not_reached",
            "command_sent": True,
            "control": reading["control"],
            "feedback": observe()["state"],
        }

    with _episode(config, "right") as (env, tk):
        monkeypatch.setattr(env.clients["right"].rpc, "call", rpc)
        tk.initial_observation()
        close = {"action": "set_gripper", "opening": 0}
        lift = {"action": "move_to", "xyz": [32, 0, 15]}

        def batch(*actions):
            return tk.execute_tool("execute_actions", {"actions": list(actions)}).data

        if case == "miss":
            out = batch(lift, close)
            assert out["stop_reason"] == "max_steps" and out["executed_count"] == 1
            assert not tk._primitives.ended and env.allow_motion
            assert batch(lift)["results"][0]["status"] == "ok"
            assert emitted == ["env.move_interpolated_pose"] * 2
            return
        if case == "closed":
            out = batch(close, lift)
            assert out["executed_count"] == 2 and not out["stop_reason"]
            first = out["results"][0]
            assert first["status"] == "ok" and first["opening"] == 0.01
            assert first["grasp_status"] == "closed_unconfirmed"
            assert "locate the target again" in first["reason"]
            assert not env.has_contact("right", reading)
            return
        if case in {"open", "unverified"}:
            out = batch(dict(close, opening=int(case == "open")), lift)
            assert env.allow_motion and not tk._primitives.ended
            if case == "open":
                assert out["executed_count"] == 2 and not out["stop_reason"]
            else:
                assert (
                    out["stop_reason"] == "gripper_timeout"
                    and out["executed_count"] == 1
                )
                assert not env.has_contact("right", reading)
            return
        first = batch(close)["results"][0]
        assert first["status"] == "partial" and first["reason"] == "opening_differs"
        assert (
            first["opening"] == 0.587 and first["grasp_status"] == "stationary_contact"
        )
        if case == "short_descent":
            rearmed = False
            release = dict(close, opening=1)
            out = batch(dict(lift, xyz=[32, 0, -9.1]), release)
            assert (
                out["stop_reason"].startswith("blocked") and out["executed_count"] == 1
            )
            assert "Do not push farther" in out["results"][0]["reason"]
            assert "unconfirmed" in out["results"][0]["reason"]
            assert out["results"][0]["position_error_cm"] > 1.2
            assert not tk._primitives.ended and env.allow_motion
            for z in (-9.1, -9.5, -10):
                retry = batch(dict(lift, xyz=[32, 0, z]), release)
                assert (
                    retry["stop_reason"] == "blocked" and retry["executed_count"] == 1
                )
                assert "No motion sent" in retry["results"][0]["reason"]
                assert tk._primitives.env_steps == 2
            assert emitted == ["env.set_gripper", "env.move_interpolated_pose"]
            assert env.has_contact("right", reading)
            assert batch(release)["results"][0]["status"] == "ok"
            assert emitted[-1] == "env.set_gripper"
            return
        repeat = True
        reading["state"]["gripper_position_rad"] = 2.875
        out = batch(close, lift)
        assert env.allow_motion and not tk._primitives.ended
        if case == "repeat":
            assert out["results"][0]["reason"] == "opening_differs"
            assert out["results"][0]["opening"] == 0.575
            assert out["executed_count"] == 2 and out["stop_reason"] is None
            assert tk._primitives.env_steps == 2
            assert emitted == ["env.set_gripper", "env.move_interpolated_pose"]
            assert env.has_contact("right", reading)
        else:
            assert out["stop_reason"] == "contact_changed"
            assert emitted == ["env.set_gripper"]


@pytest.mark.parametrize("arm", ["right", "dual"])
@pytest.mark.parametrize(
    ("base_depth", "expected_x_cm"), [(0.03, -0.39), (0.008, -0.192)]
)
def test_tabletop_center_keeps_low_plate_and_corrects_tall_object(
    station, arm, base_depth, expected_x_cm
):
    config, calls, views, _ = station
    depth = np.zeros((48, 64), dtype="<f4")
    # This synthetic camera sits at table height, only 8 mm from the lowest points.
    settings = yaml.safe_load(config.read_text())
    settings["depth_range_m"] = {"head": [0.005, 5.0]}
    config.write_text(yaml.safe_dump(settings))
    # Tall case: X spans -1.26 to 0.48 cm at P5/P95. The visible median
    # is -0.60 cm and the upper surface alone is centred at 0 cm.
    depth[20:29, 10:26] = base_depth
    depth[20:29, 27:38] = base_depth + 0.03
    views["head"]["depth_m_zlib"] = np.frombuffer(zlib.compress(depth.tobytes()), "u1")
    dual = arm == "dual"
    with _episode(config, arm, allow_motion=False) as (_, tk):
        tk.initial_observation()
        result = tk.execute_tool(
            "back_project",
            {
                "camera": "overview" if dual else "third_person",
                "step": 0,
                "box": [0, 0, 48, 64],
            },
        )
        np.testing.assert_allclose(
            result.data["world_xyz"],
            [expected_x_cm, 0 if dual else 30, 100 * base_depth - 18],
            atol=0.01,
        )
    assert not calls


@pytest.mark.parametrize("background", [0, 600, 1000, 3000])
def test_sloped_mask_uses_full_xy_extent_and_median_z(station, background):
    from robots.rl.envs.real_arx import RealArxRLPrimitives

    config, calls, _, _ = station
    # A 10 cm slope rises 4 cm along X. Its high edge is far from its centre.
    x, y = np.mgrid[-0.05:0.05:101j, -0.04:0.04:81j]
    samples = np.stack([x, y, 0.10 + 0.4 * x], axis=-1).reshape(-1, 3)
    if background:
        # Vary contamination across both the P5/P95 and P10/P90 cutoffs.
        samples = np.vstack([samples, np.tile([0.22, 0, 0], (background, 1))])
    with closing(ArxStation(config, "right", "task")) as env:
        prim = RealArxRLPrimitives(env=env, check_cancelled=lambda: None)
        _, center = prim._mask_surface_sample(samples, {})
        np.testing.assert_allclose(
            center, [0, 0.30, np.median(samples[:, 2]) - 0.18], atol=1e-6
        )
    assert not calls


def test_wrist_pose_uses_measured_j6_without_tcp_offset(station):
    config, calls, _, poses = station
    with closing(ArxStation(config, "right", "task")) as env:
        frames = env.capture()
        np.testing.assert_allclose(
            np.array(frames["wrist"][2]["extrinsic_cam2world"])[:3, 3],
            [0.2, -0.3, 0.28],
        )
        np.testing.assert_allclose(
            frames["third_person"][2]["extrinsic_cam2world"], np.eye(4)
        )
        poses["right"]["can_port"] = "can1"
        with pytest.raises(ValueError, match="controller"):
            env.capture()
    assert not calls


def test_refused_confirmation_stops_whole_batch(station):
    config, calls, _, _ = station
    with _episode(config, "right", confirm_move_fn=lambda command: False) as (_, tk):
        tk.execute_tool(
            "execute_actions",
            {
                "actions": [
                    {"action": "set_gripper", "opening": 1},
                    {"action": "move_to", "xyz": [30, 0, 10]},
                ]
            },
        )
        assert tk._primitives.ended and not tk.solved()
    assert not calls


def test_official_motion_over_http(station, monkeypatch):
    """Exercise the real facade, controller and token lifecycle without an SDK."""
    config, calls, views, poses = station
    state = SimpleNamespace(
        tcp_pose=np.array([0.2, 0, 0.1, 0, 0, 0, 1]),
        arm_joint_position=np.zeros(6),
        arm_joint_velocity=np.zeros(6),
        gripper_position=2.5,
    )

    def command_gripper(values):
        calls.append(float(values[0]))
        state.gripper_position = calls[-1]

    arm = SimpleNamespace(
        can_port="can3",
        arm_type=0,
        gripper_open=5.0,
        gripper_closed=0.0,
        get_state=lambda: state,
        command_gripper=command_gripper,
    )
    monkeypatch.setitem(
        sys.modules, "pyrealsense2", SimpleNamespace(stream=SimpleNamespace(color=1))
    )
    intr = SimpleNamespace(fx=50, fy=50, ppx=32, ppy=24, model="none", coeffs=[0] * 5)
    profile = SimpleNamespace(
        get_stream=lambda _: SimpleNamespace(
            as_video_stream_profile=lambda: SimpleNamespace(get_intrinsics=lambda: intr)
        )
    )
    count = iter(range(1, 100))

    def next_frame(**kwargs):
        i = next(count)
        frame = np.full((48, 64, 3), [1, 2, 3], dtype=np.uint8)
        frame[-1, -1, 0] = i
        return {"frame": frame, "depth": np.full((48, 64), 1 + i * 0.001)}

    cameras = {
        name: SimpleNamespace(
            camera_info=SimpleNamespace(serial_number=name, fps=30),
            profile=profile,
            get_observation=next_frame,
        )
        for name in views
    }

    facade = Arx5StatusFacade(arm, "right", motion=Arx5Motion(arm, None))
    with ExitStack() as stack:
        path = config.parent / "station.yaml"
        cfg = yaml.safe_load(path.read_text())
        cfg["arms"]["right"]["endpoint"] = _serve(stack, facade._dispatch)
        camera = CameraFacade(
            cameras,
            {"left": SimpleNamespace(observe=lambda: poses["left"]), "right": facade},
        )
        cfg["camera_endpoint"] = _serve(stack, camera._dispatch)
        path.write_text(yaml.safe_dump(cfg))
        env = stack.enter_context(
            closing(ArxStation(config, "right", "test", allow_motion=True))
        )
        tk = stack.enter_context(_toolkit(env))
        before = env.observe("right")
        result = tk._primitives.move_to(xyz=[0.32, 0, 0.10])
        assert result.data["status"] == "ok"
        result = tk._primitives.set_gripper(0)
        assert result.data["status"] == "ok" and calls == [0.0]
        assert result.data["grasp_status"] == "closed_unconfirmed"
        assert before["control"]["token"] != env.observe("right")["control"]["token"]
        assert tk._primitives.robot_state()["opening"] == 0
        assert env.capture()["wrist"][0][0, 0].tolist() == [3, 2, 1]


def test_ik_midpoint_stops_before_grasp(station, monkeypatch):
    config, calls, _, _ = station
    with _episode(config, "right") as (env, tk):

        def midpoint(method, before, **kwargs):
            calls.append(method)
            return {
                "ok": True,
                "status": "completed_ik_half_step",
                "goal_reached": False,
                "control": before["control"],
                "command_sent": True,
            }

        monkeypatch.setattr(env.clients["right"], "command", midpoint)
        result = tk.execute_tool(
            "execute_actions",
            {
                "actions": [
                    {"action": "move_to", "xyz": [35, 0, 10]},
                    {"action": "set_gripper", "opening": 0},
                ]
            },
        )
        assert calls == ["move_interpolated_pose"]
        assert result.data["executed_count"] == 1


@pytest.mark.parametrize(
    ("first", "second", "opening", "explicit", "symmetry", "sent"),
    [
        ("prepared", None, 5, True, True, True),
        ("ik_rejected", "prepared", 5, True, True, True),
        ("ik_rejected", "ik_rejected", 5, True, True, False),
        ("ik_rejected", None, 0, True, True, False),
        ("ik_rejected", None, 2.5, True, True, False),
        ("ik_rejected", None, 5, False, True, False),
        ("ik_rejected", None, 5, True, False, False),
        ("joint_limit", None, 5, True, True, False),
    ],
)
def test_preview_before_confirmation(
    station, monkeypatch, first, second, opening, explicit, symmetry, sent
):

    config, calls, _, poses = station
    poses["right"]["state"]["gripper_position_rad"] = opening
    previews = []
    prompts = []
    if not symmetry:
        settings = yaml.safe_load(config.read_text())
        settings["parallel_jaw_symmetry"] = False
        config.write_text(yaml.safe_dump(settings))
    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        assert env.parallel_jaw_symmetry is symmetry
        client = env.clients["right"]
        original = client.call

        def call(name, **params):
            if name != "preview_interpolated_pose":
                return original(name, **params)
            assert not prompts and not calls
            assert params["token"] == "right"
            previews.append(params)
            status = first if len(previews) == 1 else second
            return {"status": status, "failed_segment": 2}

        monkeypatch.setattr(client, "call", call)
        with _toolkit(
            env, confirm_move_fn=lambda text: prompts.append(text) is None
        ) as tk:
            result = tk._primitives.move_to(
                xyz=[0.187, 0.28, -0.05],
                orientation_rpy=[3.1416, 0, 0] if explicit else None,
            )
            assert tk._primitives.env_steps == int(sent)
            assert len(previews) == (2 if second else 1)
            assert len(calls) == len(prompts) == int(sent)
            if not sent:
                assert result.data["error"] == (second or first)
                assert "segment 2" in result.data["reason"]
                return
            assert result.data["status"] == "ok"
            assert calls[0][1] == "env.move_interpolated_pose"
            cmd = calls[0][2]
            assert cmd == previews[-1] and "tool_offset" not in cmd
            if second:
                assert "180 degrees" in prompts[0]
                assert result.data["reason"] == "parallel_jaw_flip"
                rotations = [
                    Rotation.from_quat(v["quaternion_xyzw"]).as_matrix()
                    for v in previews
                ]
                for candidate, rotation in zip(previews, rotations, strict=True):
                    np.testing.assert_allclose(
                        candidate["xyz"] + rotation @ env.offset,
                        [0.187, 0.28, -0.05],
                        atol=1e-10,
                    )
                np.testing.assert_allclose(
                    rotations[1] @ env.axes,
                    rotations[0] @ env.axes @ np.diag([-1, -1, 1]),
                    atol=1e-10,
                )


@pytest.mark.parametrize("stale", [True, False])
def test_shorter_lift_is_preview_only(station, monkeypatch, stale):
    config, calls, _, poses = station
    poses["right"]["state"]["gripper_position_rad"] = 5.0
    previews = []
    with _episode(config, "right") as (env, tk):

        def preview(side, reading, **params):
            previews.append(params["xyz"][2])
            return {"status": "ik_rejected" if len(previews) < 3 else "prepared"}

        monkeypatch.setattr(env, "preview_pose", preview)
        assert tk._primitives.set_gripper(1).data["status"] == "ok"
        if stale:
            poses["right"]["control"]["token"] = "changed"
        result = tk._primitives.move_to(xyz=[0.32, 0, 0.20]).data
        assert result["error"] == "ik_rejected"
        if stale:
            assert previews == pytest.approx([0.2])
        else:
            assert "xyz=[32.0, 0.0, 12.5]" in result["reason"]
            assert previews == pytest.approx([0.2, 0.15, 0.125])
        assert [call[1] for call in calls] == ["env.set_gripper"]
        assert tk._primitives.env_steps == 1


def test_rejected_preview_stops_before_gripper(station, monkeypatch):
    config, calls, _, poses = station
    poses["right"]["state"]["gripper_position_rad"] = 5.0
    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        monkeypatch.setattr(
            env,
            "preview_pose",
            lambda *a, **kw: {"status": "ik_rejected", "failed_segment": 4},
        )
        with _toolkit(env) as tk:
            result = tk.execute_tool(
                "execute_actions",
                {
                    "actions": [
                        {
                            "action": "move_to",
                            "xyz": [18.7, 28, -5],
                            "orientation_rpy": [3.1416, 0, 0],
                        },
                        {"action": "set_gripper", "opening": 0},
                    ]
                },
            )
            assert result.data["stop_reason"] == "ik_rejected"
            assert "flipped" in result.data["results"][0]["reason"]
            assert not calls and tk._primitives.env_steps == 0


def test_rejected_replan_after_confirmation_does_not_retry(station, monkeypatch):
    config, calls, _, _ = station
    events = []

    def reject(name, before, **params):
        events.append(name)
        assert "tool_offset" not in params
        return {
            "status": "ik_rejected",
            "command_sent": False,
            "ok": False,
            "control": before["control"],
        }

    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        monkeypatch.setattr(env.clients["right"], "command", reject)
        with _toolkit(
            env, confirm_move_fn=lambda text: events.append("confirm") is None
        ) as tk:
            result = tk._primitives.move_to(
                xyz=[0.187, 0.28, -0.05], orientation_rpy=[3.1416, 0, 0]
            )
            assert result.data["error"] == "ik_rejected"
            assert events == ["confirm", "move_interpolated_pose"]
            assert not calls and tk._primitives.env_steps == 0


def _set_depth(view, depth):
    view["depth_m_zlib"] = np.frombuffer(
        zlib.compress(np.asarray(depth, dtype="<f4").tobytes()), "u1"
    )


def test_camera_depth_is_in_metres_and_masked_by_source(station):
    config, calls, views, _ = station
    settings = yaml.safe_load(config.read_text())
    settings["depth_range_m"] = {"head": [0.1, 2.0]}
    config.write_text(yaml.safe_dump(settings))
    depth = np.ones((48, 64), np.float32)
    depth[0, :10] = [0, -1, np.nan, np.inf, 6.5535, 65.535, 0.062, 2.1, 0.1, 2]
    for view in views.values():
        _set_depth(view, depth)
    with closing(ArxStation(config, "dual", "task")) as env:
        frames = env.capture()
        np.testing.assert_allclose(frames["overview"][1][0, :10], [0] * 8 + [0.1, 2])
        for wrist in ("left_wrist", "right_wrist"):
            np.testing.assert_allclose(
                frames[wrist][1][0, :10], [0] * 6 + [0.062, 2.1, 0.1, 2]
            )
            assert frames[wrist][2]["depth_valid_ratio"] == pytest.approx(
                1 - 6 / depth.size
            )
    assert not calls


@pytest.mark.parametrize(
    "bad",
    [
        {"wrist": [0.1, 1]},
        {"head": [0.1, 6.5535]},
        {"head": [0.5, 0.1]},
        {"head": [0, 1]},
    ],
)
def test_bad_depth_range_rejected_offline(station, bad):
    config, calls, _, _ = station
    settings = yaml.safe_load(config.read_text())
    settings["depth_range_m"].update(bad)
    config.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="Expected"):
        run_real_arx.main(["--config", str(config), "--check"])
    assert not calls


@pytest.mark.parametrize("left_y", [-0.3, -0.6])
def test_check_rejects_coincident_or_reversed_mounts(station, left_y):
    config, calls, _, _ = station
    path = config.parent / "station.yaml"
    settings = yaml.safe_load(path.read_text())
    settings["arms"]["left"]["table_from_base"][1][3] = left_y
    path.write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="mounts"):
        run_real_arx.main(["--config", str(config), "--check"])
    assert not calls


@pytest.mark.parametrize("recover", [True, False])
def test_initial_depth_retries_fresh_full_snapshots_only(station, monkeypatch, recover):
    config, calls, views, _ = station
    with closing(ArxStation(config, "right", "task")) as env:
        capture = env.snapshots.capture
        times = []

        def snapshot(after_s):
            times.append(after_s)
            good = recover and len(times) == 2
            _set_depth(
                views["right_wrist"], np.full((48, 64), 0.062 if good else 6.5535)
            )
            return capture(after_s=after_s)

        monkeypatch.setattr(env.snapshots, "capture", snapshot)
        if recover:
            frames = env.capture()
            assert frames["third_person"][2]["capture_attempts"] == 2
            assert frames["wrist"][2]["depth_valid_ratio"] == 1
            # A later occluded wrist does not trigger the startup loop.
            assert env.capture()["wrist"][2]["capture_attempts"] == 1
            assert len(times) == 3
        else:
            with pytest.raises(RuntimeError, match="right_wrist"):
                env.capture()
            assert len(times) == 4
        assert times[0] is None and times[1] > 0
    assert not calls


@pytest.mark.parametrize(
    ("col", "valid", "edges"),
    [(54, 43, ["right"]), (5, 43, []), (54, 100, ["right"]), (5, 100, [])],
)
def test_mask_quality_is_visible_in_single_and_batched_measurements(
    station, col, valid, edges
):
    config, calls, views, _ = station
    mask = np.zeros((48, 64), bool)
    mask[5:15, col : col + 10] = True
    depth = np.ones(mask.shape)
    depth[mask] = np.arange(100) < valid
    _set_depth(views["head"], depth)
    detection = SimpleNamespace(found=True, mask=mask, box=None)
    sam = SimpleNamespace(segment=lambda *a, **kw: detection)
    with _episode(config, "right", allow_motion=False, sam3_client=sam) as (_, tk):
        tk.initial_observation()
        seg = ("segment", {"prompt": "plate"})
        first = tk.execute_tool(*seg)
        bp = ("back_project", {"mask_id": first.data["mask_id"]})
        for result in [
            first,
            tk.execute_tool(*bp),
            *tk.execute_readonly_batch([seg, bp]),
        ]:
            assert result.data["mask_edges"] == edges
            assert result.data["depth_valid_ratio"] == valid / 100
            assert ("geometry_warning" in result.data) == (bool(edges) or valid < 50)
            assert result.data["world_xyz"] == first.data["world_xyz"]
    assert not calls


@pytest.mark.parametrize("arm", ["right", "dual"])
@pytest.mark.parametrize(
    "case",
    [
        "last",
        "first",
        "custom",
        "stale",
        "loaded",
        "edge",
        "wrong_xy",
        "tilted",
        "low",
        "non_ik",
    ],
)
def test_hover_preview_never_dispatches_or_changes_request(
    station, monkeypatch, arm, case
):

    config, calls, views, poses = station
    if case == "custom":
        profile = yaml.safe_load(config.read_text())
        profile["motion"]["hover_clearances_m"] = [0.09]
        profile["perception"]["segment_min_score"] = 0.4
        config.write_text(yaml.safe_dump(profile))
    poses["right"]["state"]["gripper_position_rad"] = 2.5 if case == "loaded" else 5.0
    mask = np.zeros((48, 64), bool)
    mask[19:30, 27:38] = True
    if case == "edge":
        mask[0, 32] = True
    _set_depth(views["head"], np.full(mask.shape, 0.06))
    detection = SimpleNamespace(found=True, mask=mask, box=None)
    sam = SimpleNamespace(segment=lambda *a, **kw: detection)
    previews = []
    confirms = []
    dual = arm == "dual"
    side = {"arm": "right"} if dual else {}
    with _episode(
        config, arm, sam3_client=sam, confirm_move_fn=lambda msg: confirms.append(msg)
    ) as (env, tk):

        def preview(name, **params):
            assert name == "preview_interpolated_pose" and params["token"] == "right"
            wrist = Rotation.from_quat(params["quaternion_xyzw"])
            center = params["xyz"] + wrist.apply(env.offset)
            previews.append(center)
            if (
                case == "first"
                and len(previews) == 3
                or case == "last"
                and len(previews) == 8
            ):
                return {"status": "prepared"}
            return {
                "status": "joint_limit" if case == "non_ik" else "ik_rejected",
                "failed_segment": 4,
            }

        tk.initial_observation()
        seg = tk.execute_tool("segment", {"prompt": "cube"})
        assert seg.data["top_z_cm"] == pytest.approx(-12)
        if case == "stale":
            tk._primitives.record_observation()
        monkeypatch.setattr(env.clients["right"], "call", preview)
        target = [
            4 if case == "wrong_xy" else 0,
            0 if dual else 30,
            -8 if case == "low" else 0,
        ]
        rot = [2.4 if case == "tilted" else np.pi, 0, 0]
        result = tk.execute_tool(
            "execute_actions",
            {
                "actions": [
                    dict(action="move_to", xyz=target, orientation_rpy=rot, **side),
                    dict(action="set_gripper", opening=0, **side),
                ]
            },
        )
        assert result.data["stop_reason"] == (
            "joint_limit" if case == "non_ik" else "ik_rejected"
        )
        reason = result.data["results"][0]["reason"]
        if case == "custom":
            np.testing.assert_allclose(
                [p[2] for p in previews], [0, 0, -0.03, -0.03], atol=1e-7
            )
            assert tk._primitives._segment_min_score == 0.4
        elif case in {"last", "first"}:
            zs = (
                [0, 0, -0.05, -0.05, -0.06, -0.06, -0.07, -0.07]
                if case == "last"
                else [0, 0, -0.05]
            )
            np.testing.assert_allclose(previews, [[0, 0.30, z] for z in zs], atol=1e-7)
            (action,) = json.loads(reason.split("execute_actions ", 1)[1])["actions"]
            assert action["action"] == "move_to"
            assert action["xyz"] == [0, 0 if dual else 30, -7 if case == "last" else -5]
            assert action.get("arm") == side.get("arm")
            assert len(action["orientation_rpy"]) == 3
        else:
            assert len(previews) == (1 if case in {"loaded", "non_ik"} else 2)
            assert "IK preview passed" not in reason
        assert not calls and not confirms and tk._primitives.env_steps == 0


def _short_move_rpc(monkeypatch, env, reading, feedback, *, stale=False, unknown=False):
    """Replay a single short move and its before/after acknowledgement samples."""
    methods, command = [], {}
    blocked = {"ready": False, "token": None}

    def rpc(method, **kwargs):
        methods.append(method)
        if method == "env.observe":
            if not command:
                return reading
            if "env.acknowledge_unsettled" in methods:
                return dict(reading, state=feedback(3, command))
            return dict(
                reading, state=feedback(1 if stale else 2, command), control=blocked
            )
        if method == "env.preview_interpolated_pose":
            return {"status": "prepared"}
        if method == "env.acknowledge_unsettled":
            return reading["control"]
        assert method == "env.move_interpolated_pose" and not command
        command.update(kwargs["kwargs"])
        if unknown:
            return {"status": "execution_unknown", "ok": False, "command_sent": None}
        return {
            "ok": False,
            "command_sent": True,
            "status": "not_reached",
            "hold_sent": command.get("early_recheck") == "hold",
            "feedback": feedback(1, command),
            "control": blocked,
        }

    monkeypatch.setattr(env.clients[reading["arm"]].rpc, "call", rpc)
    return methods, command


@pytest.mark.parametrize(
    "case",
    [
        "ok",
        "unverified_grip",
        "low",
        "descent",
        "position",
        "rotation",
        "tcp",
        "tcp_over",
        "short_horizontal",
        "no_progress",
        "off_path",
        "moving",
        "stale",
        "drift",
        "unknown",
        "changed_grip",
    ],
)
def test_pose_recheck_verifies_feedback_without_resending(station, monkeypatch, case):
    config, calls, _, poses = station
    original = poses["right"]
    original["motion_limits"] = {"per_command_recheck": True}
    if case == "position":
        original["motion_limits"]["partial_recheck"] = True
    if case == "no_progress":
        original["motion_limits"]["hold_on_stall"] = True
    opening = 2.5 if case == "unverified_grip" else 5.0
    original["state"]["gripper_position_rad"] = opening
    target = [
        0.32 if case == "descent" else 0.37,
        0,
        {"low": -0.12, "descent": 0.02}.get(case, 0.1),
    ]
    with _episode(config, "right") as (env, tk):
        # A 0.029 rad rotation at 120 mm displaces the TCP by about 3.5 mm.
        def state(t, _command):
            if case == "no_progress":
                return dict(
                    original["state"], observed_at_s=t, joint_velocities_rad_s=[0.0] * 6
                )
            delta = {"position": 0.006, "tcp": 0.002, "tcp_over": 0.0048}.get(case, 0.0)
            if case == "drift" and t == 3:
                delta = 0.010
            return dict(
                original["state"],
                observed_at_s=t,
                tcp_xyz_m=[
                    target[0]
                    - 0.12
                    - (0.022 if case in {"short_horizontal", "off_path"} else 0),
                    0.016 if case == "off_path" else delta,
                    target[2],
                ],
                tcp_quaternion_xyzw=Rotation.from_euler(
                    "z", 0.06 if case == "rotation" else 0.029
                )
                .as_quat()
                .tolist(),
                joint_velocities_rad_s=[0.2 if case == "moving" else 0] * 6,
                gripper_position_rad=3.0
                if case == "changed_grip" and t > 1
                else opening,
            )

        sent, command = _short_move_rpc(
            monkeypatch,
            env,
            original,
            state,
            stale=case == "stale",
            unknown=case == "unknown",
        )
        out = tk._primitives.move_to(xyz=target).data
        expected = {"position": "partial", "no_progress": "hold"}.get(
            case, case != "unverified_grip"
        )
        assert command["early_recheck"] == expected
        assert sent.count("env.move_interpolated_pose") == 1
        accepted = case in {"ok", "low", "descent", "tcp"}
        partial = case in {
            "position",
            "rotation",
            "tcp_over",
            "short_horizontal",
            "no_progress",
        }
        assert sent.count("env.acknowledge_unsettled") == int(
            accepted or partial or case == "drift"
        )
        assert env.allow_motion == (accepted or partial)
        if partial:
            assert out["status"] == "partial"
            if case in {"short_horizontal", "no_progress"}:
                assert out["reason"].startswith("blocked")
            else:
                assert out["reason"] == "max_steps"
            assert "position_error_m" in out and not tk._primitives.ended
        elif accepted:
            assert (
                out["status"] == "ok" and out["reason"] == "completed_within_tolerance"
            )
            assert out["position_error_m"] == pytest.approx(
                0.00548 if case == "tcp" else 0.00348, abs=1e-6
            )
            assert out["rotation_error_rad"] == pytest.approx(0.029)
            assert sent[-1] == "env.observe" and tk._primitives.env_steps == 1
        else:
            assert out["error"] == (
                "execution_unknown" if case in {"drift", "unknown"} else "not_reached"
            )
            assert tk._primitives.ended
    assert not calls


@pytest.mark.parametrize(
    "case",
    [
        "lift",
        "no_release",
        "closed",
        "reopened",
        "new_token_after_release",
        "other_arm",
        "sideways",
        "rotate",
        "low_goal",
        "below_clearance",
        "drift",
        "moving",
        "grip_changed",
        "large_error",
    ],
)
def test_low_pose_recheck_independent_of_release_history(station, monkeypatch, case):
    config, calls, _, poses = station
    side = "right"
    reading = poses[side]
    closed = case in {"closed", "reopened"}
    opening = -0.0041 if closed else 5.0
    final_opening = {"grip_changed": 3, "reopened": 5}.get(case, opening)
    residual = 0.003292 if closed else 0.0035
    # Base at +180 mm. J6 and grasp TCP have the same Z in this fixture.
    reading["state"]["tcp_xyz_m"] = [0.1136, 0.1736, -0.1195]
    goal_z = {"low_goal": -0.09, "below_clearance": -0.079}.get(case, -0.05)
    target = [0.245 if case == "sideways" else 0.234, 0.174, goal_z]

    def feedback(t, sent):
        drop = (
            0.006 if case == "large_error" or (case == "drift" and t == 3) else residual
        )
        return dict(
            reading["state"],
            observed_at_s=t,
            # Match the commanded pose except for Z, even on rejected paths.
            tcp_xyz_m=[*sent["xyz"][:2], sent["xyz"][2] - drop],
            tcp_quaternion_xyzw=sent["quaternion_xyzw"],
            joint_velocities_rad_s=[0.2 if case == "moving" else 0.0] * 6,
            gripper_position_rad=final_opening if t > 1 else opening,
        )

    with _episode(config, "dual") as (env, tk):
        if not closed and case != "no_release":
            release_side = "left" if case == "other_arm" else side
            result = env.command(
                release_side, poses[release_side], "set_gripper", mode="open"
            )
            side_sent, method, params = calls.pop()
            assert result["ok"] and (side_sent, method) == (
                release_side,
                "env.set_gripper",
            )
            assert params["mode"] == "open"
        methods, _ = _short_move_rpc(monkeypatch, env, reading, feedback)
        if case == "new_token_after_release":
            reading["control"]["token"] = "changed"
        reading["state"]["gripper_position_rad"] = opening
        # In dual mode the shared origin is 300 mm to the left of the right mount.
        target[1] -= 0.30
        out = tk._primitives.move_to(
            xyz=target,
            arm=side,
            orientation_rpy=[0, 0, 0] if case == "rotate" else None,
        ).data
        assert methods.count("env.move_interpolated_pose") == 1
        accepted = case not in {"drift", "moving", "grip_changed", "reopened"}
        assert methods.count("env.acknowledge_unsettled") == int(
            accepted or case == "drift"
        )
        assert env.allow_motion == accepted
        if case == "large_error":
            assert out["status"] == "partial" and out["reason"] == "max_steps"
            assert not tk._primitives.ended
        elif accepted:
            assert (
                out["status"] == "ok" and out["reason"] == "completed_within_tolerance"
            )
            assert out["position_error_m"] == pytest.approx(residual)
            assert methods[-1] == "env.observe"
        else:
            assert out["error"] == (
                "execution_unknown" if case == "drift" else "not_reached"
            )
    assert not calls


@pytest.mark.parametrize(
    "case",
    [
        "raised",
        "rotated",
        "one_flank",
        "disagree",
        "mismatch",
        "clipped",
        "outside",
        "sparse",
        "insufficient_gap",
        "tilted",
        "batch",
        "changed",
        "loaded",
        "high",
        "lateral",
        "after_grip",
        "preclose",
        "wrist_only",
        "other_arm",
        "above",
        "beyond_reach",
        "table_patch",
        "obstruction",
        "in_range",
        "release",
        "disabled",
    ],
)
def test_descent_uses_visible_support_in_jaw_corridor(station, monkeypatch, case):
    config, calls, views, poses = station
    settings = yaml.safe_load(config.read_text())
    settings["motion"].update(
        pad_shift_open_m=0.020,
        open_fingers={
            "half_width_m": 0.055,
            "half_depth_m": 0.022,
            "extension_m": 0.040,
            "table_clearance_m": 0.008,
            "min_overlap_m": 0 if case == "disabled" else 0.008,
        },
    )
    config.write_text(yaml.safe_dump(settings))
    mask = np.zeros((48, 64), bool)
    mask[15:34, 23:42] = True
    depth = np.ones(mask.shape)
    depth[mask] = 0.085
    # The wrist reads 7 mm too high but preserves the 25 mm height difference.
    wrist = np.zeros_like(depth)
    wrist[mask] = 0.120 if case == "mismatch" else 0.092
    ledge = 0.080 if case == "insufficient_gap" else 0.067
    if case == "rotated":
        wrist[:6, 22:43] = wrist[-6:, 22:43] = ledge
        depth[mask] = 0
        depth[19:30, 27:38] = 0.085  # Stable centre despite sparse head depth.
    else:
        wrist[15:34, 1:12] = 0.055 if case == "disagree" else ledge
        if case != "one_flank":
            wrist[15:34, 53:63] = ledge
    if case == "one_flank":
        depth[15:34, 53:63] = 0.060  # A single head ledge cannot override the wrist.
    if case == "sparse":
        wrist[16:34, 53:63] = 0
    if case == "clipped":
        mask[0, 32] = True
    _set_depth(views["head"], depth)
    sam = SimpleNamespace(
        segment=lambda *a, **kw: SimpleNamespace(found=True, mask=mask, box=None)
    )
    dual = case in {"rotated", "other_arm", "preclose"}
    side = "left" if dual else "right"
    with _episode(config, "dual" if dual else side, sam3_client=sam) as (env, tk):
        yaw = np.pi / 2 if case in {"outside", "rotated"} else 0
        tool = Rotation.from_euler(
            "xyz", [np.pi, 0.25 if case == "tilted" else 0, yaw]
        ).as_matrix()
        start = env.wrist_pose(
            side, np.array([0.03 if case == "lateral" else 0, 0, 0.16]), tool
        )
        poses[side]["state"].update(
            tcp_xyz_m=start["xyz"],
            tcp_quaternion_xyzw=start["quaternion_xyzw"],
            gripper_position_rad=2.5 if case == "loaded" else 5,
        )
        poses[side]["motion_limits"] = {"fingertip_path": True}
        tk.initial_observation()
        camera = tk._primitives.cameras[0]
        if case == "wrist_only":
            views_at_start = tk._primitives.latest_snapshot.cameras
            source = views_at_start["wrist"]
            source.calibration = views_at_start[camera].calibration
            source.depth_m = wrist.copy()
            camera = "wrist"
        tk.execute_tool("segment", {"prompt": "object", "camera": camera})
        if case == "changed":
            depth[mask] = 0.11
            _set_depth(views["head"], depth)
        if case == "after_grip":
            tk._primitives.set_gripper(0, arm=side)
        if case != "batch":
            tk._primitives.record_observation()
        cameras = tk._primitives.latest_snapshot.cameras
        active = cameras["left_wrist" if dual else "wrist"]
        active.calibration = cameras[tk._primitives.cameras[0]].calibration
        if case in {"table_patch", "obstruction"}:
            # Both sides see the table, with a smaller elevated patch on one side.
            extrinsic = np.eye(4)
            extrinsic[2, 3] = -0.060
            active.calibration = dict(
                active.calibration, extrinsic_cam2world=extrinsic.tolist()
            )
            wrist.fill(0.067)
            wrist[mask] = 0.152
            wrist[19:30, 48:51] = 0.138 if case == "obstruction" else 0.107
        active.depth_m = wrist
        if case in {
            "batch",
            "preclose",
            "wrist_only",
            "other_arm",
            "above",
            "beyond_reach",
            "table_patch",
            "obstruction",
            "in_range",
            "release",
            "disabled",
        }:
            z = {
                "batch": -11,
                "beyond_reach": -5,
                "in_range": -8.6,
                "preclose": -7.7,
                "wrist_only": -7.7,
            }.get(case, -7)
            move = {"action": "move_to", "xyz": [0, 0 if dual else 30, z]}
            grip = {"action": "set_gripper", "opening": 1 if case == "release" else 0}
            if dual:
                move["arm"] = side
                grip["arm"] = "right" if case == "other_arm" else side
            actions = [move, grip]
            if case == "preclose":
                # Two identical targets isolate intent from height in the mock station.
                monkeypatch.setattr(
                    tk._primitives, "_capture_views", lambda *a, **kw: cameras
                )
                actions.insert(0, move)
            batch = tk.execute_tool("execute_actions", {"actions": actions}).data
            assert batch["executed_count"] == len(actions) and not batch["stop_reason"]
            if case == "preclose":
                assert "fingertip_grasp_overlap" not in batch["results"][0].get(
                    "reason", ""
                )
            reason = batch["results"][-2].get("reason", "")
            if case == "batch":
                assert "target_z=-9.20 cm" in reason
            elif case in {"preclose", "wrist_only", "above", "table_patch"}:
                assert "fingertip_grasp_overlap" in reason
                assert "target_z=-8.30 cm" in reason
            else:
                assert "fingertip_grasp_overlap" not in reason
                tcp, _ = _command_pose(env, side, calls[0][2])
                assert tcp[2] == pytest.approx(0.18 + z / 100)
                if case in {"beyond_reach", "obstruction"}:
                    assert "may miss" in reason
            return
        monkeypatch.setattr(
            env, "capture_with_poses", lambda: pytest.fail("extra capture")
        )
        z = 0.098 if case == "high" else 0.070
        out = tk._primitives.move_to(
            xyz=[0, 0 if dual else 0.3, z - 0.18], arm=side
        ).data
        assert out["status"] == "ok"
        adjusted = case in {"raised", "rotated"}
        assert ("fingertip_support_limit" in out.get("reason", "")) == adjusted
        if adjusted:
            assert "target_z=-9.20 cm" in out["reason"]
        tcp, _ = _command_pose(env, side, calls[-1][2])
        np.testing.assert_allclose(tcp, [0, 0, 0.088 if adjusted else z], atol=1e-7)


@pytest.mark.parametrize(
    "case",
    [
        "left",
        "right",
        "tilt",
        "loaded",
        "high",
        "repeat",
        "disabled",
        "turn",
        "sweep",
        "legacy",
        "path",
    ],
)
def test_open_finger_clearance_uses_tool_frame_before_ik(station, monkeypatch, case):
    config, calls, _, poses = station
    settings = yaml.safe_load(config.read_text())
    if case != "disabled":
        settings["motion"]["open_fingers"] = {
            "half_width_m": 0.055,
            "half_depth_m": 0.022,
            "extension_m": 0.040,
            "table_clearance_m": 0.008,
        }
    config.write_text(yaml.safe_dump(settings))
    side = "right" if case == "right" else "left"
    with _episode(config, "dual") as (env, tk):
        xy = [0.1755, -0.1144 if side == "right" else 0.1144]
        pitch = 0.12 if case == "tilt" else 0
        rpy = [np.pi, pitch, 0]
        tool = Rotation.from_euler("xyz", rpy).as_matrix()
        start_z = {"repeat": 0.047, "turn": 0.050, "sweep": 0.050}.get(case, 0.161)
        start = env.wrist_pose(side, np.array([*xy, start_z]), tool)
        poses[side]["state"].update(
            tcp_xyz_m=start["xyz"],
            tcp_quaternion_xyzw=start["quaternion_xyzw"],
            gripper_position_rad=2.5 if case == "loaded" else 5,
        )
        previews = []

        def preview(side, reading, **params):
            previews.append(params)
            return {"status": "fingertip_table_limit" if case == "path" else "prepared"}

        if case != "legacy":
            monkeypatch.setattr(env, "preview_pose", preview)
        monkeypatch.setattr(
            env, "capture_with_poses", lambda: pytest.fail("extra capture")
        )
        if case in {"turn", "sweep"}:
            target = None if case == "turn" else [xy[0] + 0.02, xy[1], 0.050 - 0.18]
            out = tk._primitives.move_to(
                xyz=target, arm=side, orientation_rpy=[np.pi, 0.35, 0]
            ).data
            assert (
                out["error"] == "fingertip_table_limit" and not previews and not calls
            )
            return
        z = 0.080 if case == "high" else 0.0311
        out = tk._primitives.move_to(
            [*xy, z - 0.18], arm=side, orientation_rpy=rpy if case == "left" else None
        ).data
        assert not tk._primitives.ended
        if case in {"repeat", "legacy", "path"}:
            assert out["error"] == (
                "fingertip_path_unsupported"
                if case == "legacy"
                else "fingertip_table_limit"
            )
            assert "No motion sent" in out["reason"] and not calls
            assert len(previews) == int(case == "path")
            return
        assert out["status"] == "ok" and len(previews) == len(calls) == 1
        sent = calls[0][2]
        assert sent["xyz"] == previews[0]["xyz"]
        assert ("fingertip_path" in sent) == (case not in {"loaded", "disabled"})
        assert sent.get("fingertip_path") == previews[0].get("fingertip_path")
        tcp, rotation = _command_pose(env, side, sent)
        adjusted = case in {"left", "right", "tilt"}
        floor = 0.008 + 0.055 * np.sin(pitch) + 0.040 * np.cos(pitch)
        np.testing.assert_allclose(tcp, [*xy, floor if adjusted else z], atol=1e-8)
        np.testing.assert_allclose(rotation, tool, atol=1e-8)
        assert ("fingertip_table_limit" in out.get("reason", "")) == adjusted
        if adjusted:
            from robots.arx5.motion import FingertipPath

            path = FingertipPath.model_validate(sent["fingertip_path"])
            assert path.clears_table(
                np.array([sent["xyz"]]), Rotation.from_quat([sent["quaternion_xyzw"]])
            )
            assert "requested_z=-14.89 cm" in out["reason"]
            assert f"target_z={(floor - 0.18) * 100:.2f} cm" in out["reason"]
            assert "Do not descend further" in out["reason"]


@pytest.mark.parametrize(
    "case", ["table", "stack", "missing", "below_table", "cancel", "ik"]
)
def test_placement_uses_requested_tcp_without_depth_retry(station, monkeypatch, case):
    from robots.rl.perception import CameraCapture

    config, calls, _, poses = station
    confirmations = []
    previews = []
    sent = []
    side = "right"
    with _episode(
        config,
        "dual",
        confirm_move_fn=lambda msg: (
            confirmations.append(msg) or (case != "cancel" or "set_gripper" in msg)
        ),
    ) as (env, tk):
        primitives = tk._primitives
        down = np.diag([1.0, -1.0, -1.0])

        def state(x, z, opening):
            w = env.wrist_pose(side, np.array([x, -0.15, z]), down)
            return {
                "tcp_xyz_m": w["xyz"],
                "tcp_quaternion_xyzw": w["quaternion_xyzw"],
                "gripper_position_rad": opening,
            }

        def rpc(method, **kwargs):
            params = kwargs.get("kwargs", {})
            if method == "env.observe":
                return poses[side]
            if method == "env.set_gripper":
                closed = params["mode"] == "close"
                return {
                    "status": "stationary_contact" if closed else "completed",
                    "ok": True,
                    "command_sent": True,
                    "control": poses[side]["control"],
                    "feedback": state(0.20, 0.05, 2.85 if closed else 5),
                }
            if method == "env.preview_interpolated_pose":
                previews.append(params)
                return {"status": "ik_rejected" if case == "ik" else "prepared"}
            assert method == "env.move_interpolated_pose"
            sent.append(params)
            return {
                "status": "completed",
                "ok": True,
                "command_sent": True,
                "control": poses[side]["control"],
            }

        monkeypatch.setattr(env.clients[side].rpc, "call", rpc)
        poses[side]["state"] = state(0.20, 0.05, 5)
        assert primitives.set_gripper(0, arm=side).data["reason"] == "opening_differs"
        poses[side]["state"] = state(0.30, 0.13, 2.8)
        primitives.record_observation()
        x, y = np.mgrid[-0.012:0.013:0.002, -0.012:0.013:0.002]
        source = np.stack([x + 0.2, y - 0.15, np.full_like(x, 0.001)], axis=-1)
        dest = source + [0.10, 0, 0.061 if case == "stack" else 0.005]
        world = None if case == "missing" else np.vstack([source, dest])
        primitives.latest_snapshot.cameras["overview"] = CameraCapture(
            None, None, world
        )
        monkeypatch.setattr(
            env, "capture_with_poses", lambda **kw: pytest.fail("extra capture")
        )
        confirmations.clear()
        z = {"stack": -0.095, "below_table": -0.19}.get(case, -0.14)
        target = [0.30, -0.15, z]
        out = primitives.move_to(target, arm=side).data
        assert target == [0.30, -0.15, z]
        assert primitives.env_steps == 1 + len(sent)
        if case == "below_table":
            assert out["error"] == "invalid_or_below_table"
            assert not previews and not sent and not confirmations
            return
        assert len(previews) == 1
        preview = previews[0]
        tcp, tool = _command_pose(env, side, preview)
        np.testing.assert_allclose(tcp, [0.3, -0.15, 0.18 + z], atol=1e-8)
        np.testing.assert_allclose(tool, down, atol=1e-8)
        if case == "ik":
            assert out["error"] == "ik_rejected" and not sent and not confirmations
            return
        assert len(confirmations) == 1
        if case == "cancel":
            assert out["error"] == "operator_cancelled" and not sent
            return
        assert out["status"] == "ok" and sent == previews
        assert "reason" not in out


@pytest.mark.parametrize(
    "case",
    [
        "lift",
        "carry",
        "at_limit",
        "correction",
        "larger_turn",
        "lower",
        "too_low",
        "low_sideways",
        "stale_contact",
        "slip_before",
        "slip_during",
        "slip_after",
        "moving",
        "error",
        "rotate",
    ],
)
def test_pose_recheck_with_verified_contact(station, monkeypatch, case):
    config, calls, _, poses = station
    reading = poses["right"]
    blocked = {"ready": False, "token": None}
    methods = []
    high = case in {"carry", "lower"}
    pickup_z = -0.119 if case == "too_low" else -0.1304
    pose = dict(reading["state"], tcp_xyz_m=[0.0775, 0.348, pickup_z])
    reading["state"] = dict(pose, gripper_position_rad=5)
    goal_z = -0.05 if high else -0.0799
    goal_x = 0.25 if high or case == "low_sideways" else 0.198
    sent = {}

    def feedback(t):
        lifting = "env.move_interpolated_pose" in methods
        state = dict(
            pose,
            observed_at_s=t,
            joint_velocities_rad_s=[0] * 6,
            gripper_position_rad=2.935,
        )
        if lifting:
            slip = (case == "slip_during" and t == 2) or (
                case == "slip_after" and t == 3
            )
            drop = {"error": 0.0051, "at_limit": 0.005}.get(case, 0.0042)
            state.update(
                tcp_xyz_m=[*sent["xyz"][:2], sent["xyz"][2] - drop],
                tcp_quaternion_xyzw=sent["quaternion_xyzw"],
                joint_velocities_rad_s=[0.2 if case == "moving" else 0] * 6,
                gripper_position_rad=2.6 if slip else 2.855,
            )
        return state

    def rpc(method, **kwargs):
        methods.append(method)
        ready = {"ready": True, "token": f"step-{len(sent)}"}
        if method == "env.observe":
            verified = methods[-2] == "env.acknowledge_unsettled"
            return dict(
                reading,
                state=feedback(3 if verified else 2),
                control=ready if verified else blocked,
            )
        if method == "env.acknowledge_unsettled":
            return ready
        if method == "env.move_interpolated_pose":
            sent.update(kwargs["kwargs"])
            if high and kwargs["kwargs"]["token"] != "high":
                return {
                    "ok": True,
                    "status": "completed",
                    "command_sent": True,
                    "control": {"ready": True, "token": "high"},
                    "feedback": feedback(1),
                }
        else:
            assert method == "env.set_gripper"
        return {
            "ok": False,
            "command_sent": True,
            "status": "not_reached",
            "feedback": feedback(1),
            "control": blocked,
        }

    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        monkeypatch.setattr(env.clients["right"].rpc, "call", rpc)
        close = env.command("right", reading, "set_gripper", mode="close")
        assert close["status"] == "stationary_contact"
        before = dict(reading, state=close["feedback"], control=close["control"])
        if high:
            lift = env.command(
                "right",
                before,
                "move_interpolated_pose",
                xyz=[0.078, 0.349, -0.040 if case == "lower" else -0.0458],
                quaternion_xyzw=[0, 0, 0, 1],
            )
            before = dict(reading, state=lift["feedback"], control=lift["control"])
        if case == "stale_contact":
            before["control"]["token"] = "different"
        if case == "slip_before":
            before["state"]["gripper_position_rad"] = 2.65
        methods.clear()
        turn = np.deg2rad(
            {"correction": 1.8, "larger_turn": 3.1, "rotate": 180}.get(case, 0)
        )
        out = env.command(
            "right",
            before,
            "move_interpolated_pose",
            xyz=[goal_x - 0.12, 0.349, goal_z],
            quaternion_xyzw=[np.sin(turn / 2), 0, 0, np.cos(turn / 2)],
        )
        accepted = case not in {
            "stale_contact",
            "slip_before",
            "slip_during",
            "slip_after",
            "moving",
        }
        expected = {"error": "stationary_partial", "slip_after": "execution_unknown"}
        assert out["status"] == expected.get(
            case, "completed_within_tolerance" if accepted else "not_reached"
        )
        assert methods.count("env.move_interpolated_pose") == 1
        assert methods.count("env.acknowledge_unsettled") == int(
            accepted or case == "slip_after"
        )
        assert env.allow_motion == accepted
    assert not calls


@pytest.mark.parametrize(
    "case",
    [
        "retry",
        "copy",
        "flipped",
        "explicit",
        "high",
        "below",
        "via",
        "via_rejected",
        "stale",
        "token",
        "loaded",
        "other_xy",
        "cancel",
        "lost_ik",
        "dual",
        "other_arm",
    ],
)
def test_retried_hover_uses_verified_orientation(station, monkeypatch, case):
    config, calls, views, poses = station
    dual = case in {"dual", "other_arm", "copy"}
    side = {"arm": "right"} if dual else {}
    for reading in poses.values():
        reading["state"]["gripper_position_rad"] = 5
    mask = np.zeros((48, 64), bool)
    mask[19:30, 27:38] = True
    _set_depth(views["head"], np.full(mask.shape, 0.06))
    sam = SimpleNamespace(
        segment=lambda *a, **kw: SimpleNamespace(found=True, mask=mask, box=None)
    )
    previews = []
    confirms = []
    with _episode(
        config,
        "dual" if dual else "right",
        sam3_client=sam,
        confirm_move_fn=lambda msg: confirms.append(msg) or case != "cancel",
    ) as (env, tk):
        tk.initial_observation()
        tk.execute_tool("segment", {"prompt": "cube"})
        client = env.clients["right"]
        original = client.call
        success_index = 4 if case in {"flipped", "copy"} else 3

        def call(name, **params):
            if name != "preview_interpolated_pose":
                return original(name, **params)
            previews.append(params)
            if (
                len(previews) < success_index
                or (case == "lost_ik" and len(previews) > success_index)
                or (case == "high" and len(previews) == success_index + 1)
                or (case.startswith("via") and len(previews) in {4, 5})
                or (case == "via_rejected" and len(previews) == 7)
            ):
                return {"status": "ik_rejected", "failed_segment": 4}
            return {"status": "prepared"}

        monkeypatch.setattr(client, "call", call)
        y = 0 if dual else 30
        requested = [np.pi, 0, 1.556]

        def move(xyz, **options):
            return tk.execute_tool(
                "execute_actions",
                {"actions": [dict(action="move_to", xyz=xyz, **side, **options)]},
            ).data["results"][0]

        rejected = move([0, y, 5], orientation_rpy=requested)
        assert rejected["error"] == "ik_rejected"
        retry = json.loads(rejected["reason"].split("execute_actions ", 1)[1])
        assert len(previews) == success_index and not confirms and not calls
        if case == "copy":
            out = tk.execute_tool("execute_actions", retry).data
            assert out["results"][0]["status"] == "ok"
            assert (
                len(previews) == success_index + 1 and len(confirms) == len(calls) == 1
            )
            before, after = previews[-2:]
            np.testing.assert_allclose(before["xyz"], after["xyz"], atol=0.0002)
            np.testing.assert_allclose(
                Rotation.from_quat(before["quaternion_xyzw"]).as_matrix(),
                Rotation.from_quat(after["quaternion_xyzw"]).as_matrix(),
                atol=0.002,
            )
            return
        if case.startswith("via"):
            # Reproduce a rejected explicit waypoint, then an XYZ-only detour
            # and a return to the original XY at a higher requested Z.
            via = [0, y - 11.5, 5]
            assert move(via, orientation_rpy=requested)["error"] == "ik_rejected"

            def command(name, reading, **params):
                assert name == "move_interpolated_pose"
                calls.append((name, reading["control"]["token"], params))
                poses["right"]["control"] = {
                    "ready": True,
                    "token": f"after-{len(calls)}",
                }
                poses["right"]["state"].update(
                    tcp_xyz_m=params["xyz"],
                    tcp_quaternion_xyzw=params["quaternion_xyzw"],
                )
                return {
                    "command_sent": True,
                    "status": "completed",
                    "ok": True,
                    "control": poses["right"]["control"],
                }

            monkeypatch.setattr(client, "command", command)
            assert move(via)["status"] == "ok"
            assert calls[0][1] == "right"
            out = move([0, y, 5])
            assert previews[6]["token"] == "after-1"
            np.testing.assert_allclose(
                previews[6]["quaternion_xyzw"], previews[2]["quaternion_xyzw"]
            )
            if case == "via_rejected":
                assert (
                    out["error"] == "ik_rejected"
                    and "IK preview passed" in out["reason"]
                )
                assert len(calls) == 1 and len(previews) == 8
                assert previews[7]["token"] == "after-1"
                return
            assert (
                out["status"] == "ok" and "hover_orientation_restored" in out["reason"]
            )
            assert len(calls) == 2 and calls[1][1] == "after-1"
            sent = calls[1][2]
            wrist = Rotation.from_quat(sent["quaternion_xyzw"])
            np.testing.assert_allclose(
                np.asarray(sent["xyz"]) + wrist.apply(env.offset),
                [0, 0.3, 0.05],
                atol=1e-8,
            )
            return
        if case == "below":
            blocked = move([0, y, -10])
            assert blocked["error"] == "approach_orientation_missing"
            assert not calls and not confirms and len(previews) == success_index
        if case == "high":
            blocked = move([0, y, 5.53])
            assert (
                blocked["error"] == "ik_rejected"
                and "IK preview passed" in blocked["reason"]
            )
            assert not calls and not confirms and len(previews) == success_index + 2
        if case == "stale":
            tk._primitives.record_observation()
        if case == "loaded":
            poses["right"]["state"]["gripper_position_rad"] = 2.8
        if case == "token":
            poses["right"]["control"]["token"] = "changed"
            # The fixture uses the side as a token on the wire.
            monkeypatch.setattr(
                client,
                "command",
                lambda *a, **kw: {
                    "command_sent": True,
                    "status": "completed",
                    "ok": True,
                    "control": poses["right"]["control"],
                },
            )
        if case == "other_arm":
            side["arm"] = "left"
        xyz = [3 if case == "other_xy" else 0, y, -5.15]
        out = move(
            xyz, **({"orientation_rpy": [np.pi, 0, 0]} if case == "explicit" else {})
        )
        if case == "lost_ik":
            assert out["error"] == "ik_rejected" and not calls and not confirms
            repeated = move(xyz)
            assert repeated["error"] == "ik_rejected" and not calls
            assert previews[-1] == previews[-2]
            return
        assert len(confirms) == 1
        if case == "cancel":
            assert out["error"] == "operator_cancelled" and not calls
            return
        assert out["status"] == "ok"
        if case == "token":
            assert "reason" not in out
            np.testing.assert_allclose(previews[-1]["quaternion_xyzw"], [0, 0, 0, 1])
            return
        assert len(calls) == 1
        cmd = calls[0][2]
        if case != "other_arm":
            assert previews[-1] == cmd
        wrist = Rotation.from_quat(cmd["quaternion_xyzw"]).as_matrix()
        restored = case in {"retry", "flipped", "high", "below", "dual"}
        if restored:
            np.testing.assert_allclose(
                wrist,
                Rotation.from_quat(
                    previews[success_index - 1]["quaternion_xyzw"]
                ).as_matrix(),
                atol=1e-8,
            )
            assert (
                "hover_orientation_restored" in out["reason"]
                and out["reason"] in confirms[0]
            )
            np.testing.assert_allclose(
                cmd["xyz"] + wrist @ env.offset,
                [0, 0.3, -0.0515],
                atol=1e-8,
            )
        elif case == "explicit":
            np.testing.assert_allclose(
                wrist @ env.axes, np.diag([1, -1, -1]), atol=1e-8
            )
        else:
            np.testing.assert_allclose(wrist, np.eye(3), atol=1e-8)
            assert "reason" not in out


@pytest.mark.parametrize(
    "axis,travel,half_turn,measured,lateral,partial",
    [
        ("z", 0.06, 4, 180, 0.0049, True),
        ("z", 0.06, 10, 180, 0, True),
        ("x", 0.02, 10, 180, 0, True),
        ("z", 0.06, 10, -170, 0, False),
        ("x", 0.06, 10, -170, 0, False),
        ("z", 0.06, 4, 180, 0.013, False),
    ],
)
def test_short_move_checks_position_and_turn_at_same_progress(
    station, monkeypatch, axis, travel, half_turn, measured, lateral, partial
):
    config, _, _, poses = station
    reading = poses["right"]

    def turn(degrees):
        return Rotation.from_euler(axis, degrees, degrees=True).as_quat().tolist()

    # At half travel the shortest rotation crosses the +/-180 degree boundary.
    reading["state"].update(
        tcp_quaternion_xyzw=turn(180 - half_turn), gripper_position_rad=5
    )

    def feedback(t, _command):
        return dict(
            reading["state"],
            observed_at_s=t,
            tcp_xyz_m=[0.2, lateral, 0.1 - travel / 2],
            tcp_quaternion_xyzw=turn(measured),
            joint_velocities_rad_s=[0] * 6,
        )

    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        methods, _ = _short_move_rpc(monkeypatch, env, reading, feedback)
        out = env.command(
            "right",
            reading,
            "move_interpolated_pose",
            xyz=[0.2, 0, 0.1 - travel],
            quaternion_xyzw=turn(-180 + half_turn),
        )
        assert out["status"] == ("stationary_partial" if partial else "not_reached")
        assert not out["ok"] and env.allow_motion == partial
        assert methods.count("env.move_interpolated_pose") == 1
        assert methods.count("env.acknowledge_unsettled") == int(partial)


@pytest.mark.parametrize(
    "dx,dz,accepted",
    [
        (0.0034, 0.0046, False),
        (0, 0.004, True),
        (0, 0.005, True),
        (0, 0.0051, False),
        (0, 0.008, False),
        (0, 0.013, False),
        (0.018, 0, False),
        (0.0051, 0.001, False),
    ],
)
@pytest.mark.parametrize("goal_z", [-0.081, -0.079, -0.0484])
def test_pose_recheck_uses_same_3d_limit_at_all_heights(
    station, monkeypatch, dx, dz, accepted, goal_z
):
    config, calls, _, poses = station
    reading = poses["right"]
    reading["state"]["gripper_position_rad"] = 5

    def state(t, _command):
        return dict(
            reading["state"],
            observed_at_s=t,
            joint_velocities_rad_s=[0] * 6,
            tcp_xyz_m=[0.12 - dx, 0.27, goal_z - dz],
        )

    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        methods, _ = _short_move_rpc(monkeypatch, env, reading, state)
        out = env.command(
            "right",
            reading,
            "move_interpolated_pose",
            xyz=[0.12, 0.27, goal_z],
            quaternion_xyzw=[0, 0, 0, 1],
        )
        recoverable = dz != 0.013 and dx != 0.018
        assert out["status"] == (
            "completed_within_tolerance"
            if accepted
            else "stationary_partial"
            if recoverable
            else "not_reached"
        )
        assert out["ok"] == accepted
        assert env.allow_motion == recoverable
        assert methods.count("env.move_interpolated_pose") == 1
        assert methods.count("env.acknowledge_unsettled") == int(recoverable)
    assert not calls


@pytest.mark.parametrize(
    "case",
    ["return", "dual", "fallback", "denied", "hover", "loaded", "disabled", "hold"],
)
def test_return_prefers_short_equivalent_wrist_turn(station, monkeypatch, case):
    config, calls, _, poses = station
    dual = case == "dual"
    side = "left" if dual else "right"
    previews = []
    confirmations = []
    # Measured pose just after release and retreat in the 23:50 episode.
    start = Rotation.from_euler("xyz", [-3.109, 0.003, 3.104])
    requested = Rotation.from_euler("xyz", [3.1416, 0, 0])
    with closing(
        ArxStation(config, "dual" if dual else side, "task", allow_motion=True)
    ) as env:
        env.parallel_jaw_symmetry = case != "disabled"
        current = env.coordinates.world_position(np.array([0.2255, 0.1788, -0.0224]))
        pose = env.wrist_pose(side, current, start.as_matrix())
        poses[side]["state"].update(
            tcp_xyz_m=pose["xyz"],
            tcp_quaternion_xyzw=pose["quaternion_xyzw"],
            gripper_position_rad=2.8 if case == "loaded" else 5,
        )
        client = env.clients[side]
        original = client.call

        def call(name, **params):
            if name != "preview_interpolated_pose":
                return original(name, **params)
            assert not calls and not confirmations
            previews.append(params)
            if (case == "fallback" and len(previews) == 1) or (
                case == "hover" and len(previews) <= 2
            ):
                return {"status": "ik_rejected", "failed_segment": 3}
            if case == "denied":
                return {"status": "joint_limit"}
            return {"status": "prepared"}

        monkeypatch.setattr(client, "call", call)
        with _toolkit(
            env, confirm_move_fn=lambda prompt: confirmations.append(prompt) is None
        ) as tk:
            if case == "hover":
                monkeypatch.setattr(
                    tk._primitives, "_matched_top", lambda target: -0.1184
                )
            target = [0.2, 0.15, 0.02]
            out = tk._primitives.move_to(
                xyz=target,
                arm=side,
                orientation_rpy=None if case == "hold" else [3.1416, 0, 0],
            ).data
            tools = []
            for preview in previews:
                wrist = Rotation.from_quat(preview["quaternion_xyzw"]).as_matrix()
                tools.append(
                    Rotation.from_matrix(env.bases[side][:3, :3] @ wrist @ env.axes)
                )
            if case in {"loaded", "disabled", "hold"}:
                assert len(previews) == 1 and "reason" not in out
                expected = start if case == "hold" else requested
                assert (tools[0].inv() * expected).magnitude() < 1e-8
                return
            assert np.rad2deg((start.inv() * tools[0]).magnitude()) == pytest.approx(
                2.858, abs=0.01
            )
            np.testing.assert_allclose(
                tools[0].as_matrix(),
                requested.as_matrix() @ np.diag([-1, -1, 1]),
                atol=1e-8,
            )
            if case == "denied":
                assert len(previews) == 1 and out["error"] == "joint_limit"
                assert (
                    "flipped joint_limit" in out["reason"]
                    and not calls
                    and not confirmations
                )
                return
            if case == "hover":
                assert len(previews) == 3 and not calls and not confirmations
                (action,) = json.loads(out["reason"].split("execute_actions ", 1)[1])[
                    "actions"
                ]
                assert action["xyz"] == [20, 15, -4.84]
                suggested = Rotation.from_euler("xyz", action["orientation_rpy"])
                assert (tools[2].inv() * suggested).magnitude() < 0.002
                assert (tools[0].inv() * tools[2]).magnitude() < 1e-8
                return
            assert len(calls) == len(confirmations) == 1
            assert calls[0][2] == previews[-1] and out["status"] == "ok"
            actual = previews[-1]
            center = actual["xyz"] + Rotation.from_quat(
                actual["quaternion_xyzw"]
            ).apply(env.offset)
            np.testing.assert_allclose(
                env.bases[side][:3, :3] @ center + env.bases[side][:3, 3],
                env.coordinates.world_position(np.array(target)),
                atol=1e-8,
            )
            if case == "fallback":
                assert len(previews) == 2 and "reason" not in out
                assert (tools[1].inv() * requested).magnitude() < 1e-8
            else:
                assert len(previews) == 1 and out["reason"] == "parallel_jaw_flip"


@pytest.mark.parametrize(
    "case", ["held", "pure_turn", "disabled", "rejected", "declined"]
)
def test_transport_resolves_equivalent_target_once(station, monkeypatch, case):
    config, calls, _, poses = station
    reading = poses["right"]
    prompts = []
    previews = []
    start = Rotation.from_euler("xyz", [-3.119, 0.011, 3.123])
    with closing(ArxStation(config, "right", "task", allow_motion=True)) as env:
        env.parallel_jaw_symmetry = case != "disabled"
        xyz = env.coordinates.world_position(np.array([0.2097, 0.1689, -0.0511]))
        pose = env.wrist_pose("right", xyz, start.as_matrix())
        reading["state"].update(
            tcp_xyz_m=pose["xyz"],
            tcp_quaternion_xyzw=pose["quaternion_xyzw"],
            gripper_position_rad=5.0,
        )
        client = env.clients["right"]
        original = client.call

        def call(name, **kw):
            if name == "set_gripper":
                return {
                    "status": "stationary_contact",
                    "command_sent": True,
                    "ok": True,
                    "control": reading["control"],
                    "feedback": dict(reading["state"], gripper_position_rad=3.01),
                }
            if name == "preview_interpolated_pose":
                previews.append(kw)
                return {"status": "ik_rejected" if case == "rejected" else "prepared"}
            return original(name, **kw)

        monkeypatch.setattr(client, "call", call)
        with _toolkit(
            env,
            confirm_move_fn=lambda msg: (
                prompts.append(msg) or case != "declined" or "set_gripper" in msg
            ),
        ) as tk:
            prim = tk._primitives
            assert prim.set_gripper(0).data["reason"] == "opening_differs"
            reading["state"]["gripper_position_rad"] = 2.855
            prompts.clear()
            target = None if case == "pure_turn" else [0.21, 0.17, 0]
            out = prim.move_to(xyz=target, orientation_rpy=[3.1416, 0, 0]).data
            tilts = env.motion.transport_tilts_deg if case == "rejected" else []
            assert len(previews) == 1 + len(tilts)
            cmd = previews[0]
            wrist = Rotation.from_quat(cmd["quaternion_xyzw"])
            turn = (
                start.inv() * Rotation.from_matrix(wrist.as_matrix() @ env.axes)
            ).magnitude()
            if case in {"pure_turn", "disabled"}:
                assert np.rad2deg(turn) > 175 and "reason" not in out
            else:
                assert np.rad2deg(turn) == pytest.approx(1.796, abs=0.01)
                np.testing.assert_allclose(
                    cmd["xyz"] + wrist.apply(env.offset), target, atol=1e-8
                )
            if case == "rejected":
                # Every tilt keeps the same jaw branch and the requested TCP.
                for attempt, angle in zip(previews[1:], tilts, strict=True):
                    tilted = Rotation.from_quat(attempt["quaternion_xyzw"])
                    delta = (wrist.inv() * tilted).magnitude()
                    assert np.rad2deg(delta) == pytest.approx(angle, abs=0.001)
                    np.testing.assert_allclose(
                        attempt["xyz"] + tilted.apply(env.offset), target, atol=1e-8
                    )
                assert out["error"] == "ik_rejected" and not calls and not prompts
            elif case == "declined":
                assert out["error"] == "operator_cancelled" and not calls
            else:
                assert len(calls) == len(prompts) == 1 and calls[0][2] == cmd
                if case == "held":
                    assert out["reason"] == "parallel_jaw_flip"


@pytest.mark.parametrize(
    "case",
    [
        "direct",
        "near",
        "left",
        "explicit",
        "holding",
        "away",
        "low",
        "fallback",
        "unreachable",
        "far",
        "cancel",
    ],
)
def test_return_uses_this_arms_initial_pose_in_one_move(station, monkeypatch, case):
    config, calls, _, poses = station
    prompts = []
    previews = []
    dual = case == "left"
    side = "left" if dual else "right"
    start = Rotation.from_euler("xyz", [2.406, 0.025, 1.575])
    current = Rotation.from_euler("xyz", [3.126, 0.007, 0.033])
    origin = np.array([0.1357, 0.0528, 0.0553])
    with closing(
        ArxStation(config, "dual" if dual else side, "task", allow_motion=True)
    ) as env:

        def set_pose(xyz, rotation):
            wrist = env.wrist_pose(
                side,
                env.coordinates.world_position(np.array(xyz)),
                rotation.as_matrix(),
            )
            poses[side]["state"].update(
                tcp_xyz_m=wrist["xyz"],
                tcp_quaternion_xyzw=wrist["quaternion_xyzw"],
                gripper_position_rad=2.8 if case == "holding" else 5,
            )

        set_pose(origin, start)
        with _toolkit(
            env, confirm_move_fn=lambda msg: prompts.append(msg) or case != "cancel"
        ) as tk:
            set_pose(
                origin
                if case == "away"
                else [0.208, 0.1691, -0.081 if case == "low" else -0.0797],
                current,
            )
            client = env.clients[side]
            original = client.call

            def call(name, **kw):
                if name != "preview_interpolated_pose":
                    return original(name, **kw)
                previews.append(kw)
                if case == "unreachable" or (case == "fallback" and len(previews) == 1):
                    return {"status": "ik_rejected"}
                return {"status": "prepared"}

            monkeypatch.setattr(client, "call", call)
            target = {
                "direct": origin.tolist(),
                "fallback": [0.08, 0.05, 0.06],
                "far": [0.05, 0.25, 0],
            }.get(case, [0.10, 0.05, 0.05])
            explicit = [3.1416, 0, 0.15] if case == "explicit" else None
            out = tk._primitives.move_to(
                xyz=target, arm=side, orientation_rpy=explicit
            ).data
            assert len(previews) == (2 if case == "fallback" else 1)
            if case == "unreachable":
                assert out["error"] == "ik_rejected" and not calls and not prompts
                return
            if case == "cancel":
                assert out["error"] == "operator_cancelled" and not calls
                return
            assert len(calls) == len(prompts) == 1 and calls[0][2] == previews[-1]
            cmd = previews[-1]
            wrist = Rotation.from_quat(cmd["quaternion_xyzw"])
            tool = Rotation.from_matrix(
                env.bases[side][:3, :3] @ wrist.as_matrix() @ env.axes
            )
            center = cmd["xyz"] + wrist.apply(env.offset)
            np.testing.assert_allclose(
                env.bases[side][:3, :3] @ center + env.bases[side][:3, 3],
                env.coordinates.world_position(np.array(target)),
                atol=1e-8,
            )
            if case in {"direct", "near", "left", "fallback"}:
                assert (start.inv() * tool).magnitude() < 1e-8
                assert (
                    "start_orientation_restored" in out["reason"]
                    and out["reason"] in prompts[0]
                )
            else:
                expected = (
                    current
                    if explicit is None
                    else Rotation.from_euler("xyz", explicit)
                )
                assert (expected.inv() * tool).magnitude() < 1e-8
                assert "reason" not in out


@pytest.mark.parametrize("arm", ["right", "dual"])
def test_cropped_circular_rim_center_and_depth(station, arm):
    config, calls, views, _ = station
    camera = views["head"]
    camera["intrinsics"].update(fx=200, fy=200, cx=32, cy=24)
    cfg_path = config.with_name("station.yaml")
    cfg = yaml.safe_load(cfg_path.read_text())
    transform = np.diag([1.0, -1.0, -1.0, 1.0])
    transform[2, 3] = 0.506
    cfg["cameras"]["head"]["parent_from_camera"] = transform.tolist()
    cfg_path.write_text(yaml.safe_dump(cfg))
    row, col = np.indices((48, 64))
    # Centre just outside the right edge. Visible pixels cover about 150 degrees.
    radius = np.hypot(col - 66, row - 24)
    mask = radius <= 22
    _set_depth(camera, np.where(radius >= 20, 0.48, 0.5))
    detection = SimpleNamespace(found=True, mask=mask, box=None)
    sam = SimpleNamespace(segment=lambda *a, **kw: detection)
    with _episode(config, arm, allow_motion=False, sam3_client=sam) as (_, tk):
        tk.initial_observation()
        seg = ("segment", {"prompt": "blue dish"})
        first = tk.execute_tool(*seg)
        bp = ("back_project", {"mask_id": first.data["mask_id"]})
        for result in [
            first,
            tk.execute_tool(*bp),
            *tk.execute_readonly_batch([seg, bp]),
        ]:
            assert result.data["mask_edges"] == ["right"]
            assert result.data["center_method"] == "circular_rim"
            np.testing.assert_allclose(
                result.data["world_xyz"],
                [8.16, 30 if arm == "right" else 0, -17.4],
                atol=0.12,
            )
        filtered = tk.execute_tool("back_project", {**bp[1], "z_range_cm": [-18, -15]})
        assert "center_method" not in filtered.data
        assert filtered.data["world_xyz"][0] < 7
    assert not calls


@pytest.mark.parametrize("case", ["short_arc", "no_bed", "rectangle", "flat"])
def test_unreliable_rim_keeps_visible_median(station, case):
    from robots.rl.envs.real_arx import RealArxRLPrimitives

    config, calls, _, _ = station
    x, y = np.mgrid[-0.10:0.01:0.002, -0.10:0.10:0.002]
    radius = np.maximum(abs(x), abs(y)) if case == "rectangle" else np.hypot(x, y)
    mask = radius <= 0.09
    z = np.where(radius >= 0.085, 0.027, 0.006)
    if case == "short_arc":
        z[abs(y) > 0.05] = 0.006
    elif case == "no_bed":
        mask &= radius > 0.035
    elif case == "flat":
        z[:] = 0.006
    samples = np.stack([x, y, z], axis=-1)[mask]
    with closing(ArxStation(config, "right", "task")) as env:
        prim = RealArxRLPrimitives(env=env, check_cancelled=lambda: None)
        metadata = {}
        points, center = prim._mask_surface_sample(samples, metadata)
        np.testing.assert_allclose(center, np.median(points, axis=0))
        assert "center_method" not in metadata
    assert not calls


@pytest.mark.parametrize(
    "case",
    [
        "lift",
        "incremental",
        "explicit",
        "left",
        "override",
        "failed",
        "missing_margin",
        "unloaded",
        "slip",
        "token",
        "down",
        "near_surface",
        "disabled",
        "other_error",
        "cancel",
    ],
)
def test_transport_tilt_after_ik_rejection(station, monkeypatch, case):
    config, _, _, poses = station
    side = "left" if case == "left" else "right"
    previews, sent = [], []
    with _episode(config, "dual") as (env, tk):
        robot = tk._primitives
        pose = poses[side]
        down = np.diag([1.0, -1.0, -1.0])
        xyz = np.array([0.16, 0.16 if side == "left" else -0.16, -0.13])
        target = xyz + [0, 0, 0.18]
        state = pose["state"]

        def set_pose(point, tool):
            params = env.wrist_pose(side, env.coordinates.world_position(point), tool)
            state.update(
                tcp_xyz_m=params["xyz"], tcp_quaternion_xyzw=params["quaternion_xyzw"]
            )

        def rpc(method, **kwargs):
            params = kwargs.get("kwargs", {})
            if method == "env.observe":
                return pose
            if method == "env.preview_interpolated_pose":
                assert params["token"] == pose["control"]["token"]
                previews.append(params)
                if case == "other_error":
                    return {"status": "joint_limit"}
                if len(previews) == 1 or case == "failed":
                    return {"status": "ik_rejected"}
                if case == "missing_margin":
                    return {"status": "prepared"}
                return {
                    "status": "prepared",
                    "goal_joint_margin_deg": 1 if len(previews) == 2 else 5,
                }
            status = "completed"
            if method == "env.set_gripper":
                if params["mode"] == "close":
                    status = "stationary_contact"
                    state["gripper_position_rad"] = 2.8
                else:
                    state["gripper_position_rad"] = 5.0
            else:
                assert method == "env.move_interpolated_pose"
                sent.append(params)
                state.update(
                    tcp_xyz_m=params["xyz"],
                    tcp_quaternion_xyzw=params["quaternion_xyzw"],
                )
            return {
                "ok": True,
                "status": status,
                "command_sent": True,
                "feedback": state.copy(),
                "control": pose["control"],
            }

        monkeypatch.setattr(env.clients[side].rpc, "call", rpc)
        set_pose(xyz, down)
        state["gripper_position_rad"] = 5.0
        if case != "unloaded":
            robot.set_gripper(0, arm=side)
        if case == "slip":
            state["gripper_position_rad"] += 0.3
        if case == "token":
            pose["control"] = {"ready": True, "token": "changed"}
        if case == "down":
            set_pose(target + [0, 0, 0.04], down)
        if case == "near_surface":
            target[0] += 0.06
        if case == "disabled":
            env.motion.transport_tilts_deg = []
        if case == "cancel":
            robot._confirm_move_fn = lambda prompt: False
        explicit = [np.pi, 0.0, 0.0] if case == "explicit" else None
        out = robot.move_to(xyz=target, arm=side, orientation_rpy=explicit).data
        if case not in {"lift", "left", "override", "explicit", "incremental"}:
            assert out["status"] == "error" and not sent
            expected = {"failed": 5, "missing_margin": 5, "cancel": 3}
            assert len(previews) == expected.get(case, 1)
            return
        assert len(previews) == 3
        if case == "explicit":
            assert (
                out["error"] == "ik_rejected"
                and "Transport IK preview passed" in out["reason"]
            )
            assert not sent
            rpy = json.loads(
                out["reason"].split("orientation_rpy=")[1].split(" rad")[0]
            )
            out = robot.move_to(xyz=target, arm=side, orientation_rpy=rpy).data
            assert len(previews) == 4
        else:
            assert "transport_tilt" in out["reason"]
        assert out["status"] == "ok" and len(sent) == 1
        actual, tool = robot._pose(side, pose)
        np.testing.assert_allclose(env.coordinates.points(actual), target, atol=1e-8)
        assert np.rad2deg(np.arccos(-tool[2, 2])) == pytest.approx(8, abs=0.06)
        assert tool[1, 2] * xyz[1] < 0
        # A horizontal carry keeps the selected orientation despite measured drift.
        set_pose(target, Rotation.from_euler("x", 0.01).as_matrix() @ tool)
        across = target + [0.02, 0, -0.0011 if case == "incremental" else 0]
        robot.move_to(xyz=across, arm=side)
        np.testing.assert_allclose(robot._pose(side, pose)[1], tool, atol=1e-8)
        # A descent restores the original orientation unless explicitly overridden.
        override = [np.pi, 0.0, 0.25] if case == "override" else None
        # A 6 mm drop is smaller than the endpoint recheck tolerance. Two
        # 1.1 mm drops while translating also cross the 2 mm motion threshold.
        delta = (
            [0.01, 0, -0.0011]
            if case == "incremental"
            else [0, 0, -0.006 if case == "lift" else -0.05]
        )
        before = len(previews)
        result = robot.move_to(
            xyz=across + delta, arm=side, orientation_rpy=override
        ).data
        assert len(previews) == before + 1
        expected = (
            Rotation.from_euler("xyz", override).as_matrix() if override else down
        )
        np.testing.assert_allclose(robot._pose(side, pose)[1], expected, atol=1e-8)
        assert ("transport_orientation_restored" in result.get("reason", "")) == (
            override is None
        )
        assert side not in robot._transport
        assert len(sent) == 3
