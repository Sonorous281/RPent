#!/usr/bin/env python3
"""9-environment simulation evaluation orchestrator for OpenAI Codex models (no SGLang required).

Evaluates Codex-subscription models (e.g. ``gpt-6-astra``, ``gpt-6.3-astra``) across the
frozen 9-environment, 2,465-episode (2,464 valid) zero-leakage RPent ``rua-r1`` suite:
    libero (200) -> liberopro (780) -> metaworld (275) -> maniskill (220) -> robopaint (30)
    -> robotwin (250) -> robolab (240) -> robodojo (270) -> robouniverse (200)

Locked protocol defaults (aligned with RPent ``rua-r1`` / ``harness-v2-rl``):
- ``--effort xhigh``
- ``--max-output-tokens 8192`` (single-turn output > 8192 fails episode as ``response_truncated``)
- Per-environment ``max_turns``: ``100`` across all 9 simulation environments (aligned with ``robots/rl/envs/registry.py``)
- Strict single-tool-per-turn RPent protocol (``max_actions_per_call=4``,
  ``max_parallel_read_calls=1``, ``max_output_retries=1``, ``enforce_seen_views=False``)
- Codex native harness & default context compaction (``272k / ~258k`` for Astra)

Supports two deployment modes (hardware-agnostic):
1. Local GPU host mode (default): sequentially manages one SimPool at a time using
   ``--config-dir <dir>`` (containing your machine-adapted ``simpool_<env>.yaml`` files),
   reusing one warm LIBERO pool for ``libero`` -> ``liberopro`` and cleanly tearing down
   workers/MPS/semaphores between pool groups.
2. Remote / SSH-tunneled SimPool mode (``--remote-sim-url http://127.0.0.1:<port>``):
   connects directly to an already-running or SSH-forwarded SimPool for one selected
   environment (ideal when running ``codex`` on a laptop while simulators run on a GPU server).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

EVAL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = EVAL_ROOT.parent
BENCH_DIR = EVAL_ROOT / "benchmarks" / "tier1"
CONFIG_DIR = EVAL_ROOT / "configs"
SCRIPTS_DIR = EVAL_ROOT / "scripts"

STAGE = Path(os.environ.get("RPENT_EVAL_STAGE", "/dev/shm/rpent_eval"))
SERVE_HOST_PY = Path(os.environ.get("RPENT_SERVE_PYTHON", sys.executable))
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("RPENT_EVAL_OUTPUT_ROOT", "./eval_runs"))

ENV_SPECS: dict[str, dict[str, Any]] = {
    "libero": {
        "benchmark": "libero_200.jsonl",
        "config": "simpool_liberopro.yaml",
        "pool_group": "libero",
        "sim_key": "libero",
        "port": 28561,
        "max_turns": 100,
        "expected": 200,
        "min_valid": 200,
        "extra_health_urls": [],
    },
    "liberopro": {
        "benchmark": "liberopro_780.jsonl",
        "config": "simpool_liberopro.yaml",
        "pool_group": "libero",
        "sim_key": "libero",
        "port": 28561,
        "max_turns": 100,
        "expected": 780,
        "min_valid": 780,
        "extra_health_urls": [],
    },
    "metaworld": {
        "benchmark": "metaworld_275.jsonl",
        "config": "simpool_metaworld.yaml",
        "pool_group": "metaworld",
        "sim_key": "metaworld",
        "port": 28565,
        "max_turns": 100,
        "expected": 275,
        "min_valid": 275,
        "extra_health_urls": [],
    },
    "maniskill": {
        "benchmark": "maniskill_220.jsonl",
        "config": "simpool_maniskill.yaml",
        "pool_group": "maniskill",
        "sim_key": "maniskill",
        "port": 28567,
        "max_turns": 100,
        "expected": 220,
        "min_valid": 220,
        "extra_health_urls": [],
    },
    "robopaint": {
        "benchmark": "robopaint_30.jsonl",
        "config": "simpool_robopaint.yaml",
        "pool_group": "robopaint",
        "sim_key": "robopaint",
        "port": 28566,
        "max_turns": 100,
        "expected": 30,
        "min_valid": 30,
        "extra_health_urls": ["http://127.0.0.1:28569/health"],
    },
    "robotwin": {
        "benchmark": "robotwin_250.jsonl",
        "config": "simpool_robotwin.yaml",
        "pool_group": "robotwin",
        "sim_key": "robotwin",
        "port": 28562,
        "max_turns": 100,
        "expected": 250,
        "min_valid": 249,
        "extra_health_urls": [],
    },
    "robolab": {
        "benchmark": "robolab_240.jsonl",
        "config": "simpool_robolab.yaml",
        "pool_group": "robolab",
        "sim_key": "robolab",
        "port": 28564,
        "max_turns": 100,
        "expected": 240,
        "min_valid": 240,
        "extra_health_urls": [],
    },
    "robodojo": {
        "benchmark": "robodojo_270.jsonl",
        "config": "simpool_robodojo.yaml",
        "pool_group": "robodojo",
        "sim_key": "robodojo",
        "port": 28563,
        "max_turns": 100,
        "expected": 270,
        "min_valid": 270,
        "extra_health_urls": [],
    },
    "robouniverse": {
        "benchmark": "robouniverse_200.jsonl",
        "config": "simpool_robouniverse.yaml",
        "pool_group": "robouniverse",
        "sim_key": "robouniverse",
        "port": 28568,
        "max_turns": 100,
        "expected": 200,
        "min_valid": 200,
        "extra_health_urls": [],
    },
}

DEFAULT_ENV_ORDER = (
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


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [codex_eval] {msg}", flush=True)


def http_get_json(url: str, timeout: float = 5.0) -> tuple[bool, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as resp:
            if resp.status != 200:
                return False, f"HTTP {resp.status}"
            body = resp.read().decode("utf-8", errors="ignore")
            try:
                return True, json.loads(body)
            except json.JSONDecodeError:
                return True, body
    except Exception as exc:
        return False, str(exc)


def wait_http_ok(
    url: str,
    *,
    timeout_s: float = 1800.0,
    label: str = "SimPool",
    pid_file: Path | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_log = 0.0
    while time.monotonic() < deadline:
        if pid_file is not None and pid_file.is_file():
            try:
                pid = int(pid_file.read_text().strip())
                os.kill(pid, 0)
            except (ValueError, ProcessLookupError):
                raise RuntimeError(
                    f"{label} process exited prematurely before becoming ready!"
                )
        ok, payload = http_get_json(url, timeout=5.0)
        if ok and isinstance(payload, dict) and payload.get("ok") is not False:
            log(
                f"READY ({label}): {url} -> workers={payload.get('workers_total')} "
                f"idle={payload.get('workers_idle')}"
            )
            return payload
        now = time.monotonic()
        if now - last_log >= 20.0:
            log(f"Waiting for {label} ({url})... status={str(payload)[:160]}")
            last_log = now
        time.sleep(5.0)
    raise TimeoutError(f"Timed out waiting for {label}: {url}")


def read_simpool_config_meta(cfg_path: Path, sim_key: str) -> tuple[int | None, int | None]:
    """Read ``port`` and ``workers`` from a SimPool YAML without requiring PyYAML."""
    lines = cfg_path.read_text(encoding="utf-8").splitlines()
    in_sim = False
    port: int | None = None
    workers: int | None = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(f"{sim_key}:"):
            in_sim = True
            continue
        if in_sim:
            if line and not line.startswith(" "):
                break
            if stripped.startswith("port:"):
                try:
                    port = int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif stripped.startswith("workers:"):
                try:
                    workers = int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    pass
    return port, workers


def count_completed(output_dir: Path) -> int:
    ep_dir = output_dir / "episodes"
    if not ep_dir.is_dir():
        return 0
    return sum(
        1 for p in ep_dir.iterdir() if p.is_dir() and (p / "trajectory.json").is_file()
    )


def _kill_matching_processes(patterns: list[str], sig: int) -> None:
    """Safely signal processes matching any pattern without signaling self or parent."""
    my_pid = os.getpid()
    parent_pid = os.getppid()
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True)
    except Exception:
        return
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid in (my_pid, parent_pid):
            continue
        cmdline = parts[1]
        if any(pat in cmdline for pat in patterns):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass


def teardown_simpool(pid_file: Path | None = None, *, stage_dir: Path = STAGE) -> None:
    """Cleanly stop locally managed serve.py, all 9-env simulator/perception/reward workers, MPS, and Isaac semaphores."""
    log("Tearing down local SimPool...")
    if pid_file is not None and pid_file.is_file():
        try:
            pid = int(pid_file.read_text().strip())
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            time.sleep(4.0)
            try:
                os.killpg(os.getpgid(pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
        except Exception:
            pass
        pid_file.unlink(missing_ok=True)

    patterns = [
        f"{stage_dir}/repos/RPent/tools/rl/serve.py",
        str(REPO_ROOT / "tools" / "rl" / "serve.py"),
        f"{stage_dir}/envs/sam3/bin/python",
        f"{stage_dir}/envs/libero/bin/python",
        f"{stage_dir}/envs/metaworld/bin/python",
        f"{stage_dir}/envs/maniskill/bin/python",
        f"{stage_dir}/envs/robopaint/bin/python",
        f"{stage_dir}/envs/robopaint-reward/bin/python",
        f"{stage_dir}/envs/robotwin/bin/python",
        f"{stage_dir}/envs/robolab/bin/python",
        f"{stage_dir}/envs/robodojo/bin/python",
        "robots.rl.pool.worker",
        "robots.rl.pool.server",
        "curobo_server",
        "sam3_server",
        "robopaint_reward_server",
        "AgentArk.x86_64",
    ]
    for sig in (signal.SIGTERM, signal.SIGKILL):
        _kill_matching_processes(patterns, sig)
        time.sleep(2.0)

    for mps_pipe in Path("/tmp").glob("nvidia-mps-gpu*"):
        env = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": str(mps_pipe)}
        subprocess.run(
            ["nvidia-cuda-mps-control"],
            input="quit\n",
            text=True,
            env=env,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    _kill_matching_processes(["nvidia-cuda-mps"], signal.SIGKILL)
    subprocess.run(
        "rm -f /dev/shm/sem.carbonite-* /dev/shm/carbonite-* /dev/shm/sem.carb-RStringInternals-* /dev/shm/carb-RStringInternals-* 2>/dev/null || true",
        shell=True,
        check=False,
    )


def start_simpool(
    env_name: str,
    *,
    config_dir: Path,
    serve_python: Path,
    stage_dir: Path = STAGE,
) -> tuple[Path, str, int | None]:
    spec = ENV_SPECS[env_name]
    cfg_path = config_dir / spec["config"]
    if not cfg_path.is_file():
        cfg_path = CONFIG_DIR / spec["config"]
    assert cfg_path.is_file(), f"Missing SimPool config: {cfg_path}"
    cfg_port, cfg_workers = read_simpool_config_meta(cfg_path, spec["sim_key"])
    port = cfg_port or int(spec["port"])
    sim_url = f"http://127.0.0.1:{port}"

    log_dir = stage_dir / "logs"
    pid_dir = stage_dir / "pids"
    log_dir.mkdir(parents=True, exist_ok=True)
    pid_dir.mkdir(parents=True, exist_ok=True)
    if env_name == "robopaint":
        (stage_dir / "tmp_robopaint").mkdir(parents=True, exist_ok=True)

    pool_group = str(spec["pool_group"])
    serve_log = log_dir / f"serve_codex_{pool_group}.log"
    pid_file = pid_dir / f"serve_codex_{pool_group}.pid"

    staged_serve = stage_dir / "repos" / "RPent" / "tools" / "rl" / "serve.py"
    serve_script = (
        staged_serve if staged_serve.is_file() else (REPO_ROOT / "tools" / "rl" / "serve.py")
    )
    py_path_root = (stage_dir / "repos" / "RPent") if staged_serve.is_file() else REPO_ROOT

    env = dict(os.environ)
    for k in (
        "http_proxy",
        "https_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ):
        env.pop(k, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["PYTHONPATH"] = str(py_path_root)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["MALLOC_ARENA_MAX"] = "2"

    cmd = [str(serve_python), "-u", str(serve_script), "--config", str(cfg_path)]
    with serve_log.open("wb") as fh:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_file.write_text(str(proc.pid))
    log(
        f"Started SimPool [{pool_group}] (for {env_name}) PID={proc.pid} "
        f"config={cfg_path} url={sim_url} workers={cfg_workers} log={serve_log}"
    )
    for extra_url in spec.get("extra_health_urls") or ():
        wait_http_ok(
            str(extra_url),
            timeout_s=1800.0,
            label=f"AuxService({env_name})",
            pid_file=pid_file,
        )
    wait_http_ok(
        f"{sim_url}/health",
        timeout_s=1800.0,
        label=f"SimPool({pool_group})",
        pid_file=pid_file,
    )
    return pid_file, sim_url, cfg_workers


def run_codex_env(
    *,
    env_name: str,
    model_name: str,
    effort: str,
    sim_url: str,
    output_dir: Path,
    codex_python: Path,
    codex_bin: str,
    concurrency: int,
    worker_cap: int | None,
    max_output_tokens: int,
    max_turns_override: int | None,
    max_parallel_read_calls: int = 1,
    max_rate_limit_pct: float = 95.0,
    limit: int | None = None,
    max_sweeps: int = 4,
) -> int:
    spec = ENV_SPECS[env_name]
    bench_jsonl = BENCH_DIR / spec["benchmark"]
    assert bench_jsonl.is_file(), f"Missing benchmark file: {bench_jsonl}"
    target = limit if limit is not None else int(spec["expected"])
    min_valid = limit if limit is not None else int(spec.get("min_valid", target))
    max_turns = max_turns_override if max_turns_override is not None else int(spec["max_turns"])
    eff_conc = concurrency
    if worker_cap is not None and worker_cap > 0:
        eff_conc = min(eff_conc, worker_cap)
    if limit is not None:
        eff_conc = min(eff_conc, limit)

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "codex_rollout.log"

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    for sweep in range(1, max_sweeps + 1):
        done_before = count_completed(output_dir)
        if done_before >= min_valid:
            log(f"[{env_name}] Already complete ({done_before}/{target}); skipping.")
            return done_before

        cmd = [
            str(codex_python),
            "-u",
            str(SCRIPTS_DIR / "codex_rollout.py"),
            "--model-name",
            model_name,
            "--effort",
            effort,
            "--codex-bin",
            codex_bin,
            "--sim-url",
            sim_url,
            "--tasks-jsonl",
            str(bench_jsonl),
            "--output-dir",
            str(output_dir),
            "--concurrency",
            str(eff_conc),
            "--max-turns",
            str(max_turns),
            "--max-output-tokens",
            str(max_output_tokens),
            "--max-actions-per-call",
            "4",
            "--max-parallel-read-calls",
            str(max_parallel_read_calls),
            "--max-output-retries",
            "1",
            "--include-jaw-mm",
            "--max-rate-limit-pct",
            str(max_rate_limit_pct),
            "--save-trajectory",
            "--resume",
        ]
        if limit is not None:
            cmd.extend(["--limit", str(limit)])

        log(
            f"[{env_name}] Sweep {sweep}/{max_sweeps}: {done_before}/{target} done, "
            f"model={model_name}, effort={effort}, concurrency={eff_conc}, "
            f"max_turns={max_turns}, max_output_tokens={max_output_tokens}, "
            f"max_parallel_read_calls={max_parallel_read_calls}, log={log_path}"
        )
        t0 = time.monotonic()
        with log_path.open("ab") as fh:
            fh.write(
                f"\n=== SWEEP {sweep} started at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n".encode()
            )
            fh.flush()
            rc = subprocess.run(
                cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, check=False
            ).returncode
        dt = time.monotonic() - t0
        done_after = count_completed(output_dir)
        log(
            f"[{env_name}] Sweep {sweep} exited rc={rc} in {dt:.1f}s -> "
            f"{done_after}/{target} completed"
        )
        if done_after >= min_valid:
            return done_after
        if done_after == done_before and sweep >= 2:
            log(f"[WARN] [{env_name}] No progress on sweep {sweep}; stopping retries.")
            return done_after
        time.sleep(5.0)
    return count_completed(output_dir)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model-name",
        default="gpt-6-astra",
        help="Codex model slug (e.g. gpt-6-astra, gpt-6.3-astra)",
    )
    p.add_argument(
        "--model-tag",
        default=None,
        help="Output folder name under --output-root (default: <model-name>_<effort>)",
    )
    p.add_argument(
        "--effort",
        default="xhigh",
        choices=("low", "medium", "high", "xhigh", "max", "ultra"),
    )
    p.add_argument(
        "--max-output-tokens",
        type=int,
        default=8192,
        help="Per-turn output token truncation cap (default: 8192; 0 disables)",
    )
    p.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Optional global max-turns override (default: 100 across all 9 environments)",
    )
    p.add_argument(
        "--max-parallel-read-calls",
        type=int,
        default=1,
        help="Max parallel readonly calls per turn (default: 1, strict rua-r1 single-tool protocol)",
    )
    p.add_argument(
        "--envs",
        nargs="+",
        default=list(DEFAULT_ENV_ORDER),
        choices=DEFAULT_ENV_ORDER,
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Concurrent episodes (auto-capped by local SimPool worker count)",
    )
    p.add_argument(
        "--max-rate-limit-pct",
        type=float,
        default=95.0,
        help="Pause launching new episodes if 7d subscription usage >= pct",
    )
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument(
        "--config-dir",
        type=Path,
        default=CONFIG_DIR,
        help="Directory containing your machine-adapted simpool_<env>.yaml files",
    )
    p.add_argument(
        "--remote-sim-url",
        default=None,
        help="Skip local SimPool startup and connect directly to this SimPool URL (for 1 env over SSH tunnel)",
    )
    p.add_argument("--codex-bin", default="codex", help="Path to codex CLI binary")
    p.add_argument(
        "--codex-python",
        type=Path,
        default=Path(sys.executable),
        help="Python interpreter with httpx & pydantic for codex_rollout.py",
    )
    p.add_argument(
        "--serve-python",
        type=Path,
        default=SERVE_HOST_PY,
        help="Python interpreter for tools/rl/serve.py in local SimPool mode",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional per-env episode limit (e.g. 2 for smoke test)",
    )
    p.add_argument("--max-sweeps", type=int, default=4)
    p.add_argument(
        "--keep-simpool",
        action="store_true",
        help="Do not tear down the last locally launched SimPool on exit",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.remote_sim_url and len(args.envs) != 1:
        raise SystemExit(
            "--remote-sim-url targets a single SimPool endpoint; specify exactly one environment with --envs <env>."
        )

    model_tag = args.model_tag or f"{args.model_name}_{args.effort}"
    run_root = args.output_root / model_tag
    run_root.mkdir(parents=True, exist_ok=True)
    log(
        f"=== 9-Env Codex Eval Start: model={args.model_name} tag={model_tag} "
        f"effort={args.effort} max_output_tokens={args.max_output_tokens} "
        f"max_parallel_read_calls={args.max_parallel_read_calls} "
        f"envs={args.envs} limit={args.limit} ==="
    )

    active_pool_group: str | None = None
    active_pid_file: Path | None = None
    active_sim_url: str | None = None
    active_workers: int | None = None

    try:
        for idx, env_name in enumerate(args.envs):
            spec = ENV_SPECS[env_name]
            out_dir = run_root / env_name
            target = args.limit if args.limit is not None else int(spec["expected"])
            min_valid = (
                args.limit
                if args.limit is not None
                else int(spec.get("min_valid", target))
            )
            if count_completed(out_dir) >= min_valid:
                log(
                    f"[{env_name}] Already complete ({count_completed(out_dir)}/{target}); skipping."
                )
                continue

            if args.remote_sim_url:
                sim_url = args.remote_sim_url.rstrip("/")
                health = wait_http_ok(
                    f"{sim_url}/health",
                    timeout_s=30.0,
                    label=f"RemoteSimPool({env_name})",
                )
                cfg_workers = int(health.get("workers_total") or 0) or None
            else:
                pool_group = str(spec["pool_group"])
                if active_pool_group != pool_group:
                    teardown_simpool(active_pid_file)
                    active_pid_file, active_sim_url, active_workers = start_simpool(
                        env_name,
                        config_dir=args.config_dir,
                        serve_python=args.serve_python,
                    )
                    active_pool_group = pool_group
                else:
                    log(f"[{env_name}] Reusing already-running SimPool [{pool_group}].")
                assert active_sim_url is not None
                sim_url = active_sim_url
                cfg_workers = active_workers

            done = run_codex_env(
                env_name=env_name,
                model_name=args.model_name,
                effort=args.effort,
                sim_url=sim_url,
                output_dir=out_dir,
                codex_python=args.codex_python,
                codex_bin=args.codex_bin,
                concurrency=args.concurrency,
                worker_cap=cfg_workers,
                max_output_tokens=args.max_output_tokens,
                max_turns_override=args.max_turns,
                max_parallel_read_calls=args.max_parallel_read_calls,
                max_rate_limit_pct=args.max_rate_limit_pct,
                limit=args.limit,
                max_sweeps=args.max_sweeps,
            )
            log(f"[{env_name}] Finished: {done}/{target}")
            sum_cmd = [
                str(args.codex_python),
                str(SCRIPTS_DIR / "summarize_eval.py"),
                "--runs",
                f"{model_tag}={run_root}",
                "--envs",
                env_name,
                "--out-json",
                str(out_dir / "eval_summary.json"),
                "--out-md",
                str(out_dir / "eval_summary.md"),
            ]
            subprocess.run(sum_cmd, check=False)

            if not args.remote_sim_url:
                pool_group = str(spec["pool_group"])
                next_shares_pool = False
                for nxt in args.envs[idx + 1 :]:
                    nxt_spec = ENV_SPECS[nxt]
                    nxt_min = (
                        args.limit
                        if args.limit is not None
                        else int(nxt_spec.get("min_valid", nxt_spec["expected"]))
                    )
                    if count_completed(run_root / nxt) < nxt_min:
                        next_shares_pool = str(nxt_spec["pool_group"]) == pool_group
                        break
                if not next_shares_pool and (not args.keep_simpool or env_name != args.envs[-1]):
                    teardown_simpool(active_pid_file)
                    active_pool_group = None
                    active_pid_file = None
                    active_sim_url = None
                    active_workers = None
    finally:
        if not args.remote_sim_url and not args.keep_simpool and active_pid_file is not None:
            teardown_simpool(active_pid_file)

    final_cmd = [
        str(args.codex_python),
        str(SCRIPTS_DIR / "summarize_eval.py"),
        "--runs",
        f"{model_tag}={run_root}",
        "--envs",
        *args.envs,
        "--out-json",
        str(run_root / "tier1_summary.json"),
        "--out-md",
        str(run_root / "tier1_summary.md"),
    ]
    subprocess.run(final_cmd, check=False)
    log(f"=== 9-Env Codex Eval Complete: {run_root / 'tier1_summary.md'} ===")


if __name__ == "__main__":
    main()
