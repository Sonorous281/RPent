# Real-Franka Deployment Scripts (`tools/rl/real_franka`)

Sanitized, ready-to-use shell wrappers for serving `Qwen3.8-27B` `rua-r1` RL checkpoints (or `Base`) via TP=4 SGLang and running zero-shot single-arm or dual-arm Franka Research 3 + Robotiq 2F-85 trials under the unified **`rua-r1` 128K TTS eval protocol** (`max_parallel_read_calls=1`, `max_turns=100`, `max_tokens=8192`, `context_window=131072`, `compaction_max_tokens=115000`, `keep=10/4/4`, `temperature=0.6`, `top_p=0.90`, `top_k=20`).

## Scripts

| Script | Runs On | Responsibility |
| :--- | :--- | :--- |
| `launch_sglang_tp4.sh` | GPU Server (A100 / A800 / H100) | Starts SGLang TP=4 (or auto-TP from `--gpus`) with `--dtype bfloat16`, `--enable-cache-report`, `--mamba-full-memory-ratio 1.3`, auto-compatible Mamba cache & CUDA-graph flags (`0.5.12` A100 & `0.5.22+` H100), fast image processor, `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`, and automatic `ninja`/`nvcc` `PATH` wiring for FlashInfer JIT. |
| `start_base_services.sh` | Robot Control PC | Non-invasively starts local Ray Head (`6379`) and SAM3 (`44879`) after a reboot; skips any port already listening. |
| `start_env_server.sh` | Robot Control PC | Safely restarts `robots.dual_franka.env_server` (or `robots.franka.env_server`) on `--port $RPENT_ENV_PORT` and waits for `env.get_env_meta`. |
| `check_status.sh` | Robot Control PC | Read-only check of Ray (`6379`), SAM3 (`44879`), RPC (`18081`), VLM endpoints (`30122`/`30100`), and per-arm `joint_health`. |
| `reset_robot.sh` | Robot Control PC | Opens Robotiq gripper(s) via direct RS-485 (`85 mm`) **before** calling `env.reset()`, then prints `joint_health`. |
| `run_eval.sh` | Robot Control PC | Runs `tools/rl/run_real_franka.py` with `--model <v2-s80\|base>`, `--max-parallel-read-calls 1`, unified default `--max-response-tokens 8192`, `--arm <right\|left\|dual>` (unified `max_turns=100`, `context_window=131072`, `compaction_max_tokens=115000`, `keep=10/4/4`), unified sampling (`T=0.6, top_p=0.90, top_k=20`), and `--reset`. |

## Quickstart

### 1. Serve a V2 RL Checkpoint (or Base) on a GPU Server (4× 80 GB A100/A800/H100)

```bash
# Serve Qwen3.8-27B-V2-Stage1-Step80 on GPUs 4-7 (port 30122)
bash tools/rl/real_franka/launch_sglang_tp4.sh \
  --python /opt/venv/reason/bin/python \
  --model-path /path/to/Qwen3.8-27B-V2-Stage1-Step80 \
  --model-name Qwen3.8-27B-V2-Stage1-Step80 \
  --gpus 4,5,6,7 --port 30122 --dist-port 31122

# (Optional) Serve Qwen3.8-27B-Base on GPUs 0-3 (port 30100, default 128K context)
bash tools/rl/real_franka/launch_sglang_tp4.sh \
  --python /opt/venv/reason/bin/python \
  --model-path /path/to/Qwen3.8-27B \
  --model-name Qwen3.8-27B-Base \
  --gpus 0,1,2,3 --port 30100 --dist-port 31100
```

Forward the model port(s) from the robot control PC over SSH:

```bash
ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -N -L 127.0.0.1:30122:127.0.0.1:30122 <GPU_HOST>
```

### 2. Start Services & Run Trials on the Robot Control PC

```bash
export RPENT_PYTHON_BIN=/path/to/.venv-dual-franka-real/bin/python
export RPENT_RIG_YAML=/path/to/verified_rig.yaml
export SAM3_CHECKPOINT_PATH=/path/to/sam3.pt

# Start Ray + SAM3 (if not already running), start hardware RPC, and run read-only check
bash tools/rl/real_franka/start_base_services.sh
bash tools/rl/real_franka/start_env_server.sh
bash tools/rl/real_franka/check_status.sh

# First-time safety dry run (stops automatically before physical execute_actions)
bash tools/rl/real_franka/run_eval.sh \
  --model v2-s80 --arm right --observe-only \
  --config /path/to/rl_single_right.yaml \
  --task "Pick up the red cube and place it onto the white plate."

# Evaluate RL checkpoint (single right arm, unified 128K TTS defaults: T=0.6, top_p=0.90, top_k=20, 8192 tok/turn, max_turns=100)
bash tools/rl/real_franka/run_eval.sh \
  --model v2-s80 --arm right --reset \
  --config /path/to/rl_single_right.yaml \
  --task "Pick up the red cube and place it onto the white plate."

# Evaluate dual-arm (mount-midpoint General Frame; pass --confirm on first trial)
bash tools/rl/real_franka/run_eval.sh \
  --model v2-s80 --arm dual --reset --confirm \
  --config /path/to/rl_dual.yaml \
  --task "Hand over the cube from the right arm to the left arm."

# Evaluate Base model (unified 8192 tok/turn default; override with --max-response-tokens if needed)
bash tools/rl/real_franka/run_eval.sh \
  --model base --arm right --reset \
  --config /path/to/rl_single_right.yaml \
  --task "Pick up the red cube and place it onto the white plate."
```

See [`robots/rl/REAL_FRANKA_GUIDE.md`](../../../robots/rl/REAL_FRANKA_GUIDE.md) for full calibration, kinematics, and troubleshooting details.
