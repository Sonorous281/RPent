# RPent 9-Environment Simulation Evaluation Standard (`rua-r1`)

Authoritative, deterministic, zero-leakage simulation evaluation suite for **`RUA-R1`** (`RPent` branch `rua-r1`, strictly aligned with the `harness-v2-rl` workflow).

Every released HuggingFace checkpoint (`Qwen3.8-27B` Base, Stage 1 RL `step65`, Stage 2 RL `step120` / `step200`, Stage 3 RL, or any compatible VLM served via OpenAI-compatible SGLang) is evaluated under one locked **128K TTS (`T=0.6, top_p=0.90, top_k=20, 128K/115K, keep=10/4/4, max_turns=100, max_episode_steps=25000`)** specification across **9 embodied manipulation benchmarks (2,465 scheduled / 2,464 valid episodes per model)**.

---

## 1. Directory Layout (Simulation-Only Evaluation Suite)

All nine frozen benchmark manifests (`*.jsonl`) and their SHA-256 + anti-leakage verification metadata (`manifest.json`) are versioned directly under `eval/benchmarks/tier1/`:

```text
eval/
├── README.md                                  # This specification (protocol, all 9 benchmarks, reproduction)
├── EXPERIMENTS.md                             # Official 9-environment evaluation ledger (128K TTS standard)
├── archive/EXPERIMENTS_v1_ctx64k_t10.md       # Archived v1 64K / T=1.0 / keep=6/2/2 4-checkpoint ledger
├── CODEX_EVAL.md                              # Optional Codex subscription eval guide (EN)
├── CODEX_EVAL.zh-CN.md                        # Optional Codex subscription eval guide (ZH)
├── benchmarks/tier1/
│   ├── build_tier1_benchmarks.py              # Deterministic 9-benchmark generator + hard 0-leakage validator
│   ├── manifest.json                          # SHA-256 digests, task/seed specs, anti-leakage checks
│   ├── libero_200.jsonl                       # #1 LIBERO (Std 4 suites, 40 tasks x seeds 40..44 = 200 eps)
│   ├── liberopro_780.jsonl                    # #2 LIBERO-PRO (16 Pro perturb suites, 156 tasks x 5 = 780 eps)
│   ├── robolab_240.jsonl                      # #3 RoboLab-120 (64S / 39M / 17C x seeds 1000, 1001 = 240 eps)
│   ├── robodojo_270.jsonl                     # #4 RoboDojo (54 settings x held-out layout 20..24, seed=0 = 270 eps)
│   ├── robouniverse_200.jsonl                 # #5 RoboUniverse (100 Franka + 100 AgileX from heldout500 = 200 eps)
│   ├── robotwin_250.jsonl                     # #6 RoboTwin 2.0 (50 tasks x 5 official 100000+ seeds = 250 eps)
│   ├── metaworld_275.jsonl                    # #7 MetaWorld MT50 (45 ID unseen mt1_seed=1000 + 5 OOD = 275 eps)
│   ├── maniskill_220.jsonl                    # #8 ManiSkill (22 tasks x unseen seeds 1000..1009 = 220 eps)
│   └── robopaint_30.jsonl                     # #9 RoboPaint OOD (robopaint-test-ood-30-v1: 10S1+10S2+10S3 = 30 eps)
├── configs/
│   ├── simpool_liberopro.yaml                 # Shared by #1 libero & #2 liberopro: GPUs [0..3] 128w + SAM3 [2,3]
│   ├── simpool_metaworld.yaml                 # #7 MetaWorld: GPUs [0..3] 64w MuJoCo EGL + SAM3 [2,3]
│   ├── simpool_maniskill.yaml                 # #8 ManiSkill: GPUs [0..3] 64w SAPIEN Vulkan + SAM3 [2,3]
│   ├── simpool_robopaint.yaml                 # #9 RoboPaint: GPU [3] 24w Unity Xorg + GPU [2] DINOv2/SigLIP reward
│   ├── simpool_robotwin.yaml                  # #6 RoboTwin: GPUs [0..3] 80w + CuRobo [0..3] + SAM3 [2,3]
│   ├── simpool_robolab.yaml                   # #3 RoboLab: Strict isolation GPUs [0,1,2] 30w Isaac + GPU [3] SAM3
│   ├── simpool_robodojo.yaml                  # #4 RoboDojo: Strict isolation GPUs [0,1,2] 18w Isaac + GPU [3] SAM3
│   └── simpool_robouniverse.yaml              # #5 RoboUniverse: Strict isolation GPUs [0,1,2] 42w Isaac + GPU [3] SAM3
└── scripts/
    ├── stage_eval_node.sh                     # Idempotent /dev/shm/rpent_eval staging for all 9 venvs & assets
    ├── start_sglang_tp4.sh                    # TP=4 SGLang (BF16 + FA3 + fast imgproc + NEXTN MTP + mamba=1.3)
    ├── run_tier1_eval.py                      # One-command 9-env sequential orchestrator (--sim-gpus/--sglang-gpus/--resume)
    ├── run_tier1_campaign.sh                  # Multi-model campaign wrapper (Base -> RL checkpoint)
    └── summarize_eval.py                      # Lossless full_messages metric & multi-model comparison generator
```

---

## 2. Locked Simulation Evaluation Protocol (`rua-r1`)

All simulation evaluations (`eval/scripts/run_tier1_eval.py` and `python -m robots.rl.rollout`) MUST follow these exact protocol settings to ensure strict apple-to-apple comparability with `RUA-R1` checkpoints:

### 2.1 Decoding & Serving Parameters

| Parameter | Value | Rule / Rationale |
|---|---:|---|
| `temperature` | `0.6` | **Unified 128K TTS eval default** (sharper, more reliable multi-step manipulation than `1.0`) |
| `top_p` | `0.90` | **Unified 128K TTS eval default** (pairs with `T=0.6` to reduce noisy action drift & turn waste) |
| `top_k` | `20` | **Unified eval default** (do NOT use RL exploration `top_k=-1`) |
| `seed` | `None` | Unseeded evaluation (override optionally via `--seed`) |
| `thinking` | `True` | Reasoning enabled (`<think>...</think>`, `--reasoning-parser qwen3`, Qwen3.8 default `reasoning_effort=xhigh`) |
| `max_tokens` | `8192` | Per-turn completion token budget (`finish_reason="length"` terminates immediately) |
| `context_window` | `131072` | SGLang `--context-length 131072` (eliminates mid-episode memory loss across 100-turn trajectories) |
| `dtype` | `bfloat16` | SGLang `TP=4`, FA3 attention (`--attention-backend fa3 --mm-attention-backend fa3`), fast image processor, `mamba_full_memory_ratio=1.3`, `mamba_radix_cache_strategy=extra_buffer`, `NEXTN` MTP |

### 2.2 Workflow, Tool Protocol & Dynamic Compaction (`rua-r1`)

| Parameter | Value | Rule / Rationale |
|---|---:|---|
| `max_parallel_read_calls` | `1` | Strict single-tool-per-turn workflow (`parallel_tool_calls=false`), matching RL training |
| `max_actions_per_call` | `4` | Up to 4 atomic actions per `execute_actions` call |
| `max_output_retries` | `1` | Up to 1 cumulative schema/tool-syntax correction retry per episode |
| `enforce_seen_views` | `False` | Disabled (strictly matches `harness-v2-rl` RL workflow) |
| `include_jaw_mm` | `True` | Include calibrated parallel-jaw opening in millimetres in robot state |
| `context_management` | `dynamic` | Exact Qwen3.8 HF tokenizer threshold compaction |
| `compaction_max_tokens` | `115000` | Trigger compaction when prompt tokens reach 115,000 (keeps ~16K headroom under 131,072) |
| `keep_messages` | `10` | Retain last 10 logical messages across compaction |
| `keep_recent_images` | `4` | Retain images from the 4 most recent visual messages |
| `keep_recent_thinking` | `4` | Retain `<think>` blocks from the 4 most recent assistant turns |
| `preserve_opening_images` | `True` | Always preserve step-0 opening scene images |

### 2.3 Turn Budgets, Step Caps, Render Quality & 128K KV Concurrency

- `render_quality`: `fast` (matches RL training cameras & resolutions).
- **Unified `max_turns = 100`** (`robots/rl/envs/registry.py` `default_max_turns`) across **all 9 simulation environments** (and all 4 real-robot environments `real_franka`, `real_dual_franka`, `real_arx`, `real_dual_arx`).
- **Unified `max_episode_steps = 25000`** passed to `/sessions/open` (`robotwin` `step_lim` scales to `25000`; `robolab` / `robouniverse` / `robopaint` automatically cap at their native limits via `min`).
- **128K KV Concurrency Sizing (`TP=4` SGLang)**: Under `131072` context and `max_turns=100`, long multi-image episodes reach `60K–110K` tokens while one `TP=4` H100 SGLang instance (`mem_fraction_static=0.85`, `mamba_full_memory_ratio=1.3`) allocates `~1.39M` KV tokens (`449` Mamba slots). Keep per-server concurrency in the **`14–18` sweet spot** (`libero/liberopro: 16`, `robotwin/metaworld/maniskill: 14`, `robopaint/robolab: 16`, `robodojo/robouniverse: 18`) to preserve `>95%` radix prefix cache hit rates and avoid KV eviction thrashing. When scaling on multi-node clusters, shard JSONLs cleanly with 1 dedicated `TP=4` SGLang server per shard rather than raising per-server concurrency past `20`.

---

## 3. All 9 Frozen Simulation Benchmarks & Zero-Leakage Specification

**Always evaluate directly against the 9 committed JSONL files in `eval/benchmarks/tier1/`.** All files are deterministic, SHA-256 locked in `manifest.json`, and hard-checked against RL training splits (`zero_train_overlap_verified: true`).

### 3.1 Master Summary Table (`2,465` Scheduled / `2,464` Valid Episodes per Model)

| # | Benchmark | Robot / Simulator | Manifest File | SHA-256 (12) | Episodes | `max_turns` | Anti-Leakage / OOD Status | Official Primary Metrics |
|---|---|---|---|:---:|---:|---:|---|---|
| 1 | **LIBERO** | Franka single-arm (MuJoCo EGL) | `libero_200.jsonl` | `db9869eb8401` | **200** | `100` | Official `.pruned_init` seeds `40..44` (`libero_10` 50 eps 100% OOD for S1 `step65`; 0 overlap vs `0..39` splits) | Overall 4-Suite SR + per-suite SR (`spatial / object / goal / 10`) |
| 2 | **LIBERO-PRO** | Franka single-arm (MuJoCo EGL) | `liberopro_780.jsonl` | `39a28bebf8bc` | **780** | `100` | **100% OOD zero-leakage** across all 4 perturbation types (`0` overlap vs all LIBERO train splits) | Overall Pro SR + 4-Dim SR (`task / swap / lan / object`) + per-family SR |
| 3 | **RoboLab-120** | Franka single-arm (Isaac Sim 5.0) | `robolab_240.jsonl` | `8007ad063f93` | **240** | `100` | **0 overlap** (eval seeds `1000, 1001` vs train `0..19`) | Overall SR, Official Progress Score (0–100), Simple / Moderate / Complex SR |
| 4 | **RoboDojo** | ARX-X5 dual-arm (Isaac Sim 5.1) | `robodojo_270.jsonl` | `1865bb94071b` | **270** | `100` | **0 overlap** (eval held-out official `layout 20..24`, `seed=0` vs train `layout 0..19`) | Micro SR (54 settings), Official 5-Dim Macro SR & Score (0–100) |
| 5 | **RoboUniverse** | Franka single-arm + AgileX dual-arm (Isaac Sim 5.0) | `robouniverse_200.jsonl` | `103c57e41d70` | **200** | `100` | **100% OOD zero-leakage** (stratified from official `heldout500.csv`; never in S1/S2 RL) | Overall SR, Franka Single-Arm SR (100), AgileX Dual-Arm SR (100) |
| 6 | **RoboTwin 2.0** | Aloha-AgileX dual-arm (SAPIEN + CuRobo) | `robotwin_250.jsonl` | `6dd0897c989a` | **250** *(249 valid)* | `100` | **0 overlap** (official `100000+` feasible seeds vs train `0..1133`; 100% OOD for S1 `step65`) | Overall SR (`249` valid), tasks with >=1 success (`N/50`) |
| 7 | **MetaWorld MT50** | Sawyer single-arm (MuJoCo EGL) | `metaworld_275.jsonl` | `45595909a851` | **275** | `100` | **0 overlap** (45 ID tasks via unseen `mt1_seed=1000` verified `0/50` `rand_vec` overlap + 5 unseen ML45-OOD tasks) | MT50 Macro SR (50 tasks), ML45-ID Unseen-Seed SR (225), ML45-OOD Unseen-Task SR (50) |
| 8 | **ManiSkill** | Panda / SO-100 / WidowX / Dual-Panda (SAPIEN Vulkan) | `maniskill_220.jsonl` | `da286f1b62c4` | **220** | `100` | **0 overlap** (all 22 tasks × unseen seeds `1000..1009` vs train `0..49`) | Overall SR (22 tasks), Single-Arm SR (200), Dual-Arm SR (20) |
| 9 | **RoboPaint OOD** | Painting brush arm (Unity AgentArk + DINOv2/SigLIP) | `robopaint_30.jsonl` | `ae4023326a4d` | **30** | `100` | **100% OOD zero-leakage** (`robopaint-test-ood-30-v1`, audited 0 overlap across hashes/URLs/masks) | Mean Visual Score (0–100), Pass Rate (`>=0.5`), Stage 1 / 2 / 3 breakdowns |

---

### 3.2 Per-Benchmark Exact Task & Seed Specifications

1. **LIBERO (`libero_200.jsonl` — 200 eps)**:
   - All 4 standard LIBERO suites: `libero_spatial` (10), `libero_object` (10), `libero_goal` (10), `libero_10` (10) = **40 tasks** × **5 official `.pruned_init` seeds (`40..44`)** = **200 eps**.
   - *Transparency note*: Standard LIBERO provides exactly 50 official `.pruned_init` initial states (`0..49`) per task (`trial_id = seed % 50`). Seeds `40..44` have `0` overlap with `seeds 0..39` training splits; for early 80-GPU runs, `libero_10` (50 eps) is 100% OOD for Stage 1 (`step65`), while seen suites drew from the official `0..49` pool.
2. **LIBERO-PRO (`liberopro_780.jsonl` — 780 eps)**:
   - All 16 LIBERO-PRO perturbation suites (`{spatial, object, goal, 10} × {_task, _swap, _lan, _object}`) = **156 valid tasks** × **5 seeds (`40..44`)** = **780 eps** (`task: 185, swap: 200, lan: 200, object: 195`; 4 upstream tasks with empty init files are skipped: `libero_spatial_task` t3/t7, `libero_10_task` t2, `libero_10_object` t4).
   - **100% OOD zero-leakage** against all standard and Pro training splits. Note that `libero_200.jsonl + liberopro_780.jsonl` equals the exact 980-episode LIBERO-PRO 20-suite benchmark.
3. **RoboLab-120 (`robolab_240.jsonl` — 240 eps)**:
   - All 120 tasks from `robots/robolab/task_catalog.json` (`64 simple / 39 moderate / 17 complex`) × **2 unseen seeds (`1000, 1001`)** = **240 eps** (`128 simple / 78 moderate / 34 complex`). Training used seeds `0..19` (`0` overlap).
4. **RoboDojo (`robodojo_270.jsonl` — 270 eps)**:
   - All **54 `arx_x5` task settings** (42 official tasks across 5 capability dimensions: `Generalization` 12 base + 12 `*_random` = 24, `Precision` 8, `Long-Horizon` 8, `Memory` 6, `Open` 8) × **5 held-out official deterministic layouts (`seed=0, layout=20..24, random=False`)** = **270 eps**.
   - Every task has `>=30` official layout JSONs under `Assets/Eval_Layout/RoboDojo/arx_x5/0/`; training used `layout 0..19` (`seeds 0..2`), so `layout 20..24` guarantees **0 overlap** even for checkpoints trained on RoboDojo.
5. **RoboUniverse (`robouniverse_200.jsonl` — 200 eps)**:
   - Deterministically sampled from official `splits/heldout500.csv` (`200 Franka + 300 AgileX`) via Hamilton largest-remainder stratification over `original_category_id` (`SEED = 20261209`: `SEED+1` for 100 Franka across 9 skill families, `SEED+2` for 100 AgileX across 7 skill families). **100% OOD** (`0` overlap with `train.jsonl`).
6. **RoboTwin 2.0 (`robotwin_250.jsonl` — 250 scheduled / 249 valid eps)**:
   - All 50 dual-arm tasks × all 5 official `100000+` feasible `demo_randomized` seeds from `robots/robotwin/eval/demo_randomized.json` (`0` overlap vs train seeds `0..1133`).
   - *Known upstream issue*: `robotwin-place_a2b_right-s100005` deterministically raises `exact seed mismatch (requested 100005, got 100006)` in upstream RoboTwin; therefore `249/250` is full valid completion.
7. **MetaWorld MT50 (`metaworld_275.jsonl` — 275 eps)**:
   - **ML45-ID Unseen-Seed (`225` eps)**: All 45 `ML45-train` tasks × 5 unseen initial states generated by `metaworld.MT1(task, seed=1000)` (`mt1_seed=1000, index=0..4`). Cryptographically verified **0/50 `rand_vec` overlap** against training `MT1(task, seed=0)` (`index=0..49`).
   - **ML45-OOD Unseen-Task (`50` eps)**: All 5 held-out OOD tasks (`bin-picking-v3`, `box-close-v3`, `door-lock-v3`, `door-unlock-v3`, `hand-insert-v3`) × 10 seeds (`mt1_seed=0, index=0..9`).
   - Reports **MT50 Macro SR** (unweighted mean across all 50 tasks), **ML45-ID SR (225)**, and **ML45-OOD SR (50)**.
8. **ManiSkill (`maniskill_220.jsonl` — 220 eps)**:
   - All 22 tasks (`20` single-arm across Panda / SO-100 / WidowXAI + `2` dual-arm `TwoRobotPickCube-v1`, `TwoRobotStackCube-v1`) × **10 unseen seeds (`1000..1009`)** = **220 eps** (`0` overlap vs train seeds `0..49`).
9. **RoboPaint OOD (`robopaint_30.jsonl` — 30 eps)**:
   - Official curated OOD evaluation bundle **`robopaint-test-ood-30-v1`**: `10 Stage 1 + 10 Stage 2 + 10 Stage 3` (`seed=2026, max_steps_per_attempt=32`).
   - Audited with `anti_leakage_audit.json` (`0` overlap across reference hashes, mask hashes, source SHA-1s, URLs, and labels vs `robopaint-20261202-v2`).
   - *External asset setup*: The 40 PNG reference/mask images are NOT committed to git. Extract `robopaint-test-ood-30-v1.tar.gz` to `$RPENT_PUBLIC_ROOT/assets/robopaint/robopaint-test-ood-30-v1` (or set `ROBOPAINT_EVAL_DATASET_ROOT=/path/to/robopaint-test-ood-30-v1`).

---

## 4. Hardware Layout & Strict Physical GPU Isolation Rules

On an 8×H100 (80 GB) evaluation node, `run_tier1_eval.py` uses a **4 + 4 GPU split**:
- **4 GPUs for SGLang `TP=4`** (`--sglang-gpus`, default `4,5,6,7`), persistent across all 9 benchmarks (`NCCL_NVLS_ENABLE=0` for container P2P safety).
- **4 Healthy GPUs for 1 SimPool at a time** (`--sim-gpus`, default `0,1,2,3`), with logical slots `[g0, g1, g2, g3]`:
  1. **Isaac Sim Isolation (`robolab`, `robodojo`, `robouniverse`)**: `g0, g1, g2` run **pure Isaac Sim (Vulkan + CUDA MPS)** with **ZERO Xorg and ZERO SAM3**; `g3` runs **pure SAM3**. Never co-locate Isaac Sim with Xorg or SAM3 on the same physical GPU.
  2. **RoboPaint Isolation (`robopaint`)**: `g3` runs headless Xorg `:{100 + g3}` (with `Option "Interactive" "0"`) + `24` Unity workers; `g2` runs the `DINOv2 + SigLIP` reward scorer (`robopaint_reward`). `g0, g1, g2` remain completely Xorg-free.
  3. **Headless EGL/Vulkan Pools (`libero`, `liberopro`, `metaworld`, `maniskill`, `robotwin`)**: Use all 4 `sim_gpus` (`g0..g3`). Adjacent `libero` → `liberopro` reuse one warm LIBERO SimPool automatically.
  4. **Heterogeneous / Fault-Bypass Nodes**: If a node has a GPU whose Vulkan channel is degraded while CUDA/NCCL is healthy, assign that GPU into `--sglang-gpus` and place 4 fully healthy CUDA+Vulkan GPUs in `--sim-gpus` (e.g., `--sglang-gpus 3,5,6,7 --sim-gpus 0,1,2,4`). `run_tier1_eval.py` remaps every `simpool_*.yaml` GPU field automatically.

---

## 5. Step-by-Step Reproduction

### 5.1 Stage All 9 Simulator Venvs & Assets into `/dev/shm/rpent_eval`

```bash
export RPENT_PUBLIC_ROOT=/path/to/shared_root   # contains envs/, assets/, repos/, models/
export ROBOPAINT_XORG_GPU=3                     # physical sim_gpus[3] for RoboPaint Xorg (:103)
bash eval/scripts/stage_eval_node.sh
```

### 5.2 Run All 9 Benchmarks for One Checkpoint (One Command, Resumable)

```bash
export RPENT_SGLANG_PYTHON=/path/to/sglang_venv/bin/python
export RPENT_EVAL_TOKENIZER=/path/to/Qwen3.8-27B
export RPENT_EVAL_OUTPUT_ROOT=/path/to/eval_runs_rua_r1

"$RPENT_SGLANG_PYTHON" -u eval/scripts/run_tier1_eval.py \
  --model-tag stage2_step120 \
  --model-path /path/to/global_step_120/actor/hf_checkpoint \
  --tokenizer /path/to/Qwen3.8-27B \
  --draft-model-path /path/to/Qwen3.8-27B \
  --sglang-gpus 4,5,6,7 \
  --sim-gpus 0,1,2,3 \
  --output-root "$RPENT_EVAL_OUTPUT_ROOT"
```

- Pass `--envs libero liberopro metaworld` to run a subset, or `--limit 2` for a fast 2-episode smoke test.
- Safe to interrupt and re-run: `--resume` skips completed episodes, and completed environments (`done >= min_valid`) skip SimPool startup automatically.

### 5.3 Multi-Model Side-by-Side Comparison Summary

```bash
"$RPENT_SGLANG_PYTHON" eval/scripts/summarize_eval.py \
  --runs \
    qwen3.8_27b_base="$RPENT_EVAL_OUTPUT_ROOT/qwen3.8_27b_base" \
    stage1_step65="$RPENT_EVAL_OUTPUT_ROOT/stage1_step65" \
    stage2_step120="$RPENT_EVAL_OUTPUT_ROOT/stage2_step120" \
  --tokenizer /path/to/Qwen3.8-27B \
  --out-json "$RPENT_EVAL_OUTPUT_ROOT/summary_9env.json" \
  --out-md "$RPENT_EVAL_OUTPUT_ROOT/summary_9env.md"
```

All turn, token (`thinking` vs `tool_call`), tool-call ratio, and action-chunk granularity metrics are computed strictly from **lossless `full_messages`** (never from `chains` or `compacted_messages`) and reported separately for **All Episodes** and **Success-Only Episodes**.

### 5.4 Re-Verify Benchmark SHA-256 & Anti-Leakage Manifest

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path

bench_dir = Path("eval/benchmarks/tier1")
manifest = json.loads((bench_dir / "manifest.json").read_text())
assert manifest["num_benchmarks"] == 9
assert manifest["total_episodes"] == 2465
assert manifest["zero_train_overlap_verified"] is True
for name, info in manifest["benchmarks"].items():
    p = bench_dir / info["file"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"], name
    n = sum(1 for ln in p.read_text().splitlines() if ln.strip())
    assert n == info["count"], (name, n, info["count"])
    print(f"OK {name:14s}: {n:4d} eps | {info['file']} | {info['sha256'][:12]}")
PY
```
