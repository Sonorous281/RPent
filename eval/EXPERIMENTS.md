# RUA-R1 9-Environment Simulation Evaluation Ledger (`v2` 128K Test-Time Scaling Standard)

> Authoritative simulation evaluation ledger on `RPent` branch `rua-r1` (`harness-v2-rl` unified workflow with the `v2` 128K Test-Time Scaling evaluation defaults).
> Dedicated H100 evaluation nodes running `TP=4` SGLang `0.5.22+` (BF16 + FA3 + fast image processor + `NEXTN` MTP + `--context-length 131072` + `NCCL_NVLS_ENABLE=0`) against isolated simulator pools (`1` simulator per 4-GPU slot, strict physical isolation between Isaac Sim and non-Isaac/Xorg services).
> Benchmark suite: `eval/benchmarks/tier1/` (**9 environments, 2,465 scheduled / 2,464 valid episodes per model, zero-leakage verified** — see [`eval/README.md`](README.md)).
> Legacy `v1` 64K / `T=1.0` / `keep=6/2/2` 4-checkpoint results (`qwen3.8_27b_base`, `stage1_step65`, `stage2_step120`, `stage3_step140`) are preserved intact in [`eval/archive/EXPERIMENTS_v1_ctx64k_t10.md`](archive/EXPERIMENTS_v1_ctx64k_t10.md).

---

## Official Evaluation Protocol (`rua-r1` Unified `v2` 128K TTS Standard)

- **Workflow & Harness**: `RPent` `rua-r1` (`harness-v2-rl` strict alignment: `max_parallel_read_calls=1`, `max_actions_per_call=4`, `max_output_retries=1`, `enforce_seen_views=False`, `include_jaw_mm=True`)
- **Inference**: SGLang `0.5.22+`, `TP=4`, BF16, `--context-length 131072`, `--attention-backend fa3 --mm-attention-backend fa3`, fast image processor, `mamba_full_memory_ratio=1.3`, `mamba_radix_cache_strategy=extra_buffer`, `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`, `NEXTN` MTP (Base draft for RL checkpoints)
- **Decoding & Context (Sim + Real Franka + Real ARX5)**: `temperature=0.6`, `top_p=0.90`, `top_k=20`, `seed=None`, `thinking=True`, `max_tokens=8192`, `context_window=131072`, `dynamic` compaction (`compaction_max_tokens=115000`, `keep_messages=10`, `keep_recent_images=4`, `keep_recent_thinking=4`, `preserve_opening_images=True`, exact Qwen3.8 HF tokenizer)
- **Budgets**: Unified `max_turns=100` across all 9 simulation environments (and all 4 real-robot environments) and `max_episode_steps=25000` for simulation (`robolab`/`robouniverse`/`robopaint` clamp internally to native ceilings where applicable); RoboUniverse grading/RPC/client timeouts hardened to `1800s`
- **Known Upstream Invalid Task**: `robotwin-place_a2b_right-s100005` (`249/250` valid RoboTwin episodes; `2,464` valid episodes total per checkpoint)

---

## Model Registry (`v2` 128K TTS Protocol)

| Model Tag | Checkpoint | MTP Mode | Status |
|---|---|---|---|
| `qwen3.8_27b_base` | `Qwen3.8-27B` Base | Native `NEXTN` | `TBD` (re-eval under `v2` 128K TTS pending; `v1` 64K archived) |
| `stage1_step65` | Stage 1 RL `global_step_65` (`actor/hf_checkpoint`, 5-Env) | `NEXTN` (Base draft) | `TBD` (re-eval under `v2` 128K TTS pending; `v1` 64K archived) |
| `stage2_step120` | Stage 2 RL `global_step_120` (`actor/hf_checkpoint`, 7-Env) | `NEXTN` (Base draft) | `TBD` (re-eval under `v2` 128K TTS pending; `v1` 64K archived) |
| `stage2_step200` | Stage 2 RL `global_step_200` (`actor/hf_checkpoint`, 7-Env extended) | `NEXTN` (Base draft) | Complete (`9/9`, `2,461/2,464` completed; 3 aborted RoboUniverse episodes counted as failures[^ru3]) |
| `stage3` | Stage 3 RL (`actor/hf_checkpoint`, 7-Env Sim2Real) | `NEXTN` (Base draft) | `TBD` (re-eval under `v2` 128K TTS pending; `v1` 64K archived) |

[^ru3]: On `stage2_step200` (`stage2_step200_t06_ctx128k_mt100`), 8 of 9 environments completed `100%` of valid episodes (`2,264/2,264`), and `robouniverse` completed `197/200` episodes (`68` successes; `48/97` Franka + `20/100` AgileX). The final 3 ultra-slow Franka episodes (`robouniverse-franka-000330_dough_deformation`, `robouniverse-franka-001698_lid_cover`, `robouniverse-franka-002929_wipe_clean`) were manually terminated and conservatively counted as failures (`0/3`) in all `200`-denominator RoboUniverse and `2,464`-denominator aggregate headline metrics (`68/200 = 34.00%` overall, `48/100 = 48.00%` Franka; completed-only denominator is `68/197 = 34.52%` overall, `48/97 = 49.48%` Franka). Turn, token, compaction, and tool-use averages are computed strictly over the `197` completed trajectories without synthetic entries.

---

## Aggregate Summary (`v2` 128K TTS Protocol, `2,464` Valid Episodes / Model)

| Aggregate Metric | `qwen3.8_27b_base` | `stage1_step65` | `stage2_step120` | `stage2_step200` | `stage3` |
|---|---:|---:|---:|---:|---:|
| **9-Env Unweighted Macro SR** *(RoboPaint = Pass >=0.5)* | `TBD` | `TBD` | `TBD` | **62.27%** *(62.33% comp-only)* | `TBD` |
| **9-Env Unweighted Macro** *(RoboPaint = 0–100 Score)* | `TBD` | `TBD` | `TBD` | **61.39** *(61.45 comp-only)* | `TBD` |
| **All-Episode Micro SR** (`2,464` valid eps) | `TBD` | `TBD` | `TBD` | **68.59%** (`1,690/2,464`) | `TBD` |
| **Truncated Episodes** (`error:response_truncated`) | `TBD` | `TBD` | `TBD` | **20 (0.81%)** | `TBD` |
| **9-Env Macro Avg Completion Tokens** (All / Success-Only) | `TBD` | `TBD` | `TBD` | **23,771 / 7,018** | `TBD` |

---

## 1. 9-Environment Headline & Sub-Dimension Results (`v2` 128K TTS)

| Benchmark | Metric | `qwen3.8_27b_base` | `stage1_step65` | `stage2_step120` | `stage2_step200` | `stage3` |
|---|---|---:|---:|---:|---:|---:|
| **LIBERO** (200) | **Overall SR (4 Suites)** | `TBD` | `TBD` | `TBD` | **89.00%** (`178/200`) | `TBD` |
| LIBERO | - `libero_spatial` (50) | `TBD` | `TBD` | `TBD` | **94.00%** | `TBD` |
| LIBERO | - `libero_object` (50) | `TBD` | `TBD` | `TBD` | **94.00%** | `TBD` |
| LIBERO | - `libero_goal` (50) | `TBD` | `TBD` | `TBD` | **92.00%** | `TBD` |
| LIBERO | - `libero_10` (50) | `TBD` | `TBD` | `TBD` | **76.00%** | `TBD` |
| **LIBERO-PRO** (780, OOD) | **Overall Pro SR (4-Perturb)** | `TBD` | `TBD` | `TBD` | **88.33%** (`689/780`) | `TBD` |
| LIBERO-PRO | - Pro: `task` | `TBD` | `TBD` | `TBD` | **84.86%** | `TBD` |
| LIBERO-PRO | - Pro: `swap` | `TBD` | `TBD` | `TBD` | **87.50%** | `TBD` |
| LIBERO-PRO | - Pro: `lan` | `TBD` | `TBD` | `TBD` | **93.50%** | `TBD` |
| LIBERO-PRO | - Pro: `object` | `TBD` | `TBD` | `TBD` | **87.18%** | `TBD` |
| **RoboLab-120** (240) | **Overall SR** | `TBD` | `TBD` | `TBD` | **66.67%** (`160/240`) | `TBD` |
| RoboLab-120 (240) | **Official Score (0–100)** | `TBD` | `TBD` | `TBD` | **78.69** | `TBD` |
| RoboLab-120 | - Simple SR (128) | `TBD` | `TBD` | `TBD` | **77.34%** | `TBD` |
| RoboLab-120 | - Moderate SR (78) | `TBD` | `TBD` | `TBD` | **56.41%** | `TBD` |
| RoboLab-120 | - Complex SR (34) | `TBD` | `TBD` | `TBD` | **50.00%** | `TBD` |
| **RoboDojo** (270, l=20..24) | **Micro SR (54 settings)** | `TBD` | `TBD` | `TBD` | **13.33%** (`36/270`) | `TBD` |
| RoboDojo (270, l=20..24) | **5-Dim Macro SR** | `TBD` | `TBD` | `TBD` | **13.67%** | `TBD` |
| RoboDojo (270, l=20..24) | 5-Dim Macro Score (0–100) | `TBD` | `TBD` | `TBD` | **16.03** | `TBD` |
| RoboDojo | - Generalization SR | `TBD` | `TBD` | `TBD` | **12.50%** | `TBD` |
| RoboDojo | - Precision SR | `TBD` | `TBD` | `TBD` | **0.00%** | `TBD` |
| RoboDojo | - Long-Horizon SR | `TBD` | `TBD` | `TBD` | **2.50%** | `TBD` |
| RoboDojo | - Memory SR | `TBD` | `TBD` | `TBD` | **13.33%** | `TBD` |
| RoboDojo | - Open SR | `TBD` | `TBD` | `TBD` | **40.00%** | `TBD` |
| **RoboUniverse** (200, OOD) | **Overall SR** *(200-den / 197-comp)*[^ru3] | `TBD` | `TBD` | `TBD` | **34.00%** (`68/200`) / 34.52% (`68/197`) | `TBD` |
| RoboUniverse | - Franka Single-Arm (100) | `TBD` | `TBD` | `TBD` | **48.00%** (`48/100`) / 49.48% (`48/97`) | `TBD` |
| RoboUniverse | - AgileX Dual-Arm (100) | `TBD` | `TBD` | `TBD` | **20.00%** (`20/100`) | `TBD` |
| **RoboTwin 2.0** (249 valid) | **Overall SR** | `TBD` | `TBD` | `TBD` | **75.90%** (`189/249`) | `TBD` |
| **MetaWorld MT50** (275) | **MT50 Macro SR (50 tasks)** | `TBD` | `TBD` | `TBD` | **76.40%** (`208/275` micro `75.64%`) | `TBD` |
| MetaWorld MT50 | - ML45-ID Unseen Seed (225) | `TBD` | `TBD` | `TBD` | **77.33%** | `TBD` |
| MetaWorld MT50 | - ML45-OOD Unseen Tasks (50) | `TBD` | `TBD` | `TBD` | **68.00%** | `TBD` |
| **ManiSkill** (220) | **Overall SR (22 tasks)** | `TBD` | `TBD` | `TBD` | **66.82%** (`147/220`) | `TBD` |
| ManiSkill | - Single-Arm (200) | `TBD` | `TBD` | `TBD` | **63.50%** | `TBD` |
| ManiSkill | - Dual-Arm (20) | `TBD` | `TBD` | `TBD` | **100.00%** (`20/20`) | `TBD` |
| **RoboPaint OOD** (30) | **Mean Visual Score (0–100)** | `TBD` | `TBD` | `TBD` | **42.04** | `TBD` |
| RoboPaint OOD (30) | Pass Rate (`>=0.5`) | `TBD` | `TBD` | `TBD` | **50.00%** (`15/30`) | `TBD` |
| RoboPaint OOD | - Stage 1 Score (Pass Rate) | `TBD` | `TBD` | `TBD` | **53.18** (**80.00%**) | `TBD` |
| RoboPaint OOD | - Stage 2 Score (Pass Rate) | `TBD` | `TBD` | `TBD` | **58.63** (70.00%) | `TBD` |
| RoboPaint OOD | - Stage 3 Score (Pass Rate) | `TBD` | `TBD` | `TBD` | **14.32** (0.00%) | `TBD` |

---

## 2. Controlled Same-Checkpoint Test-Time Scaling Ablation (`stage2_step200`, 6 Complete Benchmarks)

Comparing the **exact same `stage2_step200` weights** under the archived `v1` protocol (`T=1.0, top_p=0.95, 64K/48K, keep=6/2/2, max_turns=40/80`) vs the new `v2` 128K TTS protocol (`T=0.6, top_p=0.90, 128K/115K, keep=10/4/4, max_turns=100, max_episode_steps=25000`) across all 6 benchmarks completed under both protocols (`1,754` valid episodes each):

| Benchmark | `v1` 64K / `T=1.0` / `mt=40/80` | `v2` 128K / `T=0.6` / `mt=100` | Delta (`v2 - v1`) |
|---|---:|---:|---:|
| **LIBERO** (200) | 86.50% (`173/200`) | **89.00%** (`178/200`) | **+2.50 pp** |
| **LIBERO-PRO** (780, OOD) | 77.82% (`607/780`) | **88.33%** (`689/780`) | **+10.51 pp** |
| **RoboTwin 2.0** (249 valid) | 57.83% (`144/249`) | **75.90%** (`189/249`) | **+18.07 pp** |
| **MetaWorld MT50** (275, Macro) | 64.80% (`175/275`) | **76.40%** (`208/275`) | **+11.60 pp** |
| **ManiSkill** (220) | 61.36% (`135/220`) | **66.82%** (`147/220`) | **+5.46 pp** |
| **RoboPaint OOD** (30) | 46.67% (`14/30`, Score `41.40`) | **50.00%** (`15/30`, Score **`42.04`**) | **+3.33 pp** (`+0.64`) |
| **6-Env Unweighted Macro SR** | 65.83% | **74.41%** | **+8.58 pp** |

---

## 3. Turn, Token & Compaction Efficiency (`stage2_step200`, `All / Success-Only`, Lossless `full_messages`)

| Model | Env | Completed | Avg Turns (All/Succ) | Comp Toks (All/Succ) | Think / Tool Toks (All) | Turn Toks (All/Succ) | Cache% (All) | Compactions Avg / Trig% / Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `stage2_step200` | `libero` | 200/200 | 21.96 / 12.38 | 9,797 / 4,096 | 7,695 / 2,114 | 446 / 331 | 97.0% | 0.10 / 9.5% / 1 |
| `stage2_step200` | `liberopro` | 780/780 | 22.94 / 13.10 | 10,138 / 3,587 | 7,944 / 2,204 | 442 / 274 | 92.8% | 0.10 / 10.1% / 2 |
| `stage2_step200` | `robolab` | 240/240 | 44.87 / 19.27 | 25,049 / 6,510 | 20,922 / 4,097 | 558 / 338 | 81.8% | 0.22 / 21.7% / 2 |
| `stage2_step200` | `robodojo` | 270/270 | 89.14 / 35.58 | 56,445 / 15,967 | 45,871 / 10,519 | 633 / 449 | 95.1% | 0.85 / 77.4% / 4 |
| `stage2_step200` | `robouniverse` | 197/200[^ru3] | 72.28 / 22.87 | 41,965 / 8,597 | 34,533 / 7,421 | 581 / 376 | 78.7% | 0.57 / 53.3% / 2 |
| `stage2_step200` | `robotwin` | 249/250 | 28.88 / 13.13 | 14,398 / 4,101 | 11,461 / 2,942 | 499 / 312 | 88.6% | 0.09 / 8.8% / 2 |
| `stage2_step200` | `metaworld` | 275/275 | 34.48 / 15.37 | 21,946 / 6,582 | 18,804 / 3,140 | 636 / 428 | 96.8% | 0.22 / 20.7% / 2 |
| `stage2_step200` | `maniskill` | 220/220 | 40.85 / 13.99 | 23,570 / 4,238 | 19,825 / 3,681 | 577 / 303 | 95.8% | 0.26 / 25.0% / 2 |
| `stage2_step200` | `robopaint` | 30/30 | 22.57 / 18.60 | 10,628 / 9,483 | 6,884 / 3,516 | 471 / 510 | 66.4% | 0.00 / 0.0% / 0 |

---

## 4. Tool Discipline & Action-Chunking Profile (`stage2_step200`, All Episodes)

| Model | Env | Turn: `view` / `meas` / `exec` / `inv` | Call: `view` / `seg` / `bp` / `exec` | Exec Avg Actions (`1/2/3/4%`) |
|---|---|---:|---:|---:|
| `stage2_step200` | `libero` | 3.2% / 21.6% / 75.1% / 0.1% | 3.2% / 20.9% / 0.7% / 75.1% | 3.03 (`12/22/18/49%`) |
| `stage2_step200` | `liberopro` | 3.1% / 21.9% / 74.9% / 0.1% | 3.1% / 21.5% / 0.5% / 75.0% | 2.98 (`13/22/17/47%`) |
| `stage2_step200` | `robolab` | 3.9% / 22.8% / 73.1% / 0.1% | 3.9% / 21.6% / 1.2% / 73.2% | 2.66 (`23/26/14/37%`) |
| `stage2_step200` | `robodojo` | 2.8% / 23.5% / 73.6% / 0.1% | 2.8% / 21.6% / 2.0% / 73.7% | 2.95 (`18/19/14/49%`) |
| `stage2_step200` | `robouniverse` | 3.2% / 15.8% / 80.9% / 0.1% | 3.2% / 14.2% / 1.6% / 81.0% | 2.74 (`23/21/15/41%`) |
| `stage2_step200` | `robotwin` | 3.7% / 17.8% / 78.3% / 0.1% | 3.7% / 17.4% / 0.5% / 78.4% | 2.57 (`30/20/14/36%`) |
| `stage2_step200` | `metaworld` | 3.9% / 14.3% / 81.6% / 0.2% | 3.9% / 13.9% / 0.5% / 81.8% | 2.56 (`25/26/17/32%`) |
| `stage2_step200` | `maniskill` | 3.6% / 22.0% / 74.3% / 0.1% | 3.6% / 18.9% / 3.1% / 74.4% | 2.67 (`22/24/18/35%`) |
| `stage2_step200` | `robopaint` | 0.1% / 0.0% / 95.3% / 0.1% | 0.1% / 0.0% / 0.0% / 95.4% | 3.78 (`3/2/8/87%`) |

---

## Key Empirical Takeaways

1. **Test-Time Scaling Unlocks +8.58 pp Across 6 Benchmarks on Identical Weights**: Raising evaluation context (`64K -> 128K`, compaction `48K -> 115K`, retention `6/2/2 -> 10/4/4`), tightening decoding (`T=1.0/top_p=0.95 -> T=0.6/top_p=0.90`), and lifting turn/step budgets (`40/80 -> 100`, `max_episode_steps=25000`) boosts the **exact same `stage2_step200` checkpoint** by **+8.58 pp unweighted macro SR** across the 6 apples-to-apples benchmarks (`RoboTwin +18.07 pp`, `MetaWorld MT50 +11.60 pp`, `LIBERO-PRO +10.51 pp`, `ManiSkill +5.46 pp`, `RoboPaint +3.33 pp`, `LIBERO +2.50 pp`).
2. **New 9-Environment High-Water Mark (`62.27%` Macro SR / `68.59%` Micro SR)**: Across all 9 benchmarks (`2,464` valid tasks, conservatively counting the 3 aborted RoboUniverse episodes as failures), `stage2_step200` under `v2` 128K TTS reaches **62.27% unweighted macro SR** (**+10.71 pp** over `v1` `stage3_step140` `51.56%`) and **68.59% micro SR** (`1,690/2,464`), including `89.00%` on LIBERO (`76.00%` on LIBERO-10 Long), `88.33%` on LIBERO-PRO, `75.90%` on RoboTwin 2.0, `76.40%` MT50 Macro on MetaWorld (`68.00%` ML45-OOD unseen tasks), `100.00%` (`20/20`) on ManiSkill Dual-Arm, `66.67%` SR / `78.69` Score on RoboLab-120 (`50.00%` on Complex), `13.33%` Micro / `13.67%` Macro on RoboDojo OOD layouts (`40.00%` Open, `13.33%` Memory), and `34.00%` (`68/200`) on RoboUniverse OOD (`48.00%` Franka, `20.00%` AgileX).
3. **Drastically Reduced Compaction Disruptions**: Moving the dynamic compaction trigger from `48K` to `115K` slashes compaction frequency on long-horizon benchmarks (`RoboDojo` drops from `3.46` compactions/ep in `v1` to `0.85` in `v2`, `RoboUniverse` from `0.85` to `0.57`), while keeping `error:response_truncated` below `1%` (`20/2,464 = 0.81%`) and invalid tool turns at `0.1–0.2%`.
