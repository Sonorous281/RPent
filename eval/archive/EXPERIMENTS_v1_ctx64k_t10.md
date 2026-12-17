# RUA-R1 9-Environment Simulation Evaluation Ledger

> Authoritative simulation evaluation ledger on `RPent` branch `rua-r1` (`harness-v2-rl` unified workflow).
> Dedicated H100 evaluation nodes running `TP=4` SGLang `0.5.22+` (BF16 + FA3 + fast image processor + `NEXTN` MTP + `NCCL_NVLS_ENABLE=0`) against isolated simulator pools (`1` simulator per 4-GPU slot, strict physical isolation between Isaac Sim and non-Isaac/Xorg services).
> Benchmark suite: `eval/benchmarks/tier1/` (**9 environments, 2,465 scheduled / 2,464 valid episodes per model, zero-leakage verified** — see [`eval/README.md`](README.md)).

---

## Official Evaluation Protocol (`rua-r1` Unified Simulation Standard)

- **Workflow & Harness**: `RPent` `rua-r1` (`harness-v2-rl` strict alignment: `max_parallel_read_calls=1`, `max_actions_per_call=4`, `max_output_retries=1`, `enforce_seen_views=False`, `include_jaw_mm=True`)
- **Inference**: SGLang `0.5.22+`, `TP=4`, BF16, `--attention-backend fa3 --mm-attention-backend fa3`, fast image processor, `mamba_full_memory_ratio=1.3`, `mamba_radix_cache_strategy=extra_buffer`, `--reasoning-parser qwen3 --tool-call-parser qwen3_coder`, `NEXTN` MTP (Base draft for RL checkpoints)
- **Decoding & Context**: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `seed=None`, `thinking=True`, `max_tokens=8192`, `context_window=65536`, `dynamic` compaction (`compaction_max_tokens=48000`, `keep_messages=6`, `keep_recent_images=2`, `keep_recent_thinking=2`, `preserve_opening_images=True`, exact Qwen3.8 HF tokenizer)
- **Turn Budgets**: `40` (`libero`, `liberopro`, `metaworld`, `maniskill`, `robotwin`, `robolab`), `50` (`robouniverse`), `60` (`robodojo`), `80` (`robopaint`)
- **Known Upstream Invalid Task**: `robotwin-place_a2b_right-s100005` (`249/250` valid RoboTwin episodes across all checkpoints; `2,464` valid episodes total per checkpoint, `9,856` total valid episodes across 4 checkpoints).

---

## Model Registry

| Model Tag | Checkpoint | MTP Mode | Status |
|---|---|---|---|
| `qwen3.8_27b_base` | `Qwen3.8-27B` Base | Native `NEXTN` | Complete (`9/9`, `2,464/2,464`) |
| `stage1_step65` | Stage 1 RL `global_step_65` (`actor/hf_checkpoint`, 5-Env) | `NEXTN` (Base draft) | Complete (`9/9`, `2,464/2,464`) |
| `stage2_step120` | Stage 2 RL `global_step_120` (`actor/hf_checkpoint`, 7-Env) | `NEXTN` (Base draft) | Complete (`9/9`, `2,464/2,464`) |
| `stage3_step140` | Stage 3 RL `global_step_140` (`actor/hf_checkpoint`, 7-Env Sim2Real) | `NEXTN` (Base draft) | Complete (`9/9`, `2,464/2,464`) |

---

## Aggregate Scaling Summary (All 9 Benchmarks, `2,464` Valid Episodes / Model)

| Aggregate Metric | `qwen3.8_27b_base` | `stage1_step65` | `stage2_step120` | `stage3_step140` | Delta (`S3 - Base`) |
|---|---:|---:|---:|---:|---:|
| **9-Env Unweighted Macro SR** *(RoboPaint = Pass >=0.5)* | 20.89% | 44.29% | 50.77% | **51.64%** | **+30.75 pp** |
| **9-Env Unweighted Macro** *(RoboPaint = 0–100 Score)* | 21.60 | 45.21 | 50.23 | **51.56** | **+29.96** |
| **All-Episode Micro SR** (`2,464` valid eps) | 19.24% (`474`) | 49.59% (`1,222`) | 55.32% (`1,363`) | **56.33%** (`1,388`) | **+37.09 pp** |
| **Truncated Episodes** (`error:response_truncated`) | 1,246 (50.57%) | 2 (0.08%) | 1 (0.04%) | **0 (0.00%)** | **-50.57 pp** |
| **9-Env Macro Avg Completion Tokens** (All / Success-Only) | 33,270 / 20,098 | 11,817 / 4,151 | 11,152 / 4,493 | **11,040** / 4,722 | **-66.8% / -76.5%** |

---

## 1. 9-Environment Headline & Sub-Dimension Comparison (`summarize_eval.py`)

| Benchmark | Metric | `qwen3.8_27b_base` | `stage1_step65` | `stage2_step120` | `stage3_step140` | Delta (`S3 - Base`) |
|---|---|---:|---:|---:|---:|---:|
| **LIBERO** (200) | **Overall SR (4 Suites)** | 21.00% | 68.00% | 76.50% | **82.50%** | **+61.50 pp** |
| LIBERO | - `libero_spatial` (50) | 34.00% | 90.00% | 90.00% | **98.00%** | +64.00 pp |
| LIBERO | - `libero_object` (50) | 20.00% | 84.00% | 88.00% | **90.00%** | +70.00 pp |
| LIBERO | - `libero_goal` (50) | 22.00% | 66.00% | 74.00% | **86.00%** | +64.00 pp |
| LIBERO | - `libero_10` (50) | 8.00% | 32.00% | 54.00% | **56.00%** | +48.00 pp |
| **LIBERO-PRO** (780, OOD) | **Overall Pro SR (4-Perturb)** | 13.59% | 63.33% | 71.54% | **72.05%** | **+58.46 pp** |
| LIBERO-PRO | - Pro: `task` | 14.05% | 60.00% | 68.11% | **69.19%** | +55.14 pp |
| LIBERO-PRO | - Pro: `swap` | 10.00% | 66.00% | **74.00%** | 72.50% | +62.50 pp |
| LIBERO-PRO | - Pro: `lan` | 15.00% | 67.50% | **78.00%** | 76.50% | +61.50 pp |
| LIBERO-PRO | - Pro: `object` | 15.38% | 59.49% | 65.64% | **69.74%** | +54.36 pp |
| **RoboLab-120** (240) | **Overall SR** | 23.75% | 59.58% | 56.67% | **61.25%** | **+37.50 pp** |
| RoboLab-120 (240) | **Official Score (0–100)** | 33.31 | 70.01 | 68.93 | **72.20** | **+38.89** |
| RoboLab-120 | - Simple SR (128) | 27.34% | **71.88%** | 61.72% | 66.41% | +39.07 pp |
| RoboLab-120 | - Moderate SR (78) | 24.36% | 52.56% | 57.69% | **62.82%** | +38.46 pp |
| RoboLab-120 | - Complex SR (34) | 8.82% | 29.41% | 35.29% | **38.24%** | +29.42 pp |
| **RoboDojo** (270, l=20..24) | **Micro SR (54 settings)** | 4.07% | 5.19% | 7.41% | **8.52%** | **+4.45 pp** |
| RoboDojo (270, l=20..24) | **5-Dim Macro SR** | 3.83% | 5.83% | 8.17% | **9.17%** | **+5.34 pp** |
| RoboDojo (270, l=20..24) | 5-Dim Macro Score (0–100) | 4.68 | 9.08 | **12.60** | 11.91 | +7.23 |
| RoboDojo | - Generalization SR | 4.17% | 3.33% | 5.00% | **6.67%** | +2.50 pp |
| RoboDojo | - Precision SR | 0.00% | 0.00% | **2.50%** | 0.00% | +0.00 pp |
| RoboDojo | - Long-Horizon SR | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 pp |
| RoboDojo | - Memory SR | 0.00% | 3.33% | 3.33% | **6.67%** | +6.67 pp |
| RoboDojo | - Open SR | 15.00% | 22.50% | 30.00% | **32.50%** | +17.50 pp |
| **RoboUniverse** (200, OOD) | **Overall SR** | 10.00% | 23.00% | 23.50% | **24.50%** | **+14.50 pp** |
| RoboUniverse | - Franka Single-Arm (100) | 16.00% | **36.00%** | 33.00% | 33.00% | +17.00 pp |
| RoboUniverse | - AgileX Dual-Arm (100) | 4.00% | 10.00% | 14.00% | **16.00%** | +12.00 pp |
| **RoboTwin 2.0** (249 valid) | **Overall SR** | 30.92% | 42.17% | 52.61% | **53.01%** | **+22.09 pp** |
| **MetaWorld MT50** (275) | **MT50 Macro SR (50 tasks)** | 25.40% | 55.60% | **62.80%** | 58.60% | **+33.20 pp** |
| MetaWorld MT50 | - ML45-ID Unseen Seed (225) | 26.22% | 56.89% | **64.44%** | 60.00% | +33.78 pp |
| MetaWorld MT50 | - ML45-OOD Unseen Tasks (50) | 18.00% | 44.00% | **48.00%** | 46.00% | +28.00 pp |
| **ManiSkill** (220) | **Overall SR (22 tasks)** | 39.55% | 57.73% | 61.82% | **63.64%** | **+24.09 pp** |
| ManiSkill | - Single-Arm (200) | 37.00% | 55.50% | 58.50% | **60.50%** | +23.50 pp |
| ManiSkill | - Dual-Arm (20) | 65.00% | 80.00% | **95.00%** | **95.00%** | +30.00 pp |
| **RoboPaint OOD** (30) | **Mean Visual Score (0–100)** | 26.35 | 31.67 | 38.43 | **39.35** | **+13.00** |
| RoboPaint OOD (30) | Pass Rate (`>=0.5`) | 20.00% | 23.33% | **43.33%** | 40.00% | +20.00 pp |
| RoboPaint OOD | - Stage 1 Score (Pass Rate) | 29.72 (20%) | 40.98 (40%) | 47.05 (50%) | **49.34** (40%) | +19.62 (+20 pp) |
| RoboPaint OOD | - Stage 2 Score (Pass Rate) | 37.32 (40%) | 41.06 (30%) | 54.89 (**80%**) | **55.62** (**80%**) | +18.30 (+40 pp) |
| RoboPaint OOD | - Stage 3 Score (Pass Rate) | 12.01 (0%) | 12.96 (0%) | **13.36** (0%) | 13.09 (0%) | +1.08 (+0 pp) |

---

## 2. Turn, Token & Compaction Efficiency (`All / Success-Only`, Lossless `full_messages`)

| Model | Env | Completed | Avg Turns (All/Succ) | Comp Toks (All/Succ) | Think / Tool Toks (All) | Turn Toks (All/Succ) | Cache% (All) | Compactions Avg / Trig% / Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.8_27b_base` | `libero` | 200/200 | 22.59 / 16.74 | 37,390 / 21,582 | 35,027 / 1,724 | 1,656 / 1,289 | 94.7% | 0.76 / 50.5% / 6 |
| `qwen3.8_27b_base` | `liberopro` | 780/780 | 22.91 / 19.12 | 36,538 / 26,031 | 34,154 / 1,763 | 1,595 / 1,361 | 95.2% | 0.71 / 48.1% / 4 |
| `qwen3.8_27b_base` | `robolab` | 240/240 | 25.71 / 16.53 | 38,155 / 20,391 | 35,637 / 1,904 | 1,484 / 1,234 | 95.7% | 0.75 / 57.1% / 3 |
| `qwen3.8_27b_base` | `robodojo` | 270/270 | 28.86 / 31.27 | 36,391 / 30,381 | 33,008 / 2,811 | 1,261 / 972 | 94.6% | 1.32 / 42.6% / 10 |
| `qwen3.8_27b_base` | `robouniverse` | 200/200 | 24.85 / 13.65 | 37,339 / 16,192 | 34,768 / 1,934 | 1,503 / 1,186 | 94.7% | 0.98 / 43.5% / 9 |
| `qwen3.8_27b_base` | `robotwin` | 249/250 | 23.16 / 14.10 | 30,469 / 15,251 | 27,902 / 1,957 | 1,316 / 1,081 | 94.8% | 0.71 / 47.0% / 4 |
| `qwen3.8_27b_base` | `metaworld` | 275/275 | 23.64 / 16.31 | 37,131 / 22,004 | 34,984 / 1,541 | 1,571 / 1,349 | 95.3% | 0.68 / 45.1% / 7 |
| `qwen3.8_27b_base` | `maniskill` | 220/220 | 19.85 / 13.55 | 27,899 / 13,731 | 25,971 / 1,451 | 1,406 / 1,013 | 95.2% | 0.43 / 30.0% / 4 |
| `qwen3.8_27b_base` | `robopaint` | 30/30 | 21.33 / 18.67 | 18,116 / 15,319 | 14,151 / 3,323 | 849 / 821 | 97.8% | 0.03 / 3.3% / 1 |
| `stage1_step65` | `libero` | 200/200 | 19.29 / 9.54 | 6,543 / 2,084 | 4,550 / 1,908 | 339 / 218 | 95.3% | 0.13 / 13.0% / 1 |
| `stage1_step65` | `liberopro` | 780/780 | 21.84 / 11.32 | 7,394 / 2,684 | 5,114 / 2,168 | 339 / 237 | 95.7% | 0.10 / 10.4% / 1 |
| `stage1_step65` | `robolab` | 240/240 | 24.38 / 13.78 | 7,929 / 3,579 | 5,436 / 2,300 | 325 / 260 | 96.2% | 0.07 / 6.7% / 1 |
| `stage1_step65` | `robodojo` | 270/270 | 57.32 / 19.71 | 27,384 / 6,400 | 19,216 / 7,651 | 478 / 325 | 92.8% | 3.62 / 93.7% / 8 |
| `stage1_step65` | `robouniverse` | 200/200 | 41.55 / 13.28 | 17,142 / 4,270 | 12,016 / 4,755 | 412 / 322 | 94.0% | 1.15 / 74.5% / 5 |
| `stage1_step65` | `robotwin` | 249/250 | 25.23 / 10.65 | 8,652 / 3,040 | 5,779 / 2,722 | 343 / 286 | 95.9% | 0.09 / 8.8% / 1 |
| `stage1_step65` | `metaworld` | 275/275 | 24.22 / 11.07 | 10,787 / 3,730 | 8,395 / 2,171 | 445 / 337 | 95.6% | 0.22 / 21.8% / 1 |
| `stage1_step65` | `maniskill` | 220/220 | 23.31 / 11.28 | 9,662 / 3,405 | 7,267 / 2,150 | 414 / 302 | 95.5% | 0.19 / 18.6% / 1 |
| `stage1_step65` | `robopaint` | 30/30 | 23.30 / 15.29 | 10,858 / 8,167 | 6,983 / 3,544 | 466 / 534 | 97.0% | 0.00 / 0.0% / 0 |
| `stage2_step120` | `libero` | 200/200 | 17.37 / 10.42 | 5,606 / 2,333 | 3,957 / 1,656 | 323 / 224 | 95.2% | 0.09 / 9.0% / 1 |
| `stage2_step120` | `liberopro` | 780/780 | 19.58 / 11.45 | 6,694 / 2,679 | 4,850 / 1,852 | 342 / 234 | 95.5% | 0.11 / 11.2% / 2 |
| `stage2_step120` | `robolab` | 240/240 | 24.71 / 13.01 | 8,454 / 3,180 | 6,189 / 2,271 | 342 / 244 | 96.0% | 0.10 / 10.4% / 1 |
| `stage2_step120` | `robodojo` | 270/270 | 57.03 / 26.65 | 27,487 / 9,353 | 20,554 / 6,861 | 482 / 351 | 93.1% | 3.53 / 93.0% / 9 |
| `stage2_step120` | `robouniverse` | 200/200 | 41.91 / 15.57 | 15,431 / 4,792 | 11,154 / 4,231 | 368 / 308 | 94.7% | 0.84 / 70.5% / 4 |
| `stage2_step120` | `robotwin` | 249/250 | 21.19 / 9.33 | 7,572 / 2,372 | 5,482 / 2,098 | 357 / 254 | 95.7% | 0.07 / 6.8% / 1 |
| `stage2_step120` | `metaworld` | 275/275 | 22.80 / 12.01 | 9,932 / 3,906 | 7,853 / 2,028 | 436 / 325 | 95.4% | 0.20 / 20.0% / 1 |
| `stage2_step120` | `maniskill` | 220/220 | 22.03 / 10.93 | 8,294 / 2,926 | 6,318 / 1,932 | 376 / 268 | 95.3% | 0.13 / 13.2% / 1 |
| `stage2_step120` | `robopaint` | 30/30 | 22.67 / 18.62 | 10,900 / 8,899 | 7,011 / 3,620 | 481 / 478 | 96.9% | 0.00 / 0.0% / 0 |
| `stage3_step140` | `libero` | 200/200 | 15.49 / 10.29 | 4,509 / 2,176 | 3,051 / 1,466 | 291 / 212 | 94.9% | 0.05 / 5.0% / 1 |
| `stage3_step140` | `liberopro` | 780/780 | 19.39 / 11.40 | 6,245 / 2,524 | 4,402 / 1,850 | 322 / 221 | 95.6% | 0.07 / 7.3% / 1 |
| `stage3_step140` | `robolab` | 240/240 | 24.09 / 14.02 | 8,292 / 3,306 | 6,102 / 2,206 | 344 / 236 | 96.0% | 0.10 / 10.4% / 1 |
| `stage3_step140` | `robodojo` | 270/270 | 56.41 / 25.52 | 27,180 / 9,234 | 20,288 / 6,806 | 482 / 362 | 92.9% | 3.46 / 90.7% / 9 |
| `stage3_step140` | `robouniverse` | 200/200 | 42.20 / 18.16 | 16,274 / 5,845 | 12,066 / 4,195 | 386 / 322 | 94.6% | 0.85 / 71.0% / 3 |
| `stage3_step140` | `robotwin` | 249/250 | 21.33 / 9.68 | 7,465 / 2,524 | 5,392 / 2,085 | 350 / 261 | 95.8% | 0.05 / 5.2% / 1 |
| `stage3_step140` | `metaworld` | 275/275 | 23.89 / 11.97 | 10,572 / 3,871 | 8,432 / 2,124 | 442 / 323 | 95.6% | 0.18 / 18.2% / 1 |
| `stage3_step140` | `maniskill` | 220/220 | 22.49 / 12.49 | 8,710 / 3,628 | 6,723 / 1,978 | 387 / 291 | 95.3% | 0.15 / 15.0% / 1 |
| `stage3_step140` | `robopaint` | 30/30 | 21.43 / 19.00 | 10,109 / 9,393 | 6,490 / 3,304 | 472 / 494 | 96.3% | 0.00 / 0.0% / 0 |

---

## 3. Tool Discipline & Action-Chunking Progression (All Episodes)

| Model | Env | Turn: `view` / `meas` / `exec` / `inv` | Call: `view` / `seg` / `bp` / `exec` | Exec Avg Actions (`1/2/3/4%`) |
|---|---|---:|---:|---:|
| `qwen3.8_27b_base` | `libero` | 6.8% / 41.6% / 46.5% / 5.0% | 7.2% / 27.8% / 16.0% / 49.0% | 2.02 (`40/30/17/13%`) |
| `stage3_step140` | `libero` | 2.6% / 28.8% / 68.5% / 0.1% | 2.6% / 28.7% / 0.1% / 68.6% | 3.12 (`9/22/17/52%`) |
| `qwen3.8_27b_base` | `liberopro` | 6.3% / 42.4% / 46.1% / 5.2% | 6.6% / 27.7% / 17.1% / 48.6% | 2.08 (`39/28/19/14%`) |
| `stage3_step140` | `liberopro` | 3.2% / 25.4% / 71.4% / 0.0% | 3.2% / 24.9% / 0.5% / 71.5% | 3.03 (`12/22/16/50%`) |
| `qwen3.8_27b_base` | `robolab` | 5.0% / 55.7% / 35.3% / 4.0% | 5.2% / 36.8% / 21.2% / 36.8% | 2.10 (`41/25/17/17%`) |
| `stage3_step140` | `robolab` | 3.2% / 27.2% / 69.5% / 0.1% | 3.2% / 26.1% / 1.1% / 69.6% | 2.79 (`17/29/13/42%`) |
| `qwen3.8_27b_base` | `robotwin` | 5.7% / 36.9% / 53.3% / 4.1% | 6.0% / 24.2% / 14.3% / 55.6% | 1.65 (`59/25/8/8%`) |
| `stage3_step140` | `robotwin` | 3.1% / 19.7% / 77.2% / 0.0% | 3.1% / 19.2% / 0.5% / 77.2% | 2.30 (`42/17/10/31%`) |
| `qwen3.8_27b_base` | `robouniverse` | 5.8% / 44.9% / 44.0% / 5.3% | 6.1% / 25.0% / 22.5% / 46.5% | 1.94 (`49/23/13/15%`) |
| `stage3_step140` | `robouniverse` | 2.9% / 18.2% / 78.9% / 0.0% | 2.9% / 16.7% / 1.6% / 78.9% | 2.56 (`30/20/13/36%`) |
| `qwen3.8_27b_base` | `maniskill` | 3.9% / 52.5% / 38.0% / 5.5% | 4.2% / 28.3% / 27.3% / 40.3% | 1.98 (`47/22/15/15%`) |
| `stage3_step140` | `maniskill` | 3.1% / 28.5% / 68.4% / 0.0% | 3.1% / 24.3% / 4.1% / 68.4% | 2.50 (`29/23/17/31%`) |

---

## Key Empirical Takeaways

1. **Monotonic 3-Stage RL Scaling**: 9-environment unweighted macro SR rises strictly monotonically from **20.89% (Base)** → **44.29% (Stage 1)** → **50.77% (Stage 2)** → **51.64% (Stage 3)** (`+30.75 pp`), and all-episode micro SR rises from **19.24%** → **49.59%** → **55.32%** → **56.33%** (`2.93×` Base).
2. **Stage 3 Sim2Real Perturbation Improves Clean Simulation on 8/9 Benchmarks**: Adding camera/depth/color/proprioception Sim2Real perturbations in Stage 3 (`step 120 → 140`) improves clean simulation performance on **8 of 9 benchmarks** (`LIBERO +6.00 pp`, `LIBERO-PRO +0.51 pp`, `RoboLab +4.58 pp` / `+3.27 score`, `RoboDojo +1.11 pp` micro / `+1.00 pp` macro, `RoboUniverse +1.00 pp`, `RoboTwin +0.40 pp`, `ManiSkill +1.82 pp`, `RoboPaint +0.92 score`), with only `MetaWorld` dipping (`62.80% → 58.60%`) where Stage 3 explicitly down-weighted MetaWorld in favor of 3D RGB-D manipulation.
3. **Strong Zero-Shot & OOD Generalization**: Across strictly held-out OOD suites (`LIBERO-PRO` 4-axis perturbations: `13.59% → 72.05%`; `RoboUniverse` unseen tasks: `10.00% → 24.50%`, AgileX Dual-Arm `4.00% → 16.00%`; `MetaWorld ML45-OOD` unseen tasks: `18.00% → 48.00% (S2) / 46.00% (S3)`; `RoboDojo` unseen layouts `20..24`: `3.83% → 9.17%` macro; `RoboPaint OOD`: `26.35 → 39.35`), RL gains transfer broadly without overfitting to training scenes.
4. **3×–10× Thinking Compression & Zero Truncation**: Multi-turn RL eliminates long-CoT rambling (`response_truncated`: `50.57% → 0.00%`), slashes invalid tool turns (`4.0–5.5% → 0.0–0.1%`), compresses completion tokens by `3.0×` overall (`33,270 → 11,040`) and up to `9.9×` on successful LIBERO trajectories (`21,582 → 2,176`), and develops disciplined multi-action chunking (`exec` chunk length `1.65–2.10 → 2.30–3.12`) with minimal redundant `back_project` calls (`14–27% → 0.1–4.1%`).
