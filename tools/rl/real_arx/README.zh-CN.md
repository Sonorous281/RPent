# ARX5 真机评测

在同一台控机上用 RL Harness V2 评测双臂 X5 2023 工位。即使只测一只手臂，也需要两路 SocketCAN 和三台 RealSense。独立相机服务读取双臂位姿，按需返回图像。双臂按顺序执行动作，没有双臂避碰规划。

首次运行或迁移标定时，先按 [ARX5 真机标定与验收](../../../robots/rl/REAL_ARX_GUIDE.md) 核对坐标系、深度和目标掩码。

## 安装

使用 Ubuntu 24.04 x86_64、uv、Python 3.11 和 3.12。从 RPent 源码根目录运行。评测和硬件服务分别使用两个环境。运动与采集模块来自 [RPent 的 ARX5 实现](https://github.com/RLinf/RPent/tree/ab9af4932367e65c9bf5f7f3fad2691fee671df8/robots/arx5)。驱动和厂商 SDK 另行安装。SDK 的二进制扩展要求 CPython 3.12。

```bash
export RIG="$HOME/arx5-station"
mkdir -p "$RIG/locks"
git clone --branch rua-r1 https://github.com/zhexuanxu/RLinf.git "$RIG/RLinf"
git -C "$RIG/RLinf" checkout --detach 405376004d31ad72da916145d1330c38fb7b4eba
git clone https://github.com/ARXroboticsX/ARX5_beta.git "$RIG/ARX5_beta"
git -C "$RIG/ARX5_beta" checkout --detach 6768e886935c7a8a368e4dc29adfe10a8b7ca473
uv venv --python 3.11 "$RIG/eval"
uv pip install --python "$RIG/eval/bin/python" -e '.[test]'
uv venv --python 3.12 "$RIG/edge"
uv pip install --python "$RIG/edge/bin/python" -r tools/rl/real_arx/edge-requirements.txt
uv pip install --python "$RIG/edge/bin/python" --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
uv pip check --python "$RIG/edge/bin/python"
cp -n robots/arx5/config/example.yaml "$RIG/station.yaml"
cp -n robots/rl/configs/real_arx.example.yaml "$RIG/eval.yaml"
```

## 配置与观测

在 `station.yaml` 中为 `camera_endpoint` 指定本机回环地址和空闲端口，例如 `http://127.0.0.1:59296`。

在 `station.yaml` 填写双臂基座到桌面的变换、各臂六个回零关节角（弧度）、相机序列号（加引号）和分辨率。外参均为 4×4 刚体变换，平移用米。顶相机光学系转到桌面，腕相机光学系转到对应 J6。在 `eval.yaml` 核实 CAN 分配和夹爪闭合轴。按实物核对 J6 到抓取点的偏移。如需限制空爪下降高度，先[测量指尖尺寸](../../../robots/rl/REAL_ARX_GUIDE.md#calibration)，再填写 `motion.open_fingers`。

```bash
"$RIG/eval/bin/python" -m tools.rl.run_real_arx --config "$RIG/eval.yaml" --check
"$RIG/eval/bin/python" -m pytest -q tests/unit_tests/robots/arx5 tests/unit_tests/robots/rl/test_real_arx.py
```

以上检查不连接设备。启动服务会连接 SDK，可能改变电机状态。确认工位无人占用、CAN 接口已就绪、急停可用且有人看护。所有进程共用锁目录。各终端进入源码根目录并定义以下变量和函数。

```bash
export RIG="$HOME/arx5-station"
arx_edge() {
  PYTHONPATH="$PWD:$RIG/RLinf:$RIG/ARX5_beta" "$RIG/edge/bin/python" -m "$@"
}
arx_eval() {
  RPENT_RUNS_DIR="$RIG/runs" "$RIG/eval/bin/python" -m tools.rl.run_real_arx --config "$RIG/eval.yaml" "$@"
}
```

核对机械臂端口和 CAN 接口，按顺序在四个终端分别执行一行。

```bash
arx_edge robots.arx5.env_server --arm left --can-port can1 --port 55283 --lock-dir "$RIG/locks"
arx_edge robots.arx5.env_server --arm right --can-port can3 --port 59295 --lock-dir "$RIG/locks"
arx_edge robots.arx5.camera_server --station-config "$RIG/station.yaml"
arx_eval --arm dual --capture-only
```

`--capture-only` 只保存一组观测，不调用模型或 SAM3。初始深度不足时会重采。查看 `$RIG/runs` 下的图像和 `observation.json`，用已知位置核验反投影、桌面高度、夹爪方向和回零位。

## 评测

按 [Franka 评测指南](../real_franka/README.md) 启动 SGLang（默认 `--context-length 131072`）和 SAM3。在 `$RIG/eval.yaml` 中填写 `arm`、`task`、`inference.model_url` 和 `inference.sam3_endpoint`。将 `inference.model_name` 设为 `/v1/models` 返回的模型 ID。`--model` 接受 `model_aliases` 中的别名或服务端模型 ID，`--model-name` 优先。默认采用统一的 `rua-r1` 128K TTS 评测参数（`temperature=0.6`、`top_p=0.90`、`top_k=20`、`max_tokens=8192`、`context_window=131072`、`compaction_max_tokens=115000`、`keep=10/4/4`、`max_parallel_read_calls=1`，单臂与双臂均默认 `100` 轮）。

```bash
arx_eval --check
arx_eval --observe-only
```

`--check` 离线打印配置。指定模型地址后，`--observe-only` 会在执行首个动作前停止。可在 `experiment.json` 中核对生效参数。

换一批实验时，可将 `eval.yaml` 复制到 `$RIG/eval-b.yaml`，修改后运行 `arx_eval --config "$RIG/eval-b.yaml" --check`。每份文件都包含完整的评测配置。`station` 的相对路径以所选配置文件所在目录为准。命令行参数可覆盖对应的配置项。

核验后，给参与实验的手臂服务加 `--enable-motion` 并重启。可用 `--path-speed-m-s` 设置速度上限，取值为 0.046（默认）至 0.080 m/s。若要回零，同时加 `--enable-joint-home`。先用 `arx_edge robots.arx5.reset --config "$RIG/station.yaml" --arm right` 预览，核实路径后加 `--execute` 才会张开夹爪并回零。

将评测命令中的 `--observe-only` 换成 `--confirm`，在动作提示处按回车执行，输入 `n` 则停止本轮。轮末输入 `s` 或 `f` 标记成功或失败。检查 `outcome.json` 和 `conversation.json`。执行结果不确定时先检查现场，避免重发动作。

自主评测用 `arx_eval --no-confirm`，无需逐步按回车。详见[抓取、搬运与异常处理](../../../robots/rl/REAL_ARX_GUIDE.md#motion-and-recovery)。
