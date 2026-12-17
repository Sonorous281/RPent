# ARX5 real-world evaluation

Run RL Harness V2 on a dual X5 2023 station. Single-arm episodes also need both SocketCAN interfaces and three RealSense cameras. A separate camera service reads both poses and returns the selected views. Dual-arm actions run sequentially without inter-arm collision planning.

[中文指南](README.zh-CN.md)

Follow the [ARX5 deployment and troubleshooting guide](../../../robots/rl/REAL_ARX_GUIDE.md) to verify frames, depth and masks on first use or after transferring calibration.

## Install

Use Ubuntu 24.04 x86_64, uv, Python 3.11 and 3.12. Run commands from the RPent source checkout containing this adapter. The evaluator and the hardware services use separate environments. This checkout adapts [RPent's ARX5 motion and camera modules](https://github.com/RLinf/RPent/tree/ab9af4932367e65c9bf5f7f3fad2691fee671df8/robots/arx5). Install the RLinf driver and vendor SDK separately. The SDK binaries require CPython 3.12.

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

## Configure and observe

Set `camera_endpoint` in `station.yaml` to a loopback HTTP URL with an unused port, such as `http://127.0.0.1:59296`.

In `station.yaml`, fill in the base-to-table transforms, six home joint angles in radians per arm, quoted camera serial numbers and resolutions. Use rigid 4×4 transforms with translations in metres. Map the head optical frame to the table and each wrist optical frame to its J6. Verify the J6-to-grasp offset. Set the CAN mapping and jaw axis in `eval.yaml`. For open-jaw table clearance, measure the [fingertip geometry](../../../robots/rl/REAL_ARX_GUIDE.md#calibration) before setting `motion.open_fingers`.

```bash
"$RIG/eval/bin/python" -m tools.rl.run_real_arx --config "$RIG/eval.yaml" --check
"$RIG/eval/bin/python" -m pytest -q tests/unit_tests/robots/arx5 tests/unit_tests/robots/rl/test_real_arx.py
```

These checks run offline. Starting a service connects the SDK and may change motor state. Check that the station is free, CAN interfaces are up, an operator is present and the emergency stop is accessible. Share a lock directory across processes. In each terminal, start in the repository root and define these helpers.

```bash
export RIG="$HOME/arx5-station"
arx_edge() {
  PYTHONPATH="$PWD:$RIG/RLinf:$RIG/ARX5_beta" "$RIG/edge/bin/python" -m "$@"
}
arx_eval() {
  RPENT_RUNS_DIR="$RIG/runs" "$RIG/eval/bin/python" -m tools.rl.run_real_arx --config "$RIG/eval.yaml" "$@"
}
```

Match the arm ports and CAN interfaces to your configuration. Run one line per terminal, in order.

```bash
arx_edge robots.arx5.env_server --arm left --can-port can1 --port 55283 --lock-dir "$RIG/locks"
arx_edge robots.arx5.env_server --arm right --can-port can3 --port 59295 --lock-dir "$RIG/locks"
arx_edge robots.arx5.camera_server --station-config "$RIG/station.yaml"
arx_eval --arm dual --capture-only
```

`--capture-only` saves one observation without calling the model or SAM3. The evaluator retries if the initial depth data is insufficient. Inspect the images and `observation.json` under `$RIG/runs`. Verify back-projection at known points, table height, jaw direction and home positions.

## Run an episode

Follow the [Franka setup](../real_franka/README.md) to start SGLang and SAM3. In `$RIG/eval.yaml`, set `arm`, `task`, `inference.model_url` and `inference.sam3_endpoint`. Set `inference.model_name` to the exact ID returned by `/v1/models`.

```bash
arx_eval --check
arx_eval --observe-only
```

`--check` prints the settings offline. With a model URL, `--observe-only` stops before the first action. Check the effective settings in `experiment.json`.

For another batch, copy `eval.yaml` to `$RIG/eval-b.yaml`, edit the copy and run `arx_eval --config "$RIG/eval-b.yaml" --check`. Each file contains the full evaluation settings. The `station` path is relative to the selected file. Command-line flags override individual settings. `--model` accepts a `model_aliases` key or a served ID. `--model-name` takes precedence. Unified `rua-r1` 128K TTS evaluation defaults apply (`temperature=0.6`, `top_p=0.90`, `top_k=20`, `max_tokens=8192`, `context_window=131072`, `compaction_max_tokens=115000`, `keep=10/4/4`, `max_parallel_read_calls=1`, `max_turns=100` for both single and dual arm).

After verification, restart the active arm services with `--enable-motion`. The optional `--path-speed-m-s` limit ranges from 0.046 (default) to 0.080 m/s. For joint home, also pass `--enable-joint-home`. Preview with `arx_edge robots.arx5.reset --config "$RIG/station.yaml" --arm right`. Check clearance before adding `--execute` to open the gripper and return home.

Replace `--observe-only` with `--confirm` and press Enter at each action prompt to execute, or type `n` to stop. Enter `s` or `f` at the end of a turn to record success or failure. Inspect `outcome.json` and `conversation.json`. If execution is uncertain, inspect the station before issuing any further commands.

Use `arx_eval --no-confirm` for autonomous execution. See [motion and recovery](../../../robots/rl/REAL_ARX_GUIDE.md#motion-and-recovery) for IK, contact and timeout handling.
