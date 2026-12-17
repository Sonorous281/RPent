# ARX5 calibration and troubleshooting

Use the [setup and launch instructions](../../tools/rl/real_arx/README.md) to install the two Python environments, configure the station and define `arx_eval` and `arx_edge`. The [evaluation template](configs/real_arx.example.yaml) contains the `rua-r1` defaults. Check the effective settings for each run in `experiment.json`.

Both modes need both arm services and a separate camera service. A snapshot pairs the requested RGB-D views with both measured J6 poses. Each command reads a fresh control token. Dual-arm actions run sequentially without inter-arm collision planning.

| Mode | Origin | Views | Default turns |
|---|---|---|---|
| `--arm left` or `--arm right` | Active mount | `third_person`, `wrist` | 100 |
| `--arm dual` | Midpoint of mounts | `overview`, `left_wrist`, `right_wrist` | 100 |

ARX5 shares Franka's `run_toolkit_episode` loop. Each turn allows one tool call, up to four sequential actions in `execute_actions` and one output retry. Default inference uses `temperature=0.6`, `top_p=0.90`, `top_k=20`, `context_window=131072` and `compaction_max_tokens=115000`; history compaction keeps ten messages, four recent images and four recent reasoning turns. A plain-text completion can end the episode as `planner_completed`. The operator judges success.

The policy commands the grasp TCP in centimetres along table axes (+X forward, +Y left, +Z up). Roll, pitch and yaw use radians. The confirmation prompt shows J6 relative to the arm base in metres.

## Calibration

Run the offline checks before connecting the hardware. After starting the read-only services, capture all three views without calling the model or SAM3.

```bash
arx_eval --arm dual --check
arx_eval --arm right --check
arx_eval --arm dual --capture-only
```

Inspect `station_check.json`, `observation.json` and the first images under `$RIG/runs`. A small `max_roundtrip_error_m` verifies the inverse transform. Check physical accuracy separately.

| Check | What to verify |
|---|---|
| Mounts | Compare `spacing_m` and `origin_m` with the rig. The left mount has higher Y. The table height is relative to the selected origin. |
| Camera transforms | The head maps to the table. Each wrist maps to its own J6. Compare `table_from_base @ base_from_j6 @ j6_from_camera` with the saved wrist extrinsics. |
| Grasp TCP | Use `j6_to_tcp_m` as the fixed station reference. Measure the inner contact-pad midpoint from it along tool +Z. Set `motion.pad_shift_open_m` in metres. If the midpoint moves, set `pad_shift_closed_m` too and verify the linear interpolation at half motor travel. Check both arms against `j6_to_pad_open_m` and `j6_to_pad_closed_m` in `station_check.json`. |
| Open fingertips | In `eval.yaml`, `motion.open_fingers` defaults to null. Measure from the unshifted station reference to the outer edges of the open fingertips along tool X and Y (`half_width_m`, `half_depth_m`) and to the tip along +Z (`extension_m`). Set `table_clearance_m` for the station. All four values use metres. |

The controller checks fingertip clearance above the table. Keep `extension_m` unchanged when adjusting only the pad centre.

For an aligned, near-vertical descent with open jaws, the head measures target height and the active wrist measures the drop on both sides. A raised support can shorten the descent to preserve fingertip clearance (`fingertip_support_limit`).

Set `motion.open_fingers.min_overlap_m` to enable shallow-grasp correction (default off, maximum 8 mm). Only a descent immediately followed by a close on the same arm in one batch qualifies. The evaluator reuses recorded frames. A wrist mask can locate the target when no head mask matches. Both cameras must agree on the target height.

The lowest fingertip should clear the support and reach the requested overlap below the visible top. A raised surface on both sides takes priority over the table. A table fallback requires consistent evidence on both sides and room below the planned tip. Extra descent is bounded by the vertical distance from the grasp TCP to the lowest tip. If the correction is too large or support is uncertain, the requested height is retained subject to table clearance. `fingertip_grasp_overlap` reports a target adjustment without confirming contact.

Check at least three non-collinear table marks near the centre and edges. Sample `array[row, col]` in `<camera>_world.npz/00.npz` away from holes and edges. Convert to policy centimetres with `100 * (point_m - origin_m)`.

- A common XY offset across marks suggests a head transform error. Check the local `station.yaml` for a correction already applied. Measure residuals again after recalibration.
- If the error rotates with the wrist, check the camera assignment, transform direction and J6 reference.
- Check `capture_attempts` and `depth_valid_ratio` in `<camera>_calibration.json/00.json`. By default, initial coverage below 15% on any selected view triggers up to four captures in total. A final ratio below 5% stops the run.

## Perception and placement

With a model configured, `arx_eval --observe-only` stops before the first action. Compare masks, `world_xyz`, `top_z_cm` and the proposed TCP in `conversation.json` with the same step in `states.json` and the camera images.

| Symptom | Interpretation and action |
|---|---|
| Object centre shifts toward the head camera | Dense side walls can bias the median. ARX5 and Franka trim distant XY outliers and use the midpoint of the 5th and 95th percentiles on each axis across the full height range. This applies to at least 20 points with median height at least 20 mm above the table by default. Z stays at the median. Verify partial views and masks with substantial background from another angle. |
| `geometry_warning` | Check `mask_edges` and the valid depth ratio. A clipped mask or less than 50% valid depth triggers a warning. `right` means the right edge of the selected image. |
| A cropped dish appears off-centre | `center_method: circular_rim` fits XY from the visible rim when the arc and dish floor support it. Otherwise the visible median remains. Compare the wrist view. |
| Fingers reach the table early | With `open_fingers` configured, a descent can be shortened before IK. The motion service checks all four tip corners at the existing trajectory samples, including turns and lateral moves. For `fingertip_table_limit`, check whether Z was adjusted or no motion was sent. Lift before turning near the table. Restart both motion services after upgrading to load this check. |
| The load is placed too low | Account for the receiving surface and the distance from the TCP to the load bottom. Placement uses the requested TCP height without another depth capture. |

## Motion and recovery

Check `motion_id` and `timing_ms` in `run.log` for planning, streaming and settling times. The read-only RPC `env.get_motion_progress` reports the current phase. IK preview does not check obstacles or cable clearance.

| Result | What happens next |
|---|---|
| `ik_rejected` on approach | For a near-vertical open gripper and a reliable head mask, the evaluator previews lower hovers at 7, 6 and 5 cm above the object. The first reachable hover is returned as a single `execute_actions` suggestion. Check clearance before retrying. A matching retry prioritizes the verified jaw orientation and previews the path again. |
| `hover_orientation_restored` | An XYZ-only retry near the suggested hover reuses the previewed orientation. If `approach_orientation_missing` appears, specify the full pose. |
| `transport_tilt` | After IK rejection during a verified lift or carry, the example tries 5°, 8°, 10° and 12° at the same XYZ with at least 3° joint margin. An explicit orientation gets a suggestion only. An implicit target at least 2 mm below the highest measured carry position restores the prior orientation, independent of the endpoint tolerance. Set `motion.transport_tilts_deg: []` for level loads. |
| `parallel_jaw_flip` | Symmetric jaws can use a shorter equivalent turn. Only open jaws retry the other orientation on IK rejection. In-place turns with a load keep the requested orientation. Disable `parallel_jaw_symmetry` for direction-sensitive loads. |
| `start_orientation_restored` | On an open-jaw XYZ return, the start, current and target TCP must be at least 10 cm high. Moving at least 2 cm closer and within 4 cm of the start restores orientation in one move. From 4 to 8 cm restoration is an IK fallback. |
| `closed_unconfirmed` | The jaws reached the closed endpoint. The batch can continue, but the grasp is unconfirmed. Inspect the latest view and locate the target again before another attempt. |
| `opening_differs` with `stationary_contact` | The batch can continue to a lift. Verify the object moves with the gripper. A repeated close checks the measured contact without closing again. |
| `blocked` | The arm stopped short. Contact is unconfirmed. The batch stops. A repeat farther along the same path with the same token sends no motion. Replan from the measured pose. |
| `max_steps`, `gripper_timeout` or `contact_changed` | The batch stops and the episode can continue. Check the pose, opening and images first. |
| Lift after release fails IK | With unchanged orientation and token, a near-vertical retreat can get a half- or quarter-height suggestion. The evaluator waits for a new command. |
| `execution_unknown` | Motion is disabled. Inspect the arm, controller and load before deciding how to recover. Avoid replaying the command. |

For `not_reached`, compare `initial`, `before_ack` and `after_ack` in the log. The default recheck limits are 8 mm at the TCP, 5 mm at J6 and 3° of rotation. The arm must be stationary and the grip stable. A verified move reports `completed_within_tolerance` without replay.

With `hold_sent=True`, the controller replaced a pending goal with the measured joints and sampled the wrist after the hold took effect. The arm may still be short of the goal. Check the logged error if acknowledgement fails.

## End the episode and reset

Mark success with `s` or failure with `f` at the operator prompt. Without a verdict the policy can start another pickup. Check `outcome.json`.

Returning to the initial TCP pose can leave different joint angles. Preview joint home with `arx_edge robots.arx5.reset --config "$RIG/station.yaml" --arm both`. Inspect both paths before adding `--execute`, which opens the grippers first. The 1° encoder allowance applies only to the measured starting joints. A home timeout requires all joints within 2°, open jaws and the original 5 mm TCP and J6 and 3° orientation limits.
