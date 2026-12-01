---
name: simteleop-debug-manipulation
description: Diagnose why a sim-teleop primitive fails or why a verdict disagrees with what the camera shows — run the seeded scripted probe, read stage logs (IK convergence, joint limits, in-hand object pose), pull camera frames, and locate the cause (grasp geometry, hold posture, reach, verdict criterion, stale code on the box). Use when pick_vial or place_in_rack fail repeatedly, an episode is "success" but the object is visibly wrong, the agent loops on a tool, rates drop after a change, or a number needs tuning.
---

# Debug a manipulation primitive

Rule one: numbers and pictures must agree. Every diagnosis here ends with a camera frame of the
state the numbers describe. Rule two: change one thing, re-measure over the same seeds, write the
result into the code comment and the commit message.

## 1. Is the box running your code?

```bash
scripts/remote simteleop-status
scripts/remote 'grep -m1 "dev mode" /var/log/simteleop-up.log'   # "sources from /opt/simteleop/code" = your pushed code is what runs
scripts/remote 'cd /opt/simteleop/code && find sim common -name "*.py" ! -path "*__pycache__*" | sort | xargs cat | md5sum'
cat $(git ls-files sim common | grep '\.py$' | sort) | md5sum                                      # same hash?
```

Different hash → `scripts/push-code`. The env server resolves `simteleop_sim`/`simteleop_common`
through `PYTHONPATH=/opt/simteleop/code/...`, which shadows the copy installed in the simulator
venv; `simteleop-up --installed-code` runs that installed copy instead, so a surprising result after
a manual restart is worth checking against the `dev mode` line above.

## 2. Run the probe

`probe.py` next to this file: pick the nearest vial, place in the nearest free slot, print one JSON
line per seed with the stage facts, save a frame per seed.

```bash
B=$(scripts/remote --outputs | awk '/ExchangeBucketName/{print $2}')
aws s3 cp skills/simteleop-debug-manipulation/probe.py s3://$B/tmp/probe.py
scripts/remote --detach probe bash -c "aws s3 cp s3://$B/tmp/probe.py /tmp/probe.py && /home/ubuntu/simteleop/agent-venv/bin/python /tmp/probe.py 1001 1002 1003 1004 1005 1006 1007 1008 && aws s3 sync /tmp/probe/ s3://$B/tmp/probe/"
scripts/remote --wait probe 20                      # ~2.5 min per seed; the last line is "placed k/n (picks n/8)"
aws s3 sync s3://$B/tmp/probe/ outputs/probe/ && ls outputs/probe
```

Each line: `success`, `reason`, `pick.axis_in_gripper` (vial axis in the gripper frame after the
lift: `[~0, ~1, 0]` = along the jaw pivot; a large third component = leaning towards the fingertips
(−) or the body (+)), `tool_axis` at the hold, `tilt_above`/`tilt_release` (vial tilt before
lowering and at release), `final` (tilt, centre z, seated, placed), `wrist_min` (lowest `wrist_flex`
seen; −95/+95 = pinned), and per stage `[converged, pos_err_m, axis_err_deg, joints_deg]`.

For a quick end-to-end count rather than per-stage facts, the same four ops driven straight over the
TCP protocol (`reset`, `home`, `pick_vial`, `place_in_rack` on `127.0.0.1:7010`) are enough — the
pattern is in `docs/isaaclab3-port.md` under "How to continue".

## 3. Read the logs — known signatures

| Signature | Meaning | Where to look |
|---|---|---|
| a stage has `converged: false`, large `axis_err`, and a joint in `joints_deg` sits at its limit (`wrist_flex` ±95, `elbow_flex` −90/103, `shoulder_lift` ±100) | the posture is unreachable, not "too far": the orientation demand conflicts with the position. SO-101 rule of thumb: tool pitch below horizontal ≈ `shoulder_lift` + `elbow_flex` + `wrist_flex` − 10° — **measured on the old workshop asset, re-check it on the Isaac Lab 3.0 `so101` asset before relying on the number.** A tool pointing UP by α needs `shoulder_lift` + `elbow_flex` ≤ 85 − α, and low/near targets need that sum large → conflict | the hold orientation (`_hold_orientation`, `upright_hold_orientation`), the grasp tilt / regrip that sets the in-hand angle |
| `jaw closed without touching the vial` on a vial that needs pan (`vial_3`, pan ≈ 30°), with `shoulder_lift` +54…81° and `elbow_flex` −75…−91° in `joints_deg` | the IK converged in the elbow-**down** branch: the pose is right, the arm reached it from the wrong side and the fingers are not where the jaw closes. Not an IK bug — the Jacobian was verified against finite differences to 1e-3 (2026-11-27) | branch selection: the seed posture handed to `IKSolver`, and the roll about the tool axis in the grasp orientation |
| `axis_in_gripper` third component ≈ −0.5 after the pick | the vial leans 30° towards the fingertips (the 35° grasp tilt). Cap-up then needs tool-up 31° → the signature above. The regrip (`REGRIP_TILT_DEG`) should have brought it to ±0.25 | `pick_vial` regrip stage: did `regrip` converge? did `lift_clear` lift? |
| `in_hand` axis changes between `carry` and `lower` | the vial rotated in the jaw during the descent — its bottom caught the rim. Descend in two stages aimed on the vial's measured centre (as `place_in_rack` does), slow the insert | `descend_vial_to`, `aim_*_offset_m` |
| `success: true` but the frame shows the object leaning / in the wrong place | a verdict criterion is too loose or measures the wrong thing. Compare `final.cz` with a seated value measured in a known-good run of the *current* scene, not a remembered one: with the rack at world z 0.04, its base plate's top is at world 0.054 and its rim at world 0.113 | `geometry.vial_is_vertical` (`VERTICAL_COS_MIN` 0.90, i.e. ≤ 26°), `vial_is_seated` (lower end ≥ `SEATED_BELOW_ENTRY_M` 4 cm below the rim), `point_in_rack` |
| the vial is 6–8° from vertical and seated at release, then 21–36° in `final` | it leans on a rail *after* the release: the tutorial's rack is a cage (base plate, corner posts, top rails), so a vial that drops even 1 cm slides on the plate until a rail stops it. Compare `tilt_release` against `final.tilt`; if they disagree the placement is a release/retreat problem, not an insertion problem | the release and retreat at the end of `place_in_rack`: `INSERT_DEPTH_M`, how fast the jaw opens, when the lift starts |
| pick `rose 0–3 of 8 cm`, `still_in_contact: true` | the lift stalled at the reach limit while gripping (not a slip): the lift posture is unreachable; lift in a reachable orientation | `lift_clear`/`lift` joints_deg at limits |
| `jaw closed without touching the vial` | pose read before the approach nudged it, or the depth is wrong (finger in the mat stalls at TCP z 0.049) | `GRASP_DEPTH_M`, re-read before descending |
| the vial slips during a wrist roll or carry | the light squeeze (4° past stall) is the trade-off against bending the wrist; slow the motion rather than squeezing harder | `mo.gripper`, `move_joints` duration |
| `place_tool_axis` z < 0 while the hold should be tool-up (or vice versa) | the stand-up rotation picked the other end of a symmetric object (sign of a near-zero component) | `upright_hold_orientation(prefer_tool_dir=…, keep_end=…)` |
| agent episode fails while the probe succeeds | the agent chose a far slot / another vial, or a tool result confused it: read `runs/<ep>/episode_NNN.json` calls in order, check the prompt | `prompts.py`, tool docstrings |

## 4. Look at it

Frames from the probe (`outputs/probe/<seed>.jpg`) or ad hoc:

```bash
scripts/remote /home/ubuntu/simteleop/agent-venv/bin/python -c "from simteleop_agent.client import EnvClient;c=EnvClient();open('/tmp/f.jpg','wb').write(c.frame('external_D455')[0]);open('/tmp/e.jpg','wb').write(c.frame('ego')[0])"
scripts/remote aws s3 cp /tmp/f.jpg s3://$B/tmp/f.jpg && aws s3 cp s3://$B/tmp/f.jpg outputs/
```

Stills from a recorded episode. `ffmpeg` is on the host now (`10_system`/`60_sim_venv` install it),
so this is a plain command; write the still outside the dataset tree so `simteleop-publish` does not
pick it up:

```bash
scripts/remote bash -c 'mkdir -p /home/ubuntu/simteleop/stills && ffmpeg -v error -y -ss 30 -i /home/ubuntu/simteleop/datasets/<ds>/videos/observation.images.external_D455/chunk-000/file-00N.mp4 -frames:v 1 -update 1 /home/ubuntu/simteleop/stills/t30.jpg'
```

Copy it out via the bucket as above.

## 5. Fix, re-measure, record

- Change one constant or one stage. Push with `scripts/push-code`. Re-run the probe on the same seeds.
- Report `k/n` before and after, with the failure modes that remain.
- Write the measurement into the constant's comment (date, what was tried, numbers) and into
  the commit message. Add a geometry unit test if a rule changed. Do not loosen a verdict to raise a
  rate.

## Reference values (SO-101 vials-to-rack scene, Isaac Lab 3.0 tutorial assets)

**Objects.** Vial 11.65 cm × Ø3.4 cm (`VIAL_LENGTH_M` 0.1165, `VIAL_RADIUS_M` 0.017), cap = local
+z; vial centre on the mat z 0.045–0.057. Authored positions (0.20, −0.08), (0.26, −0.03),
(0.21, −0.15); `reset` adds ±2 cm and ±25°.

**Rack.** A cage, not a block with holes: 12 × 12 cm base plate whose top is at rack-local 0.014,
four corner posts, top rails 0.061–0.073. Hole centres rack-local (0, 0), (0.06, 0), (0.06, 0.06),
(0, 0.06); rack-local footprint −0.03…0.09 on both axes, so the origin is not a corner. Slot entry
is the rim at rack-local 0.073 — the asset's `top_*` marker prims float at 0.10 and must not be used
as the entry. Rack at world (0.18, 0.08, 0.04), so plate top ≈ world 0.054, rim ≈ world 0.113.

**Gripper.** EE body `gripper`, jaw body `moving_jaw_so101_v1`; TCP offset (0.01, 0.01, −0.09) in
the gripper frame, tool axis −z, jaw pivot along y (both measured on the workshop asset and carried
over; `SIMTELEOP_TOOL_AXIS` / `SIMTELEOP_TCP_OFFSET` override them without an edit). Jaw
`JAW_OPEN_RAD` 60°, `JAW_CLOSED_RAD` −8°.

**Asset joint limits (deg).** `shoulder_pan` ±110, `shoulder_lift` ±100, `elbow_flex` −90…103,
`wrist_flex` ±95, `wrist_roll` −157…163, `gripper` −13…115. `protocol.USD_JOINT_RANGE_DEG` is a
different table — the LeRobot −100..100 calibration mapping — and is deliberately slightly tighter;
the env server prints both at start-up so a mismatch is visible in its log.

**Rates and criteria.** 60 Hz control, 120 Hz physics, cameras at 30 Hz; 78 env steps/s on Newton
MJWarp with both cameras (28 on standalone PhysX). A placement counts at `tilt_deg` ≤ 26°
(`VERTICAL_COS_MIN` 0.90, the tutorial's own criterion for this rack) and `seated: true`.
Commanded targets lead the measured joints by at most `MAX_TARGET_LEAD_RAD` 20°, because the servos
sag 3–6° under gravity.

**Current baseline to beat** (scripted, Newton, 2026-11-27): 6 picks out of 12 episodes, 2 of those
6 placed. The failures are `vial_3`'s elbow branch and the post-release lean on the rack cage; see
`docs/isaaclab3-port.md`.
