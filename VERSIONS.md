# Pinned versions

| Component | Version | Where pinned |
|---|---|---|
| Isaac Lab Tutorial | commit `917689a8876cfc154ab0216d5f378622ab9d1322` (2026-11-23) | `cdk.json` → `/etc/simteleop.env` → `50_tutorial_checkout.sh` |
| Isaac Lab | 3.0.0 | the tutorial's `uv.lock` |
| OV libraries | `ovphysx` 0.6.4.72118723, `ovrtx` 0.5.1.385782, `ovstage` 0.2.1.385922 — the matched trio Isaac Lab 3.0.0 pins in its `ov` extra; the tutorial's own lock pairs `ovphysx` 0.5.11 with `ovrtx` 0.5.0, and `ovphysx` then refuses to start ("Refusing OmniClient outside the matched OVStage runtime") | `60_sim_venv.sh` |
| LeRobot | `v0.7.0` | `60_sim_venv.sh` (installed `--no-deps`; the dataset-side imports it needs are listed in `sim/pyproject.toml` `[lerobot]`) |
| Python in the sim venv | 3.12 (uv-managed) | the tutorial's `uv.lock` |
| torch | 2.11.0+cu130 | the tutorial's `uv.lock` |
| strands-agents | 1.57.1 | `agent/pyproject.toml` |
| boto3 | ≥ 1.40 | `agent/pyproject.toml` |
| aws-cdk-lib | 2.180.0 | `infrastructure/requirements.txt` |
| Default model | `global.openai.gpt-6-astra` (Bedrock inference profile) | `cdk.json` `agentModelId`; runtime `SIMTELEOP_AGENT_MODEL` |
| AMI | latest Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) — no driver pin; NVIDIA driver 595 verified | `app.py` `amiNameFilter`; override `-c amiNameFilter=`/`-c amiId=` |
| Instance | `g7e.4xlarge` (RTX PRO 6000 Blackwell) default; `g6e.4xlarge` (L40S) verified 2026-11-27 in ap-northeast-2 | `cdk.json`, `-c instanceType=` |

Moving the tutorial pin: change `tutorialCommit`, redeploy or edit `/etc/simteleop.env`, re-run
`sudo bash /opt/simteleop/code/bootstrap/50_tutorial_checkout.sh` and `FORCE=1 sudo simteleop-build-sim`.
Check that `sim/simteleop_sim/task_cfg.py` still subclasses the tutorial's `SO101VialEnvCfg` cleanly,
and that the joint and body names in `common/simteleop_common/protocol.py` and
`sim/simteleop_sim/scene_state.py` are unchanged.
