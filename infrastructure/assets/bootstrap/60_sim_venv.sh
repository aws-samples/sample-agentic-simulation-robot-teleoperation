#!/usr/bin/env bash
# Build the simulator environment: the tutorial's own locked `uv` project (Isaac Lab 3.0.0, Python
# 3.12, torch cu130, standalone PhysX + RTX libraries) with our env-server package and a LeRobot
# dataset writer added. Kit-less: there is no Isaac Sim, no container and no NGC image. First run
# downloads ~8 GB of wheels; allow 5-10 minutes. Installed as `simteleop-build-sim` for retries.
set -xeuo pipefail
# shellcheck disable=SC1091
. /etc/simteleop.env
TUT=/home/ubuntu/simteleop/tutorial
CODE=/opt/simteleop/code
U="sudo -u ubuntu -H env HOME=/home/ubuntu PATH=/home/ubuntu/.local/bin:$PATH"
export DEBIAN_FRONTEND=noninteractive
# ffmpeg encodes the dataset videos; the GL/X libraries are what the standalone RTX renderer and the
# optional OpenGL viewer load. The desktop step already brings most of them on a DCV image.
apt-get update -y
apt-get install -y --no-install-recommends ffmpeg libgl1 libglu1-mesa libxrandr2 libxinerama1 libxcursor1 libxi6 libxkbcommon0 libegl1 libvulkan1
# uv: one static binary in the user's ~/.local/bin. The venv contents are fixed by the tutorial's
# uv.lock, not by the uv version; SIMTELEOP_UV_VERSION=x.y.z pins the installer if that matters.
if ! $U uv --version >/dev/null 2>&1; then
    $U bash -c "curl -LsSf https://astral.sh/uv/${SIMTELEOP_UV_VERSION:+$SIMTELEOP_UV_VERSION/}install.sh | sh"
fi
$U uv --version
cd "$TUT"
if [ -d .venv ] && [ "${FORCE:-0}" = "1" ]; then rm -rf .venv; fi
# The tutorial's lock is the source of truth for every Isaac Lab wheel; --locked refuses to resolve
# anything the lock does not already pin. ovphysx/ovrtx are the standalone PhysX and RTX backends.
$U uv sync --locked --extra ovphysx --extra ovrtx
PY=$TUT/.venv/bin/python
# The tutorial's lock pairs ovphysx 0.5.11 with ovrtx 0.5.0 / ovstage 0.1.1, whose OmniClient runtimes
# do not match: ovphysx then refuses to start ("Refusing OmniClient outside the matched OVStage
# runtime", measured 2026-11-27). Isaac Lab 3.0.0 pins a matched trio in its own `ov` extra; use that.
# (Also moves `packaging` to 23.x: ovphysx caps it below 24.)
$U uv pip install --python "$PY" --extra-index-url https://pypi.nvidia.com \
    "ovphysx==${SIMTELEOP_OVPHYSX:-0.6.4.72118723}" "ovrtx==${SIMTELEOP_OVRTX:-0.5.1.385782}" "ovstage==${SIMTELEOP_OVSTAGE:-0.2.1.385922}"
# Our packages, non-editable, into the same venv. Built from a copy the user owns (the synced tree
# is root-owned). simteleop-up runs the synced sources via PYTHONPATH by default; this baked copy is
# what `simteleop-up --installed-code` runs.
SRC=$($U mktemp -d)
cp -r "$CODE/common" "$CODE/sim" "$SRC/" && chown -R ubuntu:ubuntu "$SRC"
$U uv pip install --python "$PY" --no-deps "$SRC/common" "$SRC/sim"
rm -rf "$SRC"
# LeRobot for the dataset writer. --no-deps so nothing in the tutorial's lock (torch, numpy) moves;
# the handful of imports the dataset module needs are listed in sim/pyproject.toml [lerobot].
$U uv pip install --python "$PY" --no-deps "lerobot @ git+https://github.com/huggingface/lerobot.git@${SIMTELEOP_LEROBOT_REF:-v0.7.0}"
REQ=$(mktemp); chmod 0644 "$REQ"
(cd "$CODE/sim" && "$PY" - <<'EOF'
import tomllib
d = tomllib.load(open("pyproject.toml", "rb"))
print("\n".join(d["project"]["optional-dependencies"]["lerobot"]))
EOF
) > "$REQ"
$U uv pip install --python "$PY" -r "$REQ"
rm -f "$REQ"
# Self-test: the stack imports, sees the GPU, and the tutorial assets are real files.
$U "$PY" - <<'EOF'
import importlib.metadata as m, torch, warp
import isaaclab_tutorial.assets as a
print("isaaclab", m.version("isaaclab"), "torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("warp", warp.__version__, "ovphysx", m.version("ovphysx"), "ovrtx", m.version("ovrtx"))
missing = a.validate_assets()
assert not missing, f"missing tutorial assets: {missing}"
import simteleop_sim, simteleop_common
import lerobot.datasets.lerobot_dataset
print("sim venv ok")
EOF
