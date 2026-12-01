#!/usr/bin/env bash
# Clone NVIDIA's Isaac Lab Tutorial at the pinned commit. The SO-101 robot config, the vial/rack/desk
# USDs, the contact material and the task configuration we subclass all come from there; this
# repository copies none of them. The USD assets are Git LFS objects.
set -xeuo pipefail
# shellcheck disable=SC1091
. /etc/simteleop.env
DEST=/home/ubuntu/simteleop/tutorial
command -v git-lfs >/dev/null || { export DEBIAN_FRONTEND=noninteractive; apt-get update -y; apt-get install -y git-lfs; }
if [ ! -d "$DEST/.git" ]; then
    sudo -u ubuntu git clone "$SIMTELEOP_TUTORIAL_REPO" "$DEST"
fi
cd "$DEST"
sudo -u ubuntu git fetch -q origin
sudo -u ubuntu git checkout -q "$SIMTELEOP_TUTORIAL_COMMIT"
sudo -u ubuntu git lfs install --local
sudo -u ubuntu git lfs pull
echo "tutorial at $(sudo -u ubuntu git rev-parse HEAD) ($(sudo -u ubuntu git log -1 --format=%cd))"
# LFS pointers are ~130-byte text files; a real USD is far larger.
for f in vial.usda rack.usda desk.usda; do
    p=src/isaaclab_tutorial/assets/workshop/$f
    test -f "$p"
    [ "$(stat -c %s "$p")" -gt 1000 ] || { echo "!! $p is still an LFS pointer"; exit 1; }
done
test -f uv.lock
install -d -o ubuntu -g ubuntu /home/ubuntu/simteleop/datasets /home/ubuntu/simteleop/logs
