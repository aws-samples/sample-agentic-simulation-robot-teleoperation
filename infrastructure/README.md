# Infrastructure

One CDK stack (`infra/simteleop_stack.py`): VPC with public subnets in every AZ (no NAT), an encrypted S3
exchange bucket, an instance role (SSM, the bucket, the DCV licence bucket, Bedrock invoke), an
operator role (SSM on this instance, start/stop, the bucket), a security group with no ingress, and
one GPU instance whose user data pulls this repository's code from the bucket and runs the bootstrap.

## Deploy

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
cdk bootstrap                       # once per account/region
cdk deploy -c dcvAllowedCidr=$(curl -s https://checkip.amazonaws.com)/32 \
           -c operatorPrincipalArns=arn:aws:iam::<account>:role/<the role you operate from>
```

`operatorPrincipalArns` is required: the operator role is root on the box over SSM, so its trust
policy names the principals (comma-separated or a JSON list). `-c allowAccountRootOperator=true`
trusts every principal in the account instead — only for an account nobody else uses.

Context knobs (`-c key=value` or `cdk.json`): `instanceType` (default `g7e.4xlarge`; `g6e.4xlarge`
for Ada), `availabilityZone` (retry a capacity shortage), `rootVolumeGb` (200), `amiId`,
`amiNameFilter` (default: the latest `Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) *`
— no driver pin any more, because kit-less Isaac Lab 3.0 runs on the AMI's current driver),
`dcvAllowedCidr`, `operatorPrincipalArns`, `tutorialRepo` and `tutorialCommit` (NVIDIA's
[IsaacLabTutorial](https://github.com/isaac-sim/IsaacLabTutorial) and the commit the box checks out;
see `VERSIONS.md`), `agentModelId`, `enableAgentBedrock`, `retainDataOnDestroy`,
`allowAccountRootOperator`.

The instance role is prefix-scoped on the bucket: read on `code/` (what user data executes at boot),
read/write on `datasets/`, `runs/`, `tmp/`; the bucket is versioned. `scripts/push-code` uploads code
with the caller's own credentials, not the instance's.

Typical timings on a `g6e.4xlarge`: `cdk deploy` under 5 minutes, first boot about 12 minutes to
"the platform is ready" (the simulator virtualenv build dominates: ~4 minutes and ~8 GB of wheels),
`simteleop-up` about 1.5–2 minutes to "ready", an agent episode about 3 minutes.

## First boot

`assets/bootstrap/00_bootstrap.sh` runs numbered, idempotent steps and logs to
`/var/log/simteleop-bootstrap.log`:

| Step | Does | Time |
|---|---|---|
| 10_system | packages, desktop for DCV, limits, `/home/ubuntu/simteleop` | 3 min |
| 20_dcv, 25_dcv_permissions | NICE DCV server, virtual session `simteleop`, xauth readable by the env server, boot-time recreation unit (also installed as `simteleop-fix-display`) | 2 min |
| 40_operator_commands | `simteleop-*` on PATH | — |
| 50_tutorial_checkout | clone NVIDIA's Isaac Lab Tutorial at the pinned commit and pull its Git LFS assets (the vial / rack / desk USDs); installs `git-lfs` if the AMI lacks it | 1 min |
| 60_sim_venv | the tutorial's own locked `uv` project (Isaac Lab 3.0.0, Python 3.12, torch cu130, standalone PhysX + RTX), the matched `ovphysx`/`ovrtx`/`ovstage` trio, our `common`/`sim` packages and LeRobot, in `/home/ubuntu/simteleop/tutorial/.venv` | 4 min (~8 GB) |
| 70_agent_venv | Strands + boto3 + our agent package in `/home/ubuntu/simteleop/agent-venv` | 1 min |

Re-run after fixing a step: `sudo bash /opt/simteleop/code/bootstrap/00_bootstrap.sh`. Rebuild the
simulator virtualenv from scratch: `FORCE=1 sudo simteleop-build-sim`.

## Updating the code on a running box

From the repository root, with credentials for the account: `scripts/push-code`. It syncs `common/
sim/ agent/ docs/` and `infrastructure/assets/{bin,bootstrap}` to `s3://<bucket>/code/` (the same
layout the first boot pulls), syncs them onto the box, reinstalls the agent package into its venv,
refreshes the `simteleop-*` commands and restarts the env server. `simteleop-up` runs the synced
sources from `/opt/simteleop/code` on `PYTHONPATH` by default, which shadows the copy installed in
the simulator virtualenv, so sim-side changes need no rebuild; `simteleop-up --installed-code` runs
the baked copy instead. Rebuild the virtualenv only when the tutorial pin or the simulator's
dependencies change: `FORCE=1 sudo simteleop-build-sim`. `cdk deploy` uploads the same code as part
of the stack (the `Code*` bucket deployments).

## First boot never comes online

If the instance never reaches SSM (`scripts/remote --outputs` resolves it, but no command runs and
the instance never shows as `Online` in Systems Manager), check whether the account has **VPC Block
Public Access** in `block-ingress` mode. In that mode an instance with a public IP gets no egress
through the internet gateway at all: the console log shows `SSM Agent unable to acquire credentials
... dial tcp ...:443: i/o timeout`, the bootstrap hangs on its first `aws s3 sync`, and Reachability
Analyzer reports `VPC_BLOCK_PUBLIC_ACCESS_ENABLED`. The fix is a VPC BPA **exclusion** on this
stack's VPC with `allow-bidirectional` (`allow-egress` alone does not unblock it); the security
group keeps its no-inbound posture. The stack does not create the exclusion, because VPC BPA is an
account-level setting.

## Cost

The instance is billed while running; `scripts/remote --stop` (or `aws ec2 stop-instances`) when idle —
the Elastic IP and the data are kept. The instance is the expensive part; the bucket and roles are
negligible. Prices and measured usage: [`docs/costs.md`](../docs/costs.md).
