# Security

How the deployment is protected, what the trade-offs of a single-user research instance are, and
what to change before sharing the instance or the account.

## In place

- No inbound rule; shell access over SSM only; DCV port 8443 opens only for the one CIDR you pass.
- The instance role reads `code/` in its bucket and writes only `datasets/`, `runs/` and `tmp/`, so
  the code the instance executes at boot cannot be rewritten from the instance. The bucket is
  versioned, encrypted, TLS-only and blocks public access. The role also reads the regional DCV
  licence bucket and may call `bedrock:InvokeModel*`.
- The operator role (root on the instance via SSM, start/stop, the bucket) trusts only the principals
  named in `operatorPrincipalArns`; it cannot terminate the instance, see other buckets or call
  Bedrock.
- IMDSv2 required, EBS encrypted, no long-lived credentials anywhere: the agent uses the instance
  role, and `/etc/simteleop.env` holds only identifiers.
- The model cannot change what counts as success or reach a shell: tools take typed arguments, the
  environment server clamps them to joint limits, verdicts are computed from simulator state, and the
  episode runner re-judges every episode independently of the agent's claim.

## Known trade-offs of a single-user research instance

Change these before sharing the instance or the account:

- The simulator container runs with `--gpus all --network host` (Isaac Sim needs the GPU; the
  upstream workshop runs this way). The environment server is unauthenticated on `127.0.0.1:7010`:
  any local process on the instance can drive the robot or stop a recording.
- DCV authenticates with the `ubuntu` Linux password on a public IP (from your CIDR only). Prefer
  `aws ssm start-session --document-name AWS-StartPortForwardingSession` and no ingress at all.
- All egress is open (needed at first boot), and there are no flow logs, S3 access logs or alarms.
- Bedrock is allowed on any foundation model in any region (a global inference profile routes
  anywhere); scope it to your profile if spend matters.
- Some dependencies are open-range (`numpy`, `Pillow`, `boto3`) and the NGC base image is pulled by
  tag; the DCV tarball's signature is not verified at install.

## Your part

Keep `dcvAllowedCidr` to your own address and set a strong `ubuntu` password if you use the desktop;
name only the principals that should be root on the instance; publish datasets you care about
(`simteleop-publish`) — the instance has no termination protection.

Not covered: the contents of the simulator image (about 29 GB; no CVE scan is part of the build) and
the upstream workshop code, which is used as pinned.

## CVE-2026-65141 (Isaac Lab eval injection)

**What.** `isaaclab.utils.string.string_to_callable` resolves configuration strings of the form
`module:attr` or `lambda x: ...`. In Isaac Lab 0.0 through 2.3.2 a lambda string is passed straight to
`eval()`, so any config value that reaches it is arbitrary code in the simulator process
([NVIDIA bulletin 5902](https://github.com/NVIDIA/product-security/blob/main/2026/5902/5902.md),
CVSS 7.8, local attack vector). NVIDIA fixed it in
[Isaac Lab 3.0.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0) (2026-10-20) only.

**Where it comes from.** The simulator image is built from the upstream workshop's
`docker/sim/Dockerfile`, whose first line is `FROM nvcr.io/nvidia/isaac-lab:2.3.2`. This repository
does not choose the Isaac Lab version; it chooses the workshop commit (`VERSIONS.md`). At the time
of writing the workshop's `main` is that same commit and still on 2.3.2.

**Exposure in this platform.** The function runs when a task configuration is loaded, i.e. from the
`--task` argument of `simteleop_sim.env_server` at start-up. That argument is set by the operator who
starts the server (root over SSM via `simteleop-up`), who already has a shell in the container. The
agent's TCP protocol on `127.0.0.1:7010` carries typed operations and numbers, never code or
configuration strings, so the model cannot reach the vulnerable path. Net: no new capability for
anyone who does not already have local access; the image still carries a flagged version.

**Mitigation in place.** The image build applies the 3.0.0 change to the installed 2.3.2 file:
`infrastructure/assets/bootstrap/patches/isaaclab_cve_2026_65141.py` rewrites `string_to_callable`
to reject lambda strings containing calls, attribute access, walrus assignments or dunder names and to
evaluate the remainder with empty builtins — the same code as upstream 3.0.0 minus its unrelated
`separator` parameter. The script is idempotent, self-tests (a plain lambda resolves; four escaping
lambdas raise `ValueError`), and fails the build if the base image's text is not the 2.3.2 one, so a
base-image change cannot silently drop the fix. Boxes built before this change need
`FORCE=1 sudo simteleop-build-image`.

**Remaining.** A scanner matching on the image tag (`isaac-lab:2.3.2`) will keep reporting the CVE
until the base moves to 3.x. That requires Isaac Sim 6.2, Python 3.12 and torch 2.11, so the
workshop's task code and pins and this stack's AMI driver pin all change with it; track the upstream
workshop for its Isaac Lab 3.0 port and bump `workshopCommit` when it lands.
