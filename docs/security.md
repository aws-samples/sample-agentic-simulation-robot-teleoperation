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

- The simulator runs as a plain process in the `ubuntu` user's `uv` venv; the environment server is
  unauthenticated on `127.0.0.1:7010`: any local process on the instance can drive the robot or stop
  a recording.
- DCV authenticates with the `ubuntu` Linux password on a public IP (from your CIDR only). Prefer
  `aws ssm start-session --document-name AWS-StartPortForwardingSession` and no ingress at all.
- All egress is open (needed at first boot), and there are no flow logs, S3 access logs or alarms.
- Bedrock is allowed on any foundation model in any region (a global inference profile routes
  anywhere); scope it to your profile if spend matters.
- Some dependencies are open-range (`numpy`, `Pillow`, `boto3`). The sim venv itself is locked: the
  tutorial's `uv.lock`, plus three pinned OV wheels (`ovphysx`, `ovrtx`, `ovstage`) from
  `pypi.nvidia.com` and LeRobot from the `v0.7.0` git tag. The DCV tarball's signature is not
  verified at install.

## Your part

Keep `dcvAllowedCidr` to your own address and set a strong `ubuntu` password if you use the desktop;
name only the principals that should be root on the instance; publish datasets you care about
(`simteleop-publish`) — the instance has no termination protection.

Not covered: the sim venv's roughly 200 wheels, which are not CVE-scanned as part of the build, and
the upstream tutorial code, which is used as pinned.

## CVE-2026-65141 (Isaac Lab eval injection)

**Resolved on 2026-11-27.**

**What it was.** In Isaac Lab 0.0 through 2.3.2, `isaaclab.utils.string.string_to_callable` passed a
`lambda x: ...` configuration string straight to `eval()`, so any config value reaching it ran as
arbitrary code in the simulator process
([NVIDIA bulletin 5902](https://github.com/NVIDIA/product-security/blob/main/2026/5902/5902.md),
CVSS 7.8, local attack vector); NVIDIA shipped the fix in
[Isaac Lab 3.0.0](https://github.com/isaac-sim/IsaacLab/releases/tag/v3.0.0) only.

**How it was resolved.** The platform moved its simulator to Isaac Lab 3.0.0 via NVIDIA's
[IsaacLabTutorial](https://github.com/isaac-sim/IsaacLabTutorial) on 2026-11-27 (`VERSIONS.md`), so
the vulnerable version is no longer installed anywhere in the deployment.

**Scanners.** Nothing to do: no affected version is present, so no scanner exception and no VEX
statement are needed.

How the port was done and what changed with it: [`docs/isaaclab3-port.md`](./isaaclab3-port.md).
