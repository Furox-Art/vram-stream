# Security Policy

`vram-stream` maps system RAM into a CUDA device's address space, caches host
blocks in VRAM, and offloads PyTorch training state to CPU memory. It runs inside
the caller's own process, with that caller's operating-system account and CUDA
device. This page says how to report a problem, what is in scope, and what is
not.

## Supported versions

| Version | Supported | Notes |
| --- | --- | --- |
| `0.4.1` | Yes | The current release on PyPI and npm, and the version declared in `pyproject.toml` and `package.json`. |
| `0.4.0` | No | Still published on PyPI and npm, but superseded by `0.4.1`; it has no tag or GitHub Release in this repository. |
| `0.0.0-stage` on npm | No | A placeholder package that reserves the npm name. Its registry record has no `bin` entry, so it installs no `vram-stream` command. |

`0.4.1` is the current release published to PyPI and npm — apart from the
`0.0.0-stage` placeholder above — and the repository tags it as `v0.4.1` with a
matching GitHub Release. `0.4.0` stays published but has no tag or GitHub
Release in this repository. Reproduce a report against `0.4.1` or against `main`.

## Reporting a vulnerability

**Use GitHub's private vulnerability reporting.** It opens a private thread
between you and the maintainer, and nothing becomes public until the advisory is
published.

<https://github.com/Furox-Art/vram-stream/security/advisories/new>

Please do not open a public issue for a suspected vulnerability. A public issue
also means a public timeline for an unfixed problem.

If private reporting is unavailable to you, open a regular issue that contains
only enough detail to ask for a private channel, and no exploit details.

Include, where you can:

- the version you tested, and whether it came from PyPI, npm or a source checkout;
- the operating system and Python version, plus the Node version if you used the npm wrapper;
- the CUDA device, NVIDIA driver and PyTorch build, if a GPU was involved;
- the smallest command or Python snippet that reproduces the problem;
- what an attacker gains, and what they need in order to do it.

Do not paste credentials, private dataset paths, model weights or private
training data.

## What to expect

Reports are handled in the private advisory thread. No response-time or fix-time
commitment is offered. Please allow time for review and avoid public disclosure
until a fix or a mitigation has been agreed.

## In scope

- A read or write outside the region a caller asked for, in `open_cuda_workspace`,
  `verify_cuda_workspace`, `open_cuda_cache` or `open_torch_batches` — beyond the
  requested `vram_bytes`, `ram_bytes` or `block_bytes`.
- `vram-stream memory`, or `verify_cuda_workspace`, reporting `"verified": true`
  when the endpoint probe did not run or its values did not match.
- `open_cuda_cache` leasing a block whose contents are not the requested source
  block, or releasing a pinned or VRAM buffer while a copy or kernel still uses it.
- `vram-stream matmul` writing anywhere other than the output path it was given,
  replacing or linking a file the caller did not name, or leaving its temporary
  `.vram-stream-` directory in the output directory in a state another user can
  exploit.
- `matmul(..., out=...)` accepting an output array that shares memory with an
  input, or that maps a file used as an input, and corrupting it.
- The npm launcher in `npm/bin/vram-stream.cjs` running a different interpreter or
  command than the one it documents, or exiting `0` when the Python CLI failed.
- Anything in this repository that lets a crafted input file, argument or
  environment value execute code or reach paths the caller did not name.

## Out of scope

- **Not a sandbox.** Everything here runs with the permissions of the
  operating-system user that started it, on that user's CUDA device. A hostile
  process that already runs as that user can interfere.
- Bugs in PyTorch, NumPy, Transformers, Accelerate, DeepSpeed, the NVIDIA driver
  or CUDA itself. Report those upstream, unless `vram-stream` makes the impact
  worse.
- Setting `VRAM_STREAM_PYTHON` yourself. The launcher runs the interpreter that
  variable names, so pointing it at an untrusted interpreter is an operator
  choice.
- `vram-stream memory` as hardware validation. The README states that this bounded
  endpoint check does not test intervening or unaligned trailing bytes, and is
  not full-memory or general GPU hardware validation.
- Floating-point differences between devices, dtypes and tile sizes, which the
  README documents as expected.
- Findings that require control of the local operating-system account, the Python
  environment or the installed packages.
