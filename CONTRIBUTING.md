# Contributing

`vram-stream` opens a CUDA workspace with a device-memory region and a
system-RAM region that the same kernel can address, caches read-mostly host
blocks in VRAM, and offloads PyTorch training state to CPU memory. The gates
below are the ones CI enforces on every push to `main` and every pull request.

By participating, you agree to follow the
[Code of Conduct](CODE_OF_CONDUCT.md). Report vulnerabilities through the private
route in [SECURITY.md](SECURITY.md), not in a public issue or pull request.

## Development setup

Python 3.11 or newer, 64-bit (`pyproject.toml` sets `requires-python = ">=3.11"`,
and the workspace code requires a 64-bit process). From a source checkout:

```bash
git clone https://github.com/Furox-Art/vram-stream.git
cd vram-stream
python -m pip install ".[test]"
```

`.[test]` adds `pytest` and `pytest-cov`, which is exactly what CI installs. The
suite imports `vram_stream` as an installed package, so re-run that install after
you change anything under `src/`.

The CUDA workspace, the cache and the benchmark need Linux or Windows with an
NVIDIA driver and a CUDA device that supports mapped host memory. Everything
else — planner, matrix engine, cache logic and CLI — runs anywhere, and CI runs
the whole default suite on Linux, Windows and macOS.

## Run the test suite

A plain `pytest` collects `tests/` only and skips nothing:

```bash
python -m pytest -q -rs
```

CI runs the same suite with coverage:

```bash
python -m pytest -q -rs --cov=vram_stream --cov-branch \
  --cov-report=term-missing --cov-fail-under=100
```

Coverage is configured in `pyproject.toml` (`branch = true`, `fail_under = 100`),
so any run that passes `--cov=vram_stream` measures branches and fails below 100%
statement and branch coverage. CI additionally fails when the default suite
reports a skip.

## Lint and type-check

Both gates run from `.github/workflows/ci.yml`, not from `pyproject.toml`. Install
the pinned tools CI uses and run the same commands:

```bash
python -m pip install ".[test]" "ruff==0.15.1" "mypy==1.19.0"
ruff check --no-cache src tests hardware_tests
mypy --ignore-missing-imports src/vram_stream
```

## Check the installed command

CI also smoke-tests the console script installed by the distribution:

```bash
vram-stream plan --left 80000 40000 --right 40000 60000 --budget-mib 64
```

## Hardware tests

Real-device checks live in `hardware_tests/`, outside the default test paths, so
the default suite never collects them. On a machine with an NVIDIA GPU, install
the checkout with its test dependencies and opt in with `VRAM_STREAM_TEST_CUDA`
(the engine hardware test has no env gate of its own: it runs whenever torch and
a GPU are present and skips otherwise):

```bash
VRAM_STREAM_TEST_CUDA=1 python -m pytest -q hardware_tests
```

`VRAM_STREAM_TEST_TRAINER=1` enables a separate comparison of two real Hugging
Face Trainer runs. The manual
[Trainer validation](https://github.com/Furox-Art/vram-stream/actions/workflows/trainer-validation.yml)
workflow runs that comparison on CPU with a synthetic dataset, installing
`torch==2.8.0+cpu`, `transformers==4.57.3` and `accelerate==1.12.0`.

To check the full ZeRO-3 path on an NVIDIA machine with CUDA PyTorch,
Transformers, Accelerate and DeepSpeed installed:

```bash
VRAM_STREAM_TEST_DEEPSPEED=1 torchrun --standalone --nproc-per-node=1 \
  -m pytest -q -s hardware_tests/test_training_hardware.py
```

## The npm wrapper

`npm/bin/vram-stream.cjs` is a launcher around the Python CLI, not a second
implementation. It looks for a Python interpreter that has the matching
`vram-stream` version installed, then runs `python -m vram_stream` with your
arguments and returns its exit status. `VRAM_STREAM_PYTHON` overrides interpreter
detection. `package.json` declares `engines.node >= 18`, and the publish workflow
uses Node 24.

`package.json` has no test script, so there is no npm test command to run,
and the wrapper's interpreter detection and exit-code propagation are not
executed by any test in this repository. The version surfaces themselves are
pinned by the Python lockstep test in `tests/` and by the publish-time check in
`.github/workflows/npm-publish.yml`, which fails when `package.json` and
`pyproject.toml` disagree on the version.

## What CI enforces

| Gate | Workflow | Requirement |
| --- | --- | --- |
| `test` on ubuntu-latest (Python 3.11 and 3.13), windows-latest (3.12) and macos-latest (3.12) | `.github/workflows/ci.yml` | Fails when a test fails, coverage drops below 100% statement or branch, the suite reports a skip, or the installed `vram-stream plan` command fails. |
| `analyze` | `.github/workflows/ci.yml` | Fails when `ruff` or `mypy` reports a problem. |
| CodeQL (Python) | `.github/workflows/codeql.yml` | Runs on every push to `main`, every pull request, and weekly. |
| Trainer validation | `.github/workflows/trainer-validation.yml` | Manual only (`workflow_dispatch`); fails when the Trainer comparison fails or skips. |

`main` is covered by an active ruleset that requires a pull request and the status
checks above; the repository admin role is its only bypass actor. The separate
`main: no force-push or delete` ruleset has no bypass.

## What a good change preserves

1. **The coverage floor stays at 100%.** New behaviour needs tests in `tests/`,
   and the floor in `pyproject.toml` is never lowered to make a run green.
2. **The default suite never skips.** A test that skips on a supported platform
   fails CI, so opt-in hardware checks stay in `hardware_tests/` behind their
   `VRAM_STREAM_TEST_*` variables.
3. **Lint and types stay clean.** No rule is disabled and no file is excluded to
   land a change.
4. **Documented behaviour is real behaviour.** If you change a command, flag,
   output field or API signature, update `README.md` in the same change.
5. **Versions stay in lockstep.** `pyproject.toml` and `package.json` must agree,
   because the release workflows check it before publishing.

## Opening a pull request

New issues are labelled `help wanted` and `good first issue` automatically, and
no bot opens pull requests here, so a human pull request is the expected way to
land a change. Run the suite, the coverage command, `ruff` and `mypy` locally
first; a red gate is cheaper to find before the push.

## Releasing

A stable GitHub Release whose tag is `v<version>`, with `<version>` equal to both
the `pyproject.toml` and `package.json` versions, publishes automatically.
Prereleases are skipped by both publish workflows. `.github/workflows/release-pypi.yml`
publishes the Python package to PyPI through OIDC Trusted Publishing (environment
`pypi`) and `.github/workflows/npm-publish.yml` publishes the npm wrapper through
OIDC (environment `npm`). Neither workflow stores a token. Release `v0.4.1` is
tagged and published; version 0.4.0 remains published on PyPI and npm without a
repository tag. Both publish jobs also require the release commit to be an
ancestor of `origin/main`, and the npm job additionally asserts the tag is
`v<version>`.

## Conduct and security

Behaviour expectations and the private reporting route are in
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Do not open a public issue for a
suspected vulnerability; use the private advisory route in
[SECURITY.md](SECURITY.md).

## Licence

By contributing you agree that your contributions are licensed under the
[MIT licence](LICENSE) of this project.
