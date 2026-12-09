# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- CLI: malformed `.npy` headers (truncated/tokenize errors from NumPy) now
  return a clean `vram-stream: ...` error with exit code 1 instead of a
  traceback; oversized outputs are rejected before the output file is
  created; huge `plan` integers that exceed Python's int-to-string digit
  limit at serialization time are reported the same way.
- Benchmark: the device index is range-checked before the source array is
  allocated, so an out-of-range device fails immediately instead of after a
  potentially huge allocation.
- `prefetch_dataloader`: deeply nested or cyclic batches now raise a
  documented `ValueError` instead of recursing until `RecursionError`;
  legitimately shared sub-batches keep working.
- Device indices are bounded consistently across the benchmark, torch
  batch streaming and dataloader surfaces, and `matmul` device strings with
  thousands of digits report a clean unavailable-device error.
- CUDA cache: the number of slots is additionally capped so per-slot event
  and Python-object overhead cannot be amplified by tiny blocks.
- Training helpers: `pin_memory`/`pin_activations` must be real bools, and
  broken PyTorch installs that raise `RuntimeError` on import/probe are
  reported as unavailable-device errors (with CPU fallback for `auto`).

## [0.4.1] - 2026-12-05

- Tagged `v0.4.1` and published as a GitHub Release; both publish workflows
  ran from it (PyPI via OIDC environment `pypi`, npm via environment `npm`).
  Version 0.4.0 remains published on PyPI and npm without a repository tag.

[Unreleased]: https://github.com/Furox-Art/vram-stream/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/Furox-Art/vram-stream/releases/tag/v0.4.1
