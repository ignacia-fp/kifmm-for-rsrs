# Session handoff: native Linux FMM optimisation

## Goal

Continue optimisation of the shared KiFMM backend for **both RSRS and Bempp/pollution** on a native x86-64 Linux workstation. Avoid replacing working libraries before accuracy and performance validation. The immediate work is to understand and optimise M2L and other native passes, using SLEEF, appropriate tree parameters, and comparable accuracy to ExaFMM. Leave the Irene computations running.

## Transfer and repositories

See `irene-install/LINUX_FMM_HANDOFF.md` for the full reproducible setup and benchmark instructions. The local archive `irene-install/fmm-linux-handoff.tar.gz` contains the handoff, complete Git bundle, benchmark drivers, MPI patches, and exact small and large inlet mesh snapshots. It is approximately 14 MB; no large field data or compiled libraries are included.

The user confirmed the intended GitHub destinations. Both KiFMM branches and the Bempp MPI integration have been published. Clone them on Linux, then open Codex there. Existing remotes:

- `git@github.com:ignacia-fp/kifmm-for-rsrs.git`
- `git@github.com:ignacia-fp/bempp-cl-wp2.git`
- `git@github.com:ignacia-fp/pollution-exps.git`
- `git@github.com:ignacia-fp/rsrs-exps.git` (branch `paper-reproduction`).

KiFMM branch `codex/modified-helmholtz-kifmm` at `71ced11` is already pushed. Two new branches were committed in `/private/tmp/kifmm-linux-handoff` and pushed:

| Branch | Commit | Status |
|---|---|---|
| `codex/fmm-performance-linux` | `6298c274f8d602d5a369edc3b8ebb2c6edadabdb` | Ported MPI Helmholtz/Yukawa, L2L batching, optional balancing; branch build to verify |
| `codex/fmm-m2l-experimental` | `3bebea1cb52d1d79b62168edd641b8665bb6c7e1` | Experimental M2L optimisation; Irene build and large sampled-accuracy test passed |

Clone on Linux (the Git bundle is also available as a local fallback):

```sh
git clone --branch codex/fmm-performance-linux \
  git@github.com:ignacia-fp/kifmm-for-rsrs.git kifmm-for-rsrs
git clone --branch codex/fmm-performance-linux \
  git@github.com:ignacia-fp/bempp-cl-wp2.git bempp-cl-wp2
git clone https://github.com/skailasa/green-kernels.git
git -C green-kernels checkout ed83120e5e74972fb0f21593b1f8f5047b6eefac
git clone --recurse-submodules -b paper-reproduction \
  git@github.com:ignacia-fp/rsrs-exps.git
# Open Codex in the parent directory containing all four checkouts.
codex
```

Green-kernels is a sibling checkout, pinned at the upstream commit above; no custom green-kernels source changes were needed for the modified Helmholtz kernel, which is implemented in KiFMM. RLST pinned to `33bd9a6339f2aa60076b74b6ed020473a81b1eb6`. SLEEF 3.6.1 commit `6ee14bcae5fe92c2ff8b000d5a01102dab08d774`. Bempp high-order fork branch `codex/fmm-performance-linux` includes MPI integration through commit `13577f9`, based on `a0ab1fb`; the patch is also in `kifmm-mpi/bempp-distributed-sik.patch`. Keep P3/P4 and quadrature safeguards. Do not assume the RSRS and Bempp C ABI wrappers are identical; check integration before switching.

## RSRS integration on Linux

The RSRS checkout is `/Users/mibfp20/UCL/WIP/rsrs-exps` on the Mac, with remote `git@github.com:ignacia-fp/rsrs-exps.git` and current clean branch `paper-reproduction`. Its baseline submodule commits at handoff are:

| Submodule | Commit |
|---|---|
| `external/kifmm-for-rsrs` | `69dd5fe3ea37dac8dc6d13a3d829565be787af6b` |
| `external/bempp-cl` | `2eec19f9bd009e49ce81e6cc048bb9928d06014a` |
| `external/exafmm-t` | `78b7d56f988b3843ba502faf4ac60b0c013aa206` |

Keep these pinned submodules untouched for the original RSRS benchmark. Use the separately built optimized KiFMM library for a second run, checking RSRS library selection/environment and the exported ABI before substitution. Do not overwrite the baseline library or change the RSRS submodule commits merely to test optimizations. Use the parent Linux workspace (`~/work/fmm-performance`) containing `kifmm-for-rsrs`, `green-kernels`, `bempp-cl-wp2`, and `rsrs-exps` when opening Codex. This enables side-by-side validation on real RSRS and pollution workloads with a single shared FMM implementation. Run RSRS accuracy, factorization/application timings, memory, and native FMM microbenchmarks; preserve its own threading and accuracy settings when comparing original versus optimized libraries. The pollution experiments may use different thread policies (notably BLAS threading) from RSRS.

## Key findings and results

### Native Helmholtz point-cloud profiling, k=11.05

22,880 source/target points from the inlet, expansion order 10, 32 threads. Native evaluation only, without BEM corrections.

| Pass | Original KiFMM ncrit=100 | KiFMM + SLEEF ncrit=100 | ExaFMM ncrit=400 |
|---|---:|---:|---:|
| P2M | 0.225 s | 0.093 s | 0.021 s |
| M2M | 0.008 s | 0.010 s | 0.012 s |
| M2L | 0.564 s | 0.567 s | 0.305 s |
| L2L | 0.009 s | 0.010 s | 0.015 s |
| L2P | 0.216 s | 0.088 s | 0.024 s |
| P2P | 0.605 s | 0.256 s | 0.169 s |
| Total | 1.631 s | 1.028 s | 0.546 s |

SLEEF enabled vectorised sine/cosine/exp in RLST; previously scalar fallback. Potential error unchanged (about 2.93e-9). Original KiFMM ncrit=400 produced shallower depth=2, 128M reconstructed P2P pairs vs 30.7M at depth=3 with ncrit=100; evaluation 3.145 s. ncrit=200,100,50 gave same depth/point pair counts. ExaFMM uses adaptive trees; reconstructed P2P pairs 64.8M at ncrit=400. These are geometric counts, not hardware counters. Native P2P was the main initial bottleneck; M2L now dominates KiFMM.

### M2L work

Experimental changes in `kifmm-mpi/optimise_serial_m2l.py`: more parallel FFT source chunks, direct scatter from FFT output to frequency layout, skip padded nonexistent source-parent signals, avoid repeated displacement-list locks, print per-level phase timing. Runtime switch `KIFMM_M2L_BASELINE=1` selects old route within experimental library; `KIFMM_M2L_PROFILE=1` prints phase diagnostics. Pairwise SIMD batching similar to ExaFMM is still unimplemented. The serial optimisation (not MPI M2L) now has an Irene validation result; see below. Native Linux allows `perf` and no Docker x86 emulation. Test Laplace/Helmholtz on RSRS clouds and modified Helmholtz for regularised Neumann, with matched accuracy rather than identical expansion order.

Completed large native Helmholtz profile: k=50, 299,104 source/target points, order 16, 32 threads, warmed repeat 1. KiFMM SLEEF ncrit=100, ExaFMM ncrit=400:

| Pass | KiFMM baseline (s) | KiFMM optimized (s) | ExaFMM (s) |
|---|---:|---:|---:|
| P2M | 3.035 | 3.010 | 2.055 |
| M2M | 0.386 | 0.385 | 1.853 |
| M2L | 25.571 | 20.971 | 4.238 |
| L2L | 0.489 | 0.671 | 1.670 |
| L2P | 3.197 | 3.226 | 1.660 |
| P2P | 6.751 | 6.645 | 1.369 |
| Total | 39.436 | 34.914 | 12.987 |

M2L speedup 1.22x, total 1.13x; repeat 2 gives 39.431 vs 34.702 s. Baseline and optimized sampled relative potential/gradient errors are identical (2.127e-7 / 1.182e-8); ExaFMM errors 1.895e-6 / 1.088e-7. This is matched order, not exactly matched accuracy, and sampled accuracy is not a full-vector parity test. ExaFMM remains 2.69x faster overall. KiFMM tree: depth 4, 4,681 boxes, 4,096 leaves (1,493 occupied), 842.8M reconstructed P2P pairs; ExaFMM: depth 5, 3,305 boxes, 2,892 leaves, 890.5M estimated pairs. Geometric counts are not hardware counters.

M2L phase timings: level 3 forward FFT 1.423 -> 0.327 s, Hadamard 1.222 -> 0.727 s; level 4 forward 3.825 -> 3.051 s, Hadamard 9.763 -> 7.830 s, inverse FFT 3.224 -> 3.246 s. Active source parents at levels 2/3/4: 56/208, 936/1664, 10136/13312; 4,056 padded parents skipped (26.7%). Prioritize level 4 Hadamard (8 s), buffer preparation (3.35 s), inverse FFT/postprocessing (3.76 s including inverse), cache locality and paired SIMD, then P2P throughput. Preserve a baseline library and verify full-vector parity and accuracy on both applications before promoting the optimization.

### k=50 and accuracy

Inlet has 18,694 triangles, P4 149,552 DOFs, P2 37,388, 299,104 quadrature points at order 8. Full regularised Neumann action is `i(0.5 M - Kp) + T M2^-1 H M2^-1 Sik`. H uses six scalar Helmholtz FMM calls; real modified Helmholtz may split real/imaginary charges. Standard 32-thread KiFMM full warmed matvec ~300 s vs ExaFMM 46 s at expansion order 10, but output relative difference 23.2%; this order is inaccurate at k=50. At order 16, sampled potential errors 2.31e-7 KiFMM and 2.80e-6 ExaFMM. On smaller k=50 mesh 39,984 P4 DOFs, order 16 Helmholtz and order 6 modified Helmholtz gave full matvec 143.92 s KiFMM, 37.44 s ExaFMM, output difference 3.13e-6. Both modified Helmholtz backends accurate at relatively low orders; handle real/imaginary separately in standalone ExaFMM kernel diagnostic to avoid dropping imaginary charges.

### Dense MPI and solver benchmarks

Same k=11.05 inlet, 1,430 triangles, 11,440 P4 DOFs, 2,860 P2 DOFs, quadrature order 8. Dense row partition preserves original test basis support and regular/singular quadrature, validated for all five operators locally. Distributed GMRES uses collective dot products and replicated coefficient vectors only, not full matrices. Manufactured RHS `B_dense @ probe`, not scattering RHS. All five solver benchmarks finished; see table below. ExaFMM has no native distributed tree integration in current code. Important: P4 automatically raises quadrature order to at least 8; initial parity failure was fixed by matching quadrature settings.

The pollution sweep itself was cancelled at user request; five of six points preserved. Do not compute inverse norm on every pollution sweep point; perform a separate inverse norm diagnostic sweep on selected fixed meshes. Current scattering formulation uses DP0 solution, P2 H and regularising single layer, P4 primal reference, eta=1, dipole at (1.88,0,0) along x. The most polluted computed point at k=11.05 target PPWL=3 has qO=5.178 and inverse norm 268.877.

### Last verified timing tables before Linux transition

The completed matched-accuracy operator comparison on the 39,984-P4-DOF inlet mesh at k=50 (32 threads, Helmholtz order 16, modified Helmholtz order 6, original KiFMM without SLEEF) gives:

| Operator | KiFMM warmed matvec (s) | ExaFMM warmed matvec (s) | Relative action difference |
|---|---:|---:|---:|
| S_k | 17.44 | 4.99 | 3.56e-6 |
| S_ik | 21.47 | 2.87 | 6.81e-8 |
| K_k | 52.10 | 15.09 | 5.53e-6 |
| K'_k | 17.29 | 5.00 | 5.60e-6 |
| H_k | 104.15 | 29.82 | 6.28e-6 |
| Combined B_k | 143.92 | 37.44 | 3.13e-6 |

For the same manufactured-RHS k=11.05 P4 system (11,440 DOFs):

| Method | Nodes | Warmed matvec (s) | GMRES time (s) | Iterations | Peak GiB/rank | Action rel. error vs dense |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 1 | 0.132 | 27.04 | 182 | 3.94 | baseline |
| Distributed dense | 2 | 0.063 | 13.26 | 182 | 2.50 | parity |
| ExaFMM | 1 | 4.234 | 760.95 | 182 | 2.13 | 2.075e-8 |
| KiFMM + SLEEF | 1 | 11.193 | 2087.47 | 182 | 4.26 | 5.404e-9 |
| Distributed KiFMM + SLEEF | 2 | 6.382 | 1149.40 | 182 | 6.51 | 5.404e-9 |

All five unpreconditioned GMRES solves converged at relative residual 9.734e-7; relative solution errors 3.62e-5. FMM order 10, ncrit=100 for both serial FMMs; MPI KiFMM fixed global depth 2/local depth 1 (ncrit not applicable). 32 active threads per rank, despite the two-node allocation reserving 256 CPUs. Two-node KiFMM reduces solve time by 1.82x but increases peak per-rank memory; dense is substantially faster at this size. This is a baseline SLEEF full-solve comparison, not the new experimental M2L implementation. Dense results: `inlet-distributed-dense/run.4fjJpi`, `run.5lVkgc`; FMM results: `inlet-fmm-dense-compare/run.k0fweM` (ExaFMM), `run.WxhzMh` (KiFMM), `run.ULyxK7` (MPI KiFMM).

## Irene files and active jobs

Root `/ccc/work/cont003/gen18004/fierroma/pollution-platform`; results sibling `pollution-output`. Job scripts under `/ccc/work/cont003/gen18004/fierroma/pollution-install/kifmm-mpi-inlet-v2.9HforQ/large-1054`, `native-passes`, and `distributed-dense` subdirectories. `ccc_mpp` and `ccc_macct JOBID`; logs named `<jobname>.<jobid>.o` and `.e`. The installed baseline is `tools/kifmm-mpi-v2`, SLEEF build `tools/kifmm-mpi-v2-sleef` successfully loaded, experimental library `tools/kifmm-mpi-v2-sleef-m2l/lib/libkifmm.so` successfully built and validated for the sampled large native test. The user's SSH alias is `irene`, via shared connection. If SSH fails, user may reopen via `ssh -O exit irene` and `ssh -MNf irene` on their machine. Do not run downloads/builds on the login node when a compute job is appropriate. Irene offline bundles use WORK, not HOME, for source and caches.

| Job | ID |
|---|---:|
| Experimental M2L build | 6515012 |
| Large baseline M2L profile | 6515013 |
| Large optimised M2L profile | 6515014 |
| Large KiFMM + SLEEF ncrit=100 | 6515005 |
| Large KiFMM + SLEEF ncrit=400 | 6515006 |
| Large ExaFMM native profile | 6515007 |
| k=11.05 ExaFMM full solve | 6514970 |
| k=11.05 SLEEF KiFMM one node | 6514971 |
| k=11.05 SLEEF KiFMM two nodes | 6514972 |
| k=50 medium / large operator tests | 6514279 / 6514280 |

As of the latest Irene check, only medium/large operator benchmarks 6514279 and 6514280 were still running. All other listed jobs had completed. Source branches are published; the local archive is an optional fallback. No need to stop the Irene jobs upon switching computer. The native workstation workflow should maintain a shared library for RSRS and Bempp; use separate baselines and experimental variants, validate accuracy and ABI, then report performance improvements.
