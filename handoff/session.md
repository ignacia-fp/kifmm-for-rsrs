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
| `codex/fmm-m2l-experimental` | `3bebea1cb52d1d79b62168edd641b8665bb6c7e1` | Experimental M2L optimisation; Irene build/tests pending |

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

Experimental changes in `kifmm-mpi/optimise_serial_m2l.py`: more parallel FFT source chunks, direct scatter from FFT output to frequency layout, skip padded nonexistent source-parent signals, avoid repeated displacement-list locks, print per-level phase timing. Runtime switch `KIFMM_M2L_BASELINE=1` selects old route within experimental library; `KIFMM_M2L_PROFILE=1` prints phase diagnostics. Pairwise SIMD batching similar to ExaFMM is still unimplemented; validate existing changes first. Investigate empty boxes, cache locality, repeated allocations, FFT planning and per-frequency 8x8 kernel scheduling. Native Linux allows `perf` and no Docker x86 emulation. Test Laplace/Helmholtz on RSRS clouds and modified Helmholtz for regularised Neumann, with matched accuracy rather than identical expansion order.

### k=50 and accuracy

Inlet has 18,694 triangles, P4 149,552 DOFs, P2 37,388, 299,104 quadrature points at order 8. Full regularised Neumann action is `i(0.5 M - Kp) + T M2^-1 H M2^-1 Sik`. H uses six scalar Helmholtz FMM calls; real modified Helmholtz may split real/imaginary charges. Standard 32-thread KiFMM full warmed matvec ~300 s vs ExaFMM 46 s at expansion order 10, but output relative difference 23.2%; this order is inaccurate at k=50. At order 16, sampled potential errors 2.31e-7 KiFMM and 2.80e-6 ExaFMM. On smaller k=50 mesh 39,984 P4 DOFs, order 16 Helmholtz and order 6 modified Helmholtz gave full matvec 143.92 s KiFMM, 37.44 s ExaFMM, output difference 3.13e-6. Both modified Helmholtz backends accurate at relatively low orders; handle real/imaginary separately in standalone ExaFMM kernel diagnostic to avoid dropping imaginary charges.

### Dense MPI and solver benchmarks

Same k=11.05 inlet, 1,430 triangles, 11,440 P4 DOFs, 2,860 P2 DOFs, quadrature order 8. Dense row partition preserves original test basis support and regular/singular quadrature, validated for all five operators locally. Distributed GMRES uses collective dot products and replicated coefficient vectors only, not full matrices. Manufactured RHS `B_dense @ probe`, not scattering RHS. Dense one-node full warmed matvec 0.132 s / GMRES 27.04 s (182 iterations); two nodes 0.063 s / 13.26 s (182 iterations), residual 9.73e-7 in both. ExaFMM one-node warmed 4.234 s, action difference vs dense 2.07e-8. Full SLEEF KiFMM and ExaFMM solves were still running or queued at latest check. ExaFMM has no native distributed tree integration in current code. Important: P4 automatically raises quadrature order to at least 8; initial parity failure was fixed by matching quadrature settings.

The pollution sweep itself was cancelled at user request; five of six points preserved. Do not compute inverse norm on every pollution sweep point; perform a separate inverse norm diagnostic sweep on selected fixed meshes. Current scattering formulation uses DP0 solution, P2 H and regularising single layer, P4 primal reference, eta=1, dipole at (1.88,0,0) along x. The most polluted computed point at k=11.05 target PPWL=3 has qO=5.178 and inverse norm 268.877.

## Irene files and active jobs

Root `/ccc/work/cont003/gen18004/fierroma/pollution-platform`; results sibling `pollution-output`. Job scripts under `/ccc/work/cont003/gen18004/fierroma/pollution-install/kifmm-mpi-inlet-v2.9HforQ/large-1054`, `native-passes`, and `distributed-dense` subdirectories. `ccc_mpp` and `ccc_macct JOBID`; logs named `<jobname>.<jobid>.o` and `.e`. The installed baseline is `tools/kifmm-mpi-v2`, SLEEF build `tools/kifmm-mpi-v2-sleef` successfully loaded, experimental target `tools/kifmm-mpi-v2-sleef-m2l` not yet validated. The user's SSH alias is `irene`, via shared connection. If SSH fails, user may reopen via `ssh -O exit irene` and `ssh -MNf irene` on their machine. Do not run downloads/builds on the login node when a compute job is appropriate. Irene offline bundles use WORK, not HOME, for source and caches.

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

These were active or queued at the last check before handoff; recheck actual status. Source branches are published; the local archive is an optional fallback. No need to stop the Irene jobs upon switching computer. The native workstation workflow should maintain a shared library for RSRS and Bempp; use separate baselines and experimental variants, validate accuracy and ABI, then report performance improvements.
