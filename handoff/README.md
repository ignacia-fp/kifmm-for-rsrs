# Native Linux FMM optimisation handoff

## Repositories and branch status

The aim is one optimized KiFMM library usable by RSRS and Bempp/pollution. Do
not replace existing libraries until numerical parity has been checked.

- KiFMM fork: `git@github.com:ignacia-fp/kifmm-for-rsrs.git`.
- Serial modified Helmholtz baseline: `71ced11` (already pushed).
- `codex/fmm-performance-linux` (`6298c27`): MPI Helmholtz/Yukawa support,
  fixed-width L2L batching, optional balanced Morton roots. These patches
  have been exercised on Irene. The exact branch build still needs validation.
- `codex/fmm-m2l-experimental` (`3bebea1`): parallel FFT chunking, direct
  frequency packing, skip padded parent interactions, phase profiling.
  Experimental; Irene compilation and large sampled numerical validation passed.
- Green kernels: `https://github.com/skailasa/green-kernels.git`, pinned
  `ed83120e5e74972fb0f21593b1f8f5047b6eefac` (unmodified upstream source).
- RLST revision `33bd9a6339f2aa60076b74b6ed020473a81b1eb6`, branch `tmp`.
- SLEEF tag `3.6.1`, commit `6ee14bcae5fe92c2ff8b000d5a01102dab08d774`.
- Bempp high-order fork: `git@github.com:ignacia-fp/bempp-cl-wp2.git`,
  branch `codex/fmm-performance-linux` (MPI integration through `13577f9`,
  based on `a0ab1fb`). The original MPI integration patch is also in this handoff.

Both KiFMM development branches and the Bempp MPI branch are published on
GitHub. The KiFMM dependency uses a sibling `green-kernels` checkout.

## Linux starting point

```sh
mkdir -p ~/work/fmm-performance
cd ~/work/fmm-performance
git clone --branch codex/fmm-performance-linux git@github.com:ignacia-fp/kifmm-for-rsrs.git kifmm-for-rsrs
git clone --branch codex/fmm-performance-linux git@github.com:ignacia-fp/bempp-cl-wp2.git bempp-cl-wp2
git clone https://github.com/skailasa/green-kernels.git
git -C green-kernels checkout ed83120e5e74972fb0f21593b1f8f5047b6eefac
git clone --recurse-submodules -b paper-reproduction git@github.com:ignacia-fp/rsrs-exps.git
# Open Codex in this parent workspace, not only one repository.
codex
```

On Linux, inspect the CPU (`lscpu`), compiler and installed packages first.
On a Debian-like workstation, the usual native dependencies include gcc/g++,
make, CMake, pkg-config, clang/libclang, OpenBLAS, LAPACK, OpenMPI, libffi,
Python and a recent Rust toolchain. Do not use macOS or Irene-specific module
commands on Linux. Start with an AVX2-capable release build and SLEEF enabled:

```sh
cd kifmm-for-rsrs
RUSTFLAGS='-C target-cpu=native' cargo build --release -p kifmm \
  --features mpi,rlst/openblas,rlst/disable_system_blas_lapack,rlst/sleef
```

The online RLST build fetches SLEEF 3.6.1; the Irene installation script
documents how we supplied the pinned source offline. Verify the actual build
flags and symbols. Keep separate baseline and experimental library paths.
Use `BEMPP_KIFMM_LIBRARY=/absolute/path/to/libkifmm.so` when benchmarking Bempp.
For RSRS, use `paper-reproduction` and retain its original pinned submodules:
KiFMM `69dd5fe`, Bempp `2eec19f`, ExaFMM `78b7d56`. Inspect its installed backend
interface before switching libraries; keep a known-good baseline and a separate
optimized library. Do not assume every ABI is identical. Test the actual RSRS
workloads using their own accuracy/threading settings, along with the pollution
benchmarks, so the shared KiFMM improvements benefit both projects.

## Benchmarks and next work

The repository handoff directory includes the source-only files for native pass profiling,
operator accuracy sweeps, dense MPI assembly/GMRES, and the Irene batch jobs.
It also includes the two shared inlet mesh snapshots if retrieval succeeded.

- `3D/validation/native_fmm_pass_benchmark.py`: Helmholtz potentials/gradients,
  random cube, sphere, or inlet points; native pass timings and reconstructed
  interaction counts; direct-summation check. ExaFMM's pass times are printed
  in its verbose output. `KIFMM_M2L_PROFILE=1` prints experimental M2L phases;
  `KIFMM_M2L_BASELINE=1` selects the baseline path in the experimental build.
- `irene-install/jobs/inlet_k50_fmm_accuracy_irene.sh`: sample target direct
  checks for both kernels, including complex charges for real ExaFMM Yukawa.
- `irene-install/jobs/inlet_operator_benchmark_irene.sh`: separate operators
  and combined Neumann action, calibrate sampled kernel accuracy to `1e-5`.
- `3D/validation/distributed_dense_benchmark.py` and
  `3D/validation/fmm_dense_compare.py`: reference for solver comparisons.

Validated native inlet benchmark at k=11.05 (22,880 quadrature points, order
10, 32 threads): original KiFMM ncrit=100 1.631 s; SLEEF 1.028 s; ExaFMM
ncrit=400 0.546 s. SLEEF P2P 0.256 s vs 0.605 s original; M2L 0.567 s vs
0.564 s. Potential errors remain about 3e-9. At k=50, order 10 is inaccurate;
orders 16–18 were needed for sampled Helmholtz errors below 1e-5, whereas
modified Helmholtz needed only order 6–8. Calibrate per geometry and kernel.

Latest completed k=50 native benchmark (299,104 points, order 16, 32 threads):
SLEEF baseline 39.436 s, optimized 34.914 s, ExaFMM 12.987 s; M2L
25.571, 20.971, and 4.238 s respectively. Both KiFMM paths have identical
sampled potential/gradient errors (2.127e-7 / 1.182e-8). ExaFMM errors are
1.895e-6 / 1.088e-7. The new optimization affects serial M2L only.

Full P4 solve at k=11.05 (11,440 DOFs, 32 threads/rank, 182 GMRES iterations):
dense one/two nodes 27.04/13.26 s; ExaFMM one node 760.95 s; baseline
KiFMM+SLEEF one/two nodes 2087.47/1149.40 s. All relative residuals 9.734e-7.
See `session.md` for detailed timings, memory, accuracy, and Irene result paths.

Immediate next steps: reproduce the experimental M2L benchmark on Linux;
verify full-vector output parity with the baseline; reduce level 4 Hadamard
work, buffer allocation/packing, and inverse FFT/postprocessing. Investigate
paired 8x8 SIMD interactions. Also exercise Laplace/Helmholtz with the RSRS input
point clouds and accuracy targets. Test at single-thread and multicore counts
and isolate profiling from production runs. Use CPU performance counters if
available; never infer a kernel bottleneck only from wall-clock timings.

Completed Irene jobs at handoff: `6515012` experimental M2L build; `6515013` and `6515014`
large baseline/optimized profiles; `6515005`, `6515006`, `6515007` large native
profiles; `6514970–6514972` dense-vs-FMM solves. Only `6514279`, `6514280` larger
operator benchmarks remained active at the latest check. The pollution sweep was intentionally cancelled, preserving
five completed points. None of these jobs need to be stopped for Linux work.
