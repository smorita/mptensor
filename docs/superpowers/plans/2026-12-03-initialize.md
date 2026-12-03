# mptensor::initialize / finalize Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an explicit, idempotent `mptensor::initialize(argc, argv)` / `mptensor::finalize()` pair, and make "whoever called `MPI_Init` calls `MPI_Finalize`" the rule for MPI shutdown.

**Architecture:** `src/mpi.cc` owns the "mptensor started MPI" flag and is the only place that calls `MPI_Init`/`MPI_Finalize`. `src/scalapack/blacsgrid.cc` owns BLACS state and only calls `Cblacs_exit(1)`. A new `src/initialize.cc` sits above both: it implements the public pair and registers one atexit handler. A private header `src/internal.hpp` declares the functions the sources share.

**Tech Stack:** C++17, MPI, BLACS/ScaLAPACK, CMake/ctest, GoogleTest.

**Spec:** `docs/superpowers/specs/2026-12-03-initialize-design.md`

## Global Constraints

- The lazy path stays: a program that never calls `mptensor::initialize` and only uses `MPI_COMM_WORLD` works unchanged.
- `MPI_Finalize` is called by mptensor only if mptensor called `MPI_Init`.
- `MPI_Init` and `MPI_Finalize` appear only in `src/mpi.cc` (not in `blacsgrid.cc`).
- `mptensor::initialize` and `mptensor::finalize` are idempotent.
- No-MPI builds (`_NO_MPI`): both functions build and do nothing beyond `mpi::initialize`.
- Grids stay per communicator and are created on first use; nothing creates a grid up front.
- Work on branch `feature/explicit-initialize` from `develop`. Never stage `.vscode/`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. `mptensor::finalize()` called explicitly in `main`, then the atexit handler runs: nothing is finalized twice, no BLACS call after `Cblacs_exit` → `explicit_finalize` program (Task 2).
2. mptensor started MPI, but the user calls `MPI_Finalize` in `main` anyway: the handler must see MPI finalized and do nothing → `user_finalizes_mptensor_mpi` program (Task 2).
3. Only `mpi::initialize` is called (no `mptensor::initialize`), then tensors are created: BLACS is initialized lazily, the handler is registered once, BLACS is exited before MPI is finalized → `helper_only` program (Task 2).
4. Ranks that never create a tensor, after `mptensor::initialize`: they still exit cleanly and MPI is finalized there → `idle_ranks` program (Task 2).
5. `mptensor::initialize` called after the cache already holds contexts: the cache survives → `initialize_twice` program (Task 1).

## Testing technique for exit behaviour

`tests/programs` programs have no gtest. To check what happens *after* `main`, a program registers a checker with `std::atexit` **before** anything in mptensor registers its handler. atexit runs handlers in reverse order, so the checker runs last. The checker inspects `MPI_Finalized` and ends the process with `std::_Exit(0)` or `std::_Exit(1)`. Put this in `tests/programs/exit_check.hpp`:

```cpp
// Registers a check that runs after every handler mptensor registers.
// expect_finalized: whether MPI must already be finalized by then.
// If it is not and must not be, the checker finalizes MPI itself.
void expect_mpi_finalized_at_exit(bool expect_finalized);
```

The body is an inline function plus a file-static bool. On failure it prints `exit check failed: MPI_Finalized=<v>` to stderr and calls `std::_Exit(1)`.

---

### Task 1: Idempotent `BlacsGrid::init`

**Files:**
- Modify: `src/scalapack/blacsgrid.cc` (`BlacsGrid::init`)
- Create: `tests/programs/initialize_twice.cc`
- Modify: `tests/programs/CMakeLists.txt` (program list)
- Also commit: `docs/superpowers/specs/2026-12-03-initialize-design.md`, this plan

**Interfaces:**
- Produces: `BlacsGrid::init()` returns at once when `is_initialized` is true.

- [ ] **Step 1:** `git switch -c feature/explicit-initialize develop`; commit the spec and plan (`docs: design and plan for mptensor::initialize`).
- [ ] **Step 2: Write the failing program `initialize_twice.cc`.** `MPI_Init`, split `MPI_COMM_WORLD` by `rank % 2` into `sub`, create `TensorD A(Shape(6, 6), with_comm(sub))` and set `A = 1.0`, then call `scalapack::BlacsGrid::init()`. Then create `B` the same way and compute `tensordot(A, B, Axes(1), Axes(0))`. Free `sub`, `MPI_Finalize`, print `done` on rank 0. Add it to the CMake program list.
- [ ] **Step 3: Run** `cmake --build build/tc-icx-mpi -j && ctest --test-dir build/tc-icx-mpi -R programs/initialize_twice --output-on-failure`. Expected: FAIL. `pdgemm` aborts with -1902, or the run hangs until the timeout, because the second `init()` replaced the keyval.
- [ ] **Step 4: Implement.** Put `if (is_initialized) return;` at the top of `BlacsGrid::init()`.
- [ ] **Step 5: Run** the same command. Expected: PASS for 1–4 processes. Then run all `programs/` tests: PASS.
- [ ] **Step 6: Commit** `Make BlacsGrid::init idempotent`.

### Task 2: Ownership of MPI and the public `initialize`/`finalize`

**Files:**
- Create: `src/internal.hpp` (private, not installed), `src/initialize.cc`, `include/mptensor/initialize.hpp`
- Modify: `include/mptensor/mptensor.hpp` (include `mptensor/initialize.hpp` right after `mpi/mpi.hpp`)
- Modify: `src/mpi.cc`, `src/scalapack/blacsgrid.cc`, `include/mptensor/mpi/mpi.hpp` (doc comments only)
- Create: `tests/programs/exit_check.hpp`
- Create programs: `tests/programs/{owned_by_mptensor,user_owns_mpi,explicit_finalize,user_finalizes_mptensor_mpi,helper_only,idle_ranks}.cc`
- Delete: `tests/programs/exit_without_finalize.cc`. `owned_by_mptensor` replaces it.
- Modify: `tests/programs/CMakeLists.txt`

**Interfaces:**
- Consumes: idempotent `BlacsGrid::init()` from Task 1; `expect_mpi_finalized_at_exit(bool)`.
- Produces (public, `include/mptensor/initialize.hpp`, namespace `mptensor`):
  - `void initialize(int argc, char** argv);`
  - `void finalize();`
- Produces (private, `src/internal.hpp`):
  - `namespace mptensor::mpi::internal { void ensure_initialized(int argc, char** argv); }`: calls `MPI_Init` only if `MPI_Initialized` says no, and sets `owns_mpi` when it does. Not declared in `_NO_MPI`.
  - `namespace mptensor::internal { void register_exit_handler(); }`: `std::atexit(mptensor::finalize)` once, guarded by `exit_handler_registered`.

- [ ] **Step 1: Write the failing programs.** Each one prints `done` on rank 0 and must exit with status 0 on 1–4 processes. Each calls `expect_mpi_finalized_at_exit(...)` as its first statement.

  | Program | Body | Checker |
  |---|---|---|
  | `owned_by_mptensor` | No `MPI_Init`. `mptensor::initialize(argc, argv)`. Tensors on `MPI_COMM_WORLD` and on an unfreed `rank % 2` sub-communicator, with `tensordot` on each. No `MPI_Finalize`. | `true` |
  | `user_owns_mpi` | `MPI_Init`, then `mptensor::initialize`, a `tensordot` on `MPI_COMM_WORLD`. No `MPI_Finalize`. | `false` (the checker then finalizes) |
  | `explicit_finalize` | `mptensor::initialize`, a `tensordot`, then `mptensor::finalize(); mptensor::finalize();` at the end of `main`. | `true` |
  | `user_finalizes_mptensor_mpi` | `mptensor::initialize`, a `tensordot`, then `MPI_Finalize()` at the end of `main`. | `true` |
  | `helper_only` | `mpi::initialize(argc, argv)` only, then a `tensordot` on `MPI_COMM_WORLD`. | `true` |
  | `idle_ranks` | `mptensor::initialize`. Only ranks 0 and 1 build a sub-communicator (`MPI_Comm_split` with `MPI_UNDEFINED` elsewhere), create a tensor on it and run `tensordot`. No tensor on other ranks. `MPI_Barrier(MPI_COMM_WORLD)`. | `true` |

  Add them to the CMake list and remove `exit_without_finalize`.
- [ ] **Step 2: Run** `cmake --build build/tc-icx-mpi -j`. Expected: compile errors, because `mptensor::initialize` and `mptensor::finalize` are undeclared.
- [ ] **Step 3: Implement `src/mpi.cc`.**
  - Anonymous-namespace `bool owns_mpi = false;`.
  - `ensure_initialized` as above.
  - `mpi::initialize` calls `ensure_initialized`, then `get_info`, then `mptensor::internal::register_exit_handler()`. Remove `atexit(finalize)`.
  - `mpi::finalize` calls `MPI_Finalize` only if `owns_mpi` is true and MPI is not finalized.
  - Update the doc comments to say this.
  - `_NO_MPI` branch: unchanged.
- [ ] **Step 4: Implement `src/scalapack/blacsgrid.cc`.**
  - `init()` calls `mpi::internal::ensure_initialized(0, nullptr)` instead of its own `MPI_Init`.
  - It calls `mptensor::internal::register_exit_handler()` instead of `std::atexit(BlacsGrid::exit)`.
  - `exit()`: if MPI is not finalized, call `Cblacs_exit(1)` and set `blacs_exited = true`. Never call `MPI_Finalize`.
  - Make `exit()` idempotent: return early if `blacs_exited` is already true, or if `is_initialized` is false.
- [ ] **Step 5: Implement `src/initialize.cc`.**
  - `initialize(argc, argv)`: `mpi::initialize(argc, argv)`, then, `#ifndef _NO_MPI`, `scalapack::BlacsGrid::init()`.
  - `finalize()`: `#ifndef _NO_MPI`, `scalapack::BlacsGrid::exit()`; then `mpi::finalize()`.
  - `register_exit_handler()` with its file-static flag. In `_NO_MPI` it still exists and registers nothing.
  - Doxygen on `include/mptensor/initialize.hpp`:
    - "call first on every rank; safe whether or not MPI is already initialized";
    - "MPI is finalized by mptensor only if mptensor initialized it";
    - "mptensor must not be used after finalize()".
- [ ] **Step 6: Run** `ctest --test-dir build/tc-icx-mpi -R programs --output-on-failure`. Expected: all `programs/` tests PASS. That includes `exit_after_blacs_exit`, `partial_first_communicator` and `initialize_twice`.
- [ ] **Step 7: Commit** `Add mptensor::initialize and finalize; finalize MPI only if mptensor initialized it`.

### Task 3: Migrate callers, no-MPI coverage, full verification

**Files:**
- Modify: `tests/common/gtest_mpi_main.cc`. Call `mptensor::initialize(argc, argv)` right after `MPI_Init` in the MPI branch, and at the top of the `_NO_MPI` branch. Keep its own `MPI_Finalize`.
- Modify examples: `examples/Ising_2D/{atrg,hotrg,trg}.cc`, `examples/simple_example/simple_example.cc` (also its comments on lines 40 and 86), `examples/benchmark/{rsvd,reshape,slice,transpose}.cc`, `examples/output/output.cc`, `examples/save_load/save_load.cc`, `tests/package/consumer/main.cc`. In each, change `mpi::initialize(argc, argv)` to `mptensor::initialize(argc, argv)`.
- Create: `tests/matrix/initialize.cc`, added to `test_matrix` in `tests/matrix/CMakeLists.txt`.

**Interfaces:**
- Consumes: `mptensor::initialize`, `mptensor::finalize` from Task 2.

- [ ] **Step 1: Write the test `Initialize.IsIdempotent`** in `tests/matrix/initialize.cc`. It runs in every build, after the main has already initialized. Call `mptensor::initialize(0, nullptr)` twice, then create a `DTensor` of `Shape(4, 4)`, set it to `1.0`, and `EXPECT_EQ(mpi::size, <MPI_COMM_WORLD size or 1>)` and `EXPECT_GE(mpi::rank, 0)`. Do not call `finalize()` in gtest.
- [ ] **Step 2: Run** the build. Expected: the test passes at once. Task 2 made the API, so this test only adds coverage for no-MPI builds. Note that in the commit message.
- [ ] **Step 3: Migrate** the gtest main, the examples and the package consumer.
- [ ] **Step 4: Verify all four builds.** For each of `build/tc-icx-mpi`, `build/tc-icx-nompi`, `build/tc-gcc-mpi`, `build/tc-gcc-nompi`, run `cmake --build <dir> -j 2>&1 | grep -c warning` (expect `0`) and `ctest --test-dir <dir>` (expect `100% tests passed`). Also check that the `tests/legacy` ctest entries (`-R legacy`) pass in `tc-icx-mpi`, that the examples build, and that the package consumer test passes.
- [ ] **Step 5: Commit** `Use mptensor::initialize in examples and the test main`.
