# mptensor::initialize / mptensor::finalize — short design

## Intent

Today BLACS is initialized implicitly when the first ScaLAPACK matrix is
created. That stays, so code that only uses `MPI_COMM_WORLD` keeps working
unchanged. In addition, mptensor gets an explicit entry point that users are
told to call first: "call `mptensor::initialize` and you are safe".

Calling it on every rank up front removes the cases the lazy path cannot
cover:

- ranks that never create a ScaLAPACK matrix never initialize BLACS nor
  register the exit handler;
- no reliance on `Cblacs_pinfo` not being collective;
- calling the public `BlacsGrid::init()` twice loses the cached contexts.

`mpi::initialize` is a helper to make MPI easy to use. It is only used by
examples and tests, so its behaviour may change freely.

## Goals / non-goals

- Goal: `mptensor::initialize(argc, argv)` as the recommended first call,
  usable whether or not the program already called `MPI_Init`.
- Goal: whoever called `MPI_Init` calls `MPI_Finalize`.
- Goal: `mptensor::finalize()` to end mptensor explicitly.
- Non-goal: an RAII guard. Tensors may outlive any scope (globals).
- Non-goal: creating BLACS grids up front. Grids stay per communicator and
  are created on first use (#16).
- Anti-goal: breaking programs that never call `mptensor::initialize`,
  only use `MPI_COMM_WORLD`, and finalize the MPI they initialized
  (see "Behaviour change" for those that do not).

## Approaches

- **A (chosen): new `mptensor::initialize`, which calls `mpi::initialize`
  and then initializes BLACS on every rank.** Separates "mptensor's
  initialization" from the MPI convenience helper.
- B: add BLACS initialization to `mpi::initialize` only. Smallest, but the
  recommended call would also carry the helper's MPI-specific behaviour.
- C: RAII guard object. Unsafe when tensors outlive the guard; duplicates
  the atexit mechanism.

Finalization: the user chose "whoever called `MPI_Init` calls
`MPI_Finalize`" over "mptensor always finalizes MPI at exit".

## Design

### API (`include/mptensor/mptensor.hpp` or a new `include/mptensor/initialize.hpp`)

```cpp
namespace mptensor {
void initialize(int argc, char** argv);  // idempotent
void finalize();                         // idempotent
}
```

### `mptensor::initialize(argc, argv)`

1. `mpi::initialize(argc, argv)`.
2. MPI builds: `BlacsGrid::init()` on every rank (idempotent).
3. No-MPI builds: step 1 only.

### Ownership of MPI

- An internal flag records whether mptensor called `MPI_Init`, either in
  `mpi::initialize` or in the lazy `BlacsGrid::init`.
- `mpi::initialize` calls `MPI_Init` only if MPI is not initialized, and sets
  the flag when it does. It sets `mpi::rank`, `size`, `is_root` as today.
- `mpi::finalize()` calls `MPI_Finalize` only if the flag is set and MPI is
  not finalized yet.

### Where the state lives

- `src/mpi.cc`, anonymous namespace: `owns_mpi` (mptensor called
  `MPI_Init`). Only `mpi::finalize()` reads it.
- `src/scalapack/blacsgrid.cc`, as today: `is_initialized`, `blacs_exited`,
  the keyvals.
- New `src/initialize.cc`: `mptensor::initialize/finalize` and an
  `exit_handler_registered` flag; it registers the atexit handler once.
- A private header `src/internal.hpp` (not installed) declares the internal
  functions the sources share:
  - `mpi::internal::ensure_initialized(argc, argv)`: `MPI_Init` if needed,
    sets `owns_mpi`; used by `mpi::initialize` and `BlacsGrid::init`.
  - `internal::register_exit_handler()`: used by `mpi::initialize` and
    `BlacsGrid::init`.
- Users see none of these flags.

### Exit handling

- One atexit handler for all of mptensor, registered once (by the first of
  `mpi::initialize` / `BlacsGrid::init`). It calls `mptensor::finalize()`.
- `mptensor::finalize()`:
  1. If BLACS was initialized and MPI is not finalized: `Cblacs_exit(1)`
     (keep MPI alive), set `blacs_exited`.
  2. `mpi::finalize()` (finalizes MPI only if mptensor initialized it).
- `BlacsGrid::exit()` no longer calls `MPI_Finalize` and `BlacsGrid::init()`
  no longer registers its own atexit handler. `BlacsGrid::exit()` only does
  step 1; `mptensor::finalize()` calls it.
- The lazy `BlacsGrid::init()` starts MPI through the same internal function
  as `mpi::initialize` (in `src/mpi.cc`), so the ownership flag is set in
  one place.
- If the user calls `MPI_Finalize` before exit, the handler does nothing
  (unchanged: the `MPI_COMM_SELF` sentinel already keeps BLACS calls out of
  `MPI_Finalize`).
- Using mptensor after `mptensor::finalize()` is not supported.

### Behaviour change

- A program that calls `MPI_Init` itself but never `MPI_Finalize` is no longer
  finalized by mptensor. This was already invalid MPI. With Intel MPI such a
  program now ends with "BAD TERMINATION" on 2 or more processes. Migration:
  call `MPI_Finalize`, or let `mptensor::initialize` start MPI.
- `mpi::finalize()` now does nothing when the program started MPI itself.

### Callers to migrate

- examples and `tests/package/consumer`: `mpi::initialize` →
  `mptensor::initialize`.
- `tests/common/gtest_mpi_main.cc`: call `mptensor::initialize` after
  `MPI_Init`, keep its own `MPI_Finalize`.
- Doxygen / README: recommend `mptensor::initialize` as the first call.

### Tests (`tests/programs`, 1–4 processes)

- `exit_without_finalize`: change to call `mptensor::initialize` without
  `MPI_Init` and rely on the atexit handler (mptensor owns MPI).
- New: user `MPI_Init` + `mptensor::initialize` + user `MPI_Finalize`.
- New: `mptensor::initialize` called twice, then sub-communicator tensors
  still work (cache kept).
- Existing `exit_after_blacs_exit` and `partial_first_communicator` keep
  passing; `partial_first_communicator` also gets a variant with
  `mptensor::initialize` where some ranks create no tensor at all.
- `tests/legacy` (own `MPI_Init` + atexit `MPI_Finalize`) keeps passing.

## Left to the builder

- Header placement of the new functions.
- Exact names of internal flags.
- Whether `BlacsGrid::init/exit` stay public (they may become internal).
