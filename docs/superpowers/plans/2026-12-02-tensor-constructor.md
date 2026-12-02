# Tensor Constructors with Brace-Initialized Shapes and Matrix Options Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `Tensor({2, 3})`, `Tensor({N, M}, upper_rank)` and `Tensor({N, M}, [upper_rank,] opts)` resolve as intended for any integer types, move the communicator into a per-backend `MatrixOptions` type, and add `zeros_like` / `ones_like` / `full_like` / `from_vector`.

**Architecture:** Bottom-up. First the index layer (`IndexValue` elements, then a distinct `Shape` type with an explicit single-integer constructor), then the matrix layer (`MatrixOptions`, two `Matrix` constructors, `get_options()`), then the tensor layer (options-based constructors, call-site migration, creation helpers), and last the deprecation/removal of the comm-first constructors with compile-time overload tests.

**Tech Stack:** C++17, CMake, GoogleTest (`tests/` infrastructure, `mptensor_add_test`), MPI + ScaLAPACK / LAPACK.

**Spec:** `docs/superpowers/specs/2026-10-22-tensor-constructor-design.md`

## Global Constraints

- The §7 overload table must hold with GCC and icpx, with and without MPI, with the deprecated constructors present. Any call that would silently mean something else must fail to compile instead.
- `MatrixOptions` has **no** constructor taking a single communicator or integer (not even explicit or private) and is **not** an aggregate. Construction from a communicator goes only through `static MatrixOptions with_comm(const comm_type&)`.
- Every `Tensor` constructor with one argument, or with two or more arguments, is `explicit`.
- No `Tensor(std::vector<value_type>)` constructor of any form other than the deprecated comm-first one.
- `Index`/`Axes` keep implicit construction from one integer (`Axes a = 2;`, `contract(A, 0, 2)`), and negative values stay allowed. `Shape` is explicit from one integer (`Shape(6)` works, `Shape s = 2;` does not compile).
- `Shape` elements stay `std::ptrdiff_t`; negative sizes keep throwing `std::invalid_argument` in `to_internal_shape`.
- The library and its tests/examples build without deprecation warnings (the one test file that calls deprecated constructors on purpose suppresses them locally).
- Count arguments (`upper_rank`) stay `size_t`.
- Out of scope: `sum`, `-1` in `reshape`, TeNeS, block-size/grid options, a free `mptensor::with_comm`.
- Work on branch `feature/tensor-constructor` from `develop`. Commit messages: plain imperative sentence, ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Never push without asking. Do not commit `.vscode/`.

## Decisions taken in this plan (spec §11)

- `MatrixOptions` lives in each backend's matrix header (`matrix_lapack.hpp`, `matrix_scalapack.hpp`), declared before `Matrix`.
- `Tensor(t, opts)` has **no** default `opts` (§7 stays as written).
- Deprecation messages, exactly:
  - `Tensor(comm, shape)`: `"use Tensor(shape, options_type::with_comm(comm))"`
  - `Tensor(comm, shape, upper_rank)`: `"use Tensor(shape, upper_rank, options_type::with_comm(comm))"`
  - `Tensor(comm, t)`: `"use Tensor(t, options_type::with_comm(comm))"`
  - `Tensor(comm, v)`: `"use from_vector<Tensor>(v, options_type::with_comm(comm))"`
- The internal tagged constructor keeps its argument order with options first: `Tensor(const options_type&, const internal::UShape&, size_t, internal::normalized_t)`.

## Review Focus

1. **Results of operations on a sub-communicator tensor** (`transpose`, `reshape`, `tensordot`, `svd` of a tensor built with `with_comm(sub)`): a user expects the result to live on the same sub-communicator. → `SubCommunicator.OperationsKeepOptions` (Task 4).
2. **`zeros_like` of a lazily transposed tensor** (`zeros_like(transpose(A, Axes(1, 0)))` before any data movement): expected shape is the transposed public shape, `upper_rank` from the source, and an identity `axes_map`. → `CreationHelpers.ZerosLikeOfTransposedTensor` (Task 5).
3. **Shape arithmetic and containers** (`Shape s = a.shape() + b.shape();`, `std::vector<Shape>`, `EXPECT_EQ` on `Shape`): these must keep compiling once `Shape` is its own type. → `ShapeType.ArithmeticAndContainers` (Task 2).
4. **Copy and assignment keep the options** (`TensorD B = A; C = A;` with `A` on a sub-communicator): expected `B/C.get_matrix_options().comm()` equals `A`'s. → `SubCommunicator.CopyKeepsOptions` (Task 4).
5. **Deprecated and new forms are equivalent** (`Tensor(comm, Shape(2, 3, 4), 2)` and `Tensor(Shape(2, 3, 4), 2, with_comm(comm))`): same shape, `upper_rank`, communicator and local size. → `DeprecatedConstructors.MatchNewForms` (Task 6).

## Local environment notes

- Locally, Intel MPI is used, where `MPI_Comm` is `int`. This is the case in which the old overload bug is visible. CI (`.github/workflows/build.yml`) uses GCC + OpenMPI, where `MPI_Comm` is a pointer.
- Four build directories (git-ignored), created once in Task 1:
  - `cmake -S . -B build/tc-icx-mpi   -G Ninja -DBUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Debug`
  - `cmake -S . -B build/tc-icx-nompi -G Ninja -DBUILD_TESTS=ON -DMPTENSOR_ENABLE_MPI=OFF -DCMAKE_BUILD_TYPE=Debug`
  - `cmake -S . -B build/tc-gcc-mpi   -G Ninja -DBUILD_TESTS=ON -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_BUILD_TYPE=Debug` (Intel MPI wrapper around g++ 13)
  - `cmake -S . -B build/tc-gcc-nompi -G Ninja -DBUILD_TESTS=ON -DMPTENSOR_ENABLE_MPI=OFF -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Debug`
  - Examples are `EXCLUDE_FROM_ALL`. Build them by target name: `cmake --build build/tc-icx-mpi --target rsvd reshape slice transpose`. These are the `examples/benchmark` programs; the other example directories define their own targets, so list them with `cmake --build build/tc-icx-mpi --target help`.
- **Per-task check:**
  `for b in tc-icx-mpi tc-gcc-nompi; do cmake --build build/$b && ctest --test-dir build/$b --output-on-failure || break; done`
- **Full check** (Tasks 2, 6 and the end): the same loop over all four directories.
- The machine has a single core, so build test targets only when iterating (`cmake --build build/tc-icx-mpi --target test_index`).

## File Structure

| Path | Change |
|---|---|
| `include/mptensor/index.hpp` | `internal::IndexValue<T>`; `BasicIndex` braced-list ctor; new `class Shape` |
| `include/mptensor/matrix/lapack/matrix_lapack.hpp`, `matrix_lapack_impl.hpp` | `MatrixOptions`, `options_type`, two ctors, `get_options()`; remove other ctors and `transpose()` |
| `include/mptensor/matrix/scalapack/matrix_scalapack.hpp`, `matrix_scalapack_impl.hpp` | same for ScaLAPACK |
| `include/mptensor/matrix/interface/interface.hpp`, `interface_doc.hpp` | documented interface: `options_type`, two ctors, `get_options()` |
| `include/mptensor/tensor.hpp`, `tensor_impl.hpp` | `options_type`, new/deprecated ctors, `get_matrix_options()`, creation helpers, call-site migration |
| `include/mptensor/rsvd_impl.hpp` | call-site migration |
| `tests/index/basic_index.cc`, `tests/index/shape.cc` (new), `tests/index/CMakeLists.txt` | index tests |
| `tests/matrix/CMakeLists.txt`, `tests/matrix/matrix_options.cc` (new), `tests/CMakeLists.txt` | matrix tests |
| `tests/tensor/constructors.cc`, `sub_communicator.cc`, `creation.cc`, `overloads.cc`, `deprecated_constructors.cc` (all new), `tests/tensor/CMakeLists.txt` | tensor tests |
| `tests/tensor/mpi_helpers.cc`, `tests/package/consumer/main.cc`, `examples/benchmark/rsvd.cc` | migrate off deprecated ctors |

Shared test helper (create in Task 1 as `tests/common/detect.hpp`, used by later tasks): a detection idiom for "this expression does not compile".

```cpp
// MPTENSOR_TEST_COMPILES(name, T, expr): defines name<T> = true iff expr is well-formed,
// where expr may use `T` and `std::declval`.
#define MPTENSOR_TEST_COMPILES(name, expr)                                   \
  template <typename T, typename = void> struct name : std::false_type {};   \
  template <typename T> struct name<T, std::void_t<decltype(expr)>> : std::true_type {};
```

---

### Task 1: `IndexValue` elements in braced lists

**Files:**
- Modify: `include/mptensor/index.hpp` (namespace `internal`, and `BasicIndex(std::initializer_list<T>)` at line 126)
- Create: `tests/common/detect.hpp`
- Modify: `tests/index/basic_index.cc`, `tests/index/CMakeLists.txt`

**Interfaces:**
- Produces: `template <typename T> class internal::IndexValue` with a non-explicit `template <typename I, enable_if<internal::is_index_value_v<I>>> IndexValue(I)` that stores `internal::checked_index_cast<T>(v)`, and `T value() const`. `BasicIndex<T>(std::initializer_list<internal::IndexValue<T>>)` replaces `BasicIndex(std::initializer_list<T>)`. `MPTENSOR_TEST_COMPILES` in `tests/common/detect.hpp`.

- [ ] **Step 1: Create the branch, commit the spec, configure the four build directories**

```bash
git switch -c feature/tensor-constructor develop
git add docs/superpowers/specs/2026-10-22-tensor-constructor-design.md docs/superpowers/plans/2026-12-02-tensor-constructor.md
git commit -m "Add design and plan for options-based tensor constructors"
```
Then run the four `cmake -S . -B build/tc-...` commands from the notes. Expected: all configure.

- [ ] **Step 2: Write the failing tests** in `tests/index/basic_index.cc`, and add `target_compile_options(test_index PRIVATE -Werror=narrowing)` in `tests/index/CMakeLists.txt`

```cpp
TEST(IndexValue, BracedListAcceptsMixedIntegerTypes) {
  const std::size_t n = 2; const int m = 3; const std::ptrdiff_t k = -1;
  const Index a{n, m, k};
  EXPECT_EQ(a, Index(2, 3, -1));
  const internal::UIndex u{n, m};
  EXPECT_EQ(u, internal::UIndex(2, 3));
}
TEST(IndexValue, BracedListAcceptsUnscopedEnums) {
  enum { kTwo = 2 };
  EXPECT_EQ((Index{kTwo, 0}), Index(2, 0));
}
TEST(IndexValue, OutOfRangeThrows) {
  const std::size_t huge = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW((Index{huge}), std::out_of_range);
  const int negative = -1;
  EXPECT_THROW((internal::UIndex{negative}), std::out_of_range);
}
MPTENSOR_TEST_COMPILES(BracesWithDouble, T{2.5, 2})
TEST(IndexValue, FloatingPointDoesNotCompile) {
  static_assert(!BracesWithDouble<Index>::value);
  static_assert(BracesWithDouble<std::vector<double>>::value);  // sanity check of the idiom
}
```

- [ ] **Step 3: Run to verify failure**

Run: `cmake --build build/tc-gcc-nompi --target test_index`
Expected: compile error (narrowing in `BracedListAcceptsMixedIntegerTypes`).

- [ ] **Step 4: Implement `internal::IndexValue<T>` and switch the braced-list constructor**

Place `IndexValue` after `checked_index_cast` in `index.hpp`. The constructor body is `idx.reserve(list.size()); for (auto v : list) idx.push_back(v.value());`.

- [ ] **Step 5: Run the per-task check.** Expected: all tests pass in both builds.

- [ ] **Step 6: Commit**

```bash
git add include/mptensor/index.hpp tests/common/detect.hpp tests/index
git commit -m "Accept any integer type in braced index lists"
```

---

### Task 2: `Shape` as a distinct type

**Files:**
- Modify: `include/mptensor/index.hpp:209-215` (replace `using Shape = Index;`)
- Create: `tests/index/shape.cc`; Modify: `tests/index/CMakeLists.txt` (add `shape.cc`)
- Modify: `tests/index/basic_index.cc:42`, `:76` (leave both tests as they are, but add a comment pointing to `ShapeType.NotImplicitFromOneInteger`)

**Interfaces:**
- Consumes: `internal::IndexValue<std::ptrdiff_t>` (Task 1).
- Produces: `class Shape : public Index` with:
  - `Shape() = default;`
  - `Shape(const Index&)` (implicit)
  - `Shape(std::initializer_list<internal::IndexValue<std::ptrdiff_t>>)` (implicit)
  - `template <typename... Ints> Shape(Ints...)` for `sizeof...(Ints) >= 2` and all `is_index_value_v` (implicit)
  - `template <typename I> explicit Shape(I)` for one `is_index_value_v` integer
  - implicit `Shape(const std::vector<U>&)` forwarding to `Index`, for any `U` that `BasicIndex` accepts
  
  `Tensor::shape()` keeps returning `Shape`, which is now the new type. No other signature changes.

- [ ] **Step 1: Write the failing tests** in `tests/index/shape.cc`

```cpp
MPTENSOR_TEST_COMPILES(ReshapeWithInt, reshape(std::declval<const T&>(), 6))
TEST(ShapeType, NotImplicitFromOneInteger) {
  static_assert(!std::is_same_v<Shape, Index>);
  static_assert(!std::is_convertible_v<int, Shape>);
  static_assert(std::is_constructible_v<Shape, int>);
  static_assert(std::is_convertible_v<int, Axes>);
  static_assert(std::is_convertible_v<Index, Shape>);
  static_assert(!ReshapeWithInt<TensorD>::value);
  EXPECT_EQ(Shape(6), Index(6));
}
TEST(ShapeType, BracesAndVariadic) {
  const std::size_t n = 2; const int m = 3;
  const Shape a = {n, m};
  EXPECT_EQ(a, Shape(2, 3));
  EXPECT_EQ(Shape{4}, Index(4));
}
TEST(ShapeType, ArithmeticAndContainers) {          // Review Focus 3
  const TensorD A(Shape(2, 3)), B(Shape(4));
  const Shape s = A.shape() + B.shape();
  EXPECT_EQ(s, Shape(2, 3, 4));
  std::vector<Shape> v; v.push_back(Shape(1, 2)); v.push_back(A.shape());
  EXPECT_EQ(v[1], Shape(2, 3));
  static_assert(std::is_same_v<decltype(A.shape()), Shape>);
}
TEST(ShapeType, NegativeSizeStillThrows) {
  EXPECT_THROW(to_internal_shape(Shape(2, -1)), std::invalid_argument);
}
```
(`TensorD` comes from `tests/common/tensor_types.hpp`.)

- [ ] **Step 2: Run to verify failure**

Run: `cmake --build build/tc-gcc-nompi --target test_index`
Expected: `static_assert` failures in `NotImplicitFromOneInteger`.

- [ ] **Step 3: Implement `class Shape`** in `index.hpp`. Keep the `Index` and `Axes` aliases. Doxygen: `\ingroup Index`. In the comment, say that a single integer requires `Shape(n)`.

- [ ] **Step 4: Run the full check (all four builds), including the existing `tests/tensor` and `tests/file_io` tests.** Expected: everything passes without changes to library callers. If a library call site stops compiling, fix it at the call site (for example by adding `Shape(...)` around a single integer), and list it in the commit message.

- [ ] **Step 5: Commit**

```bash
git add include/mptensor/index.hpp tests/index
git commit -m "Make Shape a distinct type that is explicit from one integer"
```

---

### Task 3: `MatrixOptions` and the two `Matrix` constructors

**Files:**
- Modify: `include/mptensor/matrix/lapack/matrix_lapack.hpp:45-91`, `matrix_lapack_impl.hpp:59-95` (ctors), `:252` (`transpose()`, delete)
- Modify: `include/mptensor/matrix/scalapack/matrix_scalapack.hpp:49-118`, `matrix_scalapack_impl.hpp:70-90` (ctors), `:391` (`transpose()`, delete)
- Modify: `include/mptensor/matrix/interface/interface.hpp:49-52`, `interface_doc.hpp` (ctor docs near 73 and 91)
- Modify: `include/mptensor/tensor_impl.hpp` constructors (lines 89-166): `Mat(comm)` becomes `Mat(options_type::with_comm(comm))`. This is only a temporary bridge; Task 4 replaces it.
- Create: `tests/matrix/CMakeLists.txt` (`test_matrix` from `matrix_options.cc`, linked to `mptensor_gtest_main`, `mptensor_add_test(matrix/test_matrix test_matrix)`), `tests/matrix/matrix_options.cc`; Modify: `tests/CMakeLists.txt` (`add_subdirectory(matrix)` before `tensor`)

**Interfaces:**
- Produces, per backend:
  - `class MatrixOptions { public: MatrixOptions(); static MatrixOptions with_comm(const comm_type&); const comm_type& comm() const; };`
    - ScaLAPACK holds `MPI_Comm comm_ = MPI_COMM_WORLD` and has `comm_type = MPI_Comm`.
    - LAPACK has `comm_type = int`; `with_comm` ignores its argument; `comm()` returns a reference to a `static const int` equal to `0`. Its default constructor must be **user-provided** (`MatrixOptions() {}`), because an empty class with `= default` is an aggregate in C++17.
  - `Matrix<C>::options_type` (= that backend's `MatrixOptions`); `Matrix(); explicit Matrix(const options_type&); const options_type& get_options() const;`.
  - Each Matrix stores its options in a member `options_type opts_`. ScaLAPACK builds `grid(opts.comm())`.

- [ ] **Step 1: Write the failing tests** in `tests/matrix/matrix_options.cc` (both backends; ScaLAPACK under `#ifndef _NO_MPI`)

```cpp
template <typename M> void check_options_type() {
  using O = typename M::options_type;
  static_assert(!std::is_aggregate_v<O>);
  static_assert(!std::is_constructible_v<O, int>);
  static_assert(!std::is_constructible_v<O, typename M::comm_type>);
  static_assert(std::is_same_v<O, typename M::template rebind<complex>::options_type>);
  static_assert(!std::is_constructible_v<M, typename M::comm_type>);
  static_assert(!std::is_constructible_v<M, std::size_t, std::size_t>);
  static_assert(!std::is_convertible_v<O, M>);   // Matrix(options) is explicit
}
TEST(MatrixOptions, LapackTypeRules) { check_options_type<lapack::Matrix<double>>(); }
TEST(MatrixOptions, LapackIgnoresCommunicator) {
  using O = lapack::Matrix<double>::options_type;
  EXPECT_EQ(O::with_comm(5).comm(), 0);
  const lapack::Matrix<double> m(O::with_comm(5));
  EXPECT_EQ(m.get_comm(), 0);
  EXPECT_EQ(m.get_options().comm(), 0);
}
#ifndef _NO_MPI
TEST(MatrixOptions, ScalapackTypeRules) { check_options_type<scalapack::Matrix<double>>(); }
TEST(MatrixOptions, ScalapackDefaultIsWorld) {
  using O = scalapack::Matrix<double>::options_type;
  EXPECT_EQ(O().comm(), MPI_COMM_WORLD);
  EXPECT_EQ(scalapack::Matrix<double>().get_comm(), MPI_COMM_WORLD);
  const scalapack::Matrix<double> m(O::with_comm(MPI_COMM_WORLD));
  EXPECT_EQ(m.get_options().comm(), MPI_COMM_WORLD);
}
#endif
```

- [ ] **Step 2: Run to verify failure**

Run: `cmake --build build/tc-icx-mpi --target test_matrix`
Expected: compile error, `options_type` is not a member.

- [ ] **Step 3: Implement `MatrixOptions`, the constructors and `get_options()`.** Then delete `Matrix(const comm_type&)`, `Matrix(size_t, size_t)`, `Matrix(const comm_type&, size_t, size_t)` and `transpose()` from both backends, and bridge the `Tensor` constructors as listed under Files. Update `interface.hpp` and `interface_doc.hpp`: add `options_type`, keep only the two constructors, add `get_options()`, and remove `transpose()` if it is documented there.

- [ ] **Step 4: Run the per-task check.** Expected: `test_matrix` and all existing tests pass.

- [ ] **Step 5: Commit**

```bash
git add include/mptensor/matrix include/mptensor/tensor_impl.hpp tests/matrix tests/CMakeLists.txt
git commit -m "Add MatrixOptions and reduce Matrix to two constructors"
```

---

### Task 4: Options-based `Tensor` constructors and call-site migration

**Files:**
- Modify: `include/mptensor/tensor.hpp:86-117` (types, ctors, accessor)
- Modify: `include/mptensor/tensor_impl.hpp:71-166` (ctor definitions), and the call sites at 1135, 1205, 1279, 1349, 1417, 1602, 1764 (via the local `comm` at 1719; replace the local with `const auto &opts = a.get_matrix_options();`), 1907-1908, 2107, 2159, 2240, 2362, 2393, 2399, 2478 and 2486. Delete the unused `comm` local at 479.
- Modify: `include/mptensor/rsvd_impl.hpp:110-111`, `:175`
- Create: `tests/tensor/constructors.cc`, `tests/tensor/sub_communicator.cc`; Modify: `tests/tensor/CMakeLists.txt`, and add `target_compile_options(test_tensor PRIVATE -Werror=narrowing)` there.

**Interfaces:**
- Consumes: `Matrix::options_type`, `Matrix(const options_type&)`, `Matrix::get_options()` (Task 3); `Shape` (Task 2).
- Produces on `Tensor<MatrixType>`:
  - `using options_type = typename MatrixType::options_type;`
  - `Tensor();`
  - `explicit Tensor(const Shape&);`
  - `explicit Tensor(const Shape&, size_t upper_rank);`
  - `explicit Tensor(const Shape&, const options_type&);`
  - `explicit Tensor(const Shape&, size_t upper_rank, const options_type&);`
  - `explicit Tensor(const options_type&);`
  - `explicit Tensor(const Tensor<lapack::Matrix<value_type>>&, const options_type&);`
  - internal `Tensor(const options_type&, const internal::UShape&, size_t, internal::normalized_t)`
  - `const options_type& get_matrix_options() const;` (returns `Mat.get_options()`).
  
  The comm-first constructors stay for now and delegate to the new ones through `options_type::with_comm(comm)`. Leave them non-deprecated until Task 6. The internal call sites pass `X.get_matrix_options()`. The LAPACK sites at 2393 and 2478 pass `typename Tensor<lapack::Matrix<complex>>::options_type{}`; 2399 and 2486 become `rebind<complex>(z_t, a.get_matrix_options())`. Leave 996 and 2549 to Task 5.

- [ ] **Step 1: Write the failing tests**

`tests/tensor/constructors.cc` (`TYPED_TEST` over `TensorTypes`; `using O = typename TypeParam::options_type; const O opts = O::with_comm(mpi::comm_world());`):

```cpp
TYPED_TEST(NewConstructors, ShapeOnly) {           // shape [2,3], urank 1, comm world
  const TypeParam A(Shape(2, 3));
  EXPECT_EQ(A.shape(), Shape(2, 3)); EXPECT_EQ(A.get_upper_rank(), 1u);
  EXPECT_EQ(A.get_comm(), mpi::comm_world());
}
TYPED_TEST(NewConstructors, ShapeUpperRank)        // Shape(2,3,4), 2 -> urank 2
TYPED_TEST(NewConstructors, ShapeOptions)          // Shape(2,3), opts -> urank 1, get_matrix_options().comm() == opts.comm()
TYPED_TEST(NewConstructors, ShapeUpperRankOptions) // Shape(2,3,4), 2, opts
TYPED_TEST(NewConstructors, OptionsOnly)           // TypeParam(opts): rank() == 0, options comm == opts.comm()
TYPED_TEST(NewConstructors, DistributeLocalTensor) // fill a local Tensor<lapack::Matrix<value_type>>(Shape(3,4)) with set_value(i,j -> 10*i+j),
                                                   // TypeParam(t, opts): shape/urank equal t's, every get_value matches
```

`tests/tensor/sub_communicator.cc` (whole file under `#ifndef _NO_MPI`, `TensorD` only). The fixture splits `MPI_COMM_WORLD` by `rank % 2` with `MPI_Comm_split` and frees the communicator in `TearDown`, after all tensors are gone:

```cpp
TEST_F(SubCommunicator, ReportsTheCommunicator) {
  const TensorD A(Shape(4, 4), TensorD::options_type::with_comm(sub));
  int cmp; MPI_Comm_compare(A.get_comm(), sub, &cmp);
  EXPECT_EQ(cmp, MPI_IDENT);
  EXPECT_EQ(A.get_matrix_options().comm(), sub);
  EXPECT_EQ(A.get_comm_size(), sub_size);
}
TEST_F(SubCommunicator, OperationsKeepOptions) {   // Review Focus 1
  // A as above; for each of transpose(A, Axes(1,0)), reshape(A, Shape(16)),
  // tensordot(A, A, Axes(1), Axes(0)), and u, vt from svd(A, u, s, vt):
  EXPECT_EQ(result.get_matrix_options().comm(), sub);
}
TEST_F(SubCommunicator, CopyKeepsOptions) {        // Review Focus 4
  // TensorD B = A; TensorD C; C = A;  -> both options comm == sub
}
```

- [ ] **Step 2: Run to verify failure**

Run: `cmake --build build/tc-icx-mpi --target test_tensor`
Expected: compile errors (`options_type`, `get_matrix_options` missing).

- [ ] **Step 3: Implement the constructors and the accessor.** Default `upper_rank` is `shape.size() / 2`; `Tensor()` and `Tensor(const Shape&)` use `options_type{}`.

- [ ] **Step 4: Migrate the call sites** listed under Files. Then check that no call remains: `grep -nE "\((T|a|u|mat_q)\.get_comm\(\)," include/mptensor/*.hpp` should print only line 2549.

- [ ] **Step 5: Run the per-task check.** The `test_tensor_mpi0004` run must exercise sub-communicators of size 2.

- [ ] **Step 6: Commit**

```bash
git add include/mptensor/tensor.hpp include/mptensor/tensor_impl.hpp include/mptensor/rsvd_impl.hpp tests/tensor
git commit -m "Construct tensors from Shape and MatrixOptions"
```

---

### Task 5: Creation helpers

**Files:**
- Modify: `include/mptensor/tensor.hpp` (declarations in a new `\ingroup TensorConstructor` block after the class), `tensor_impl.hpp` (definitions; migrate 996 and 2549)
- Create: `tests/tensor/creation.cc`; Modify: `tests/tensor/CMakeLists.txt`

**Interfaces:**
- Consumes: Task 4 constructors and `get_matrix_options()`.
- Produces (namespace `mptensor`), exactly as in spec §6:
  - `internal::like_t<D, MatrixType>`: `Tensor<MatrixType>` if `D` is `void`, else `typename Tensor<MatrixType>::template rebind<D>`
  - `zeros_like<D = void>(t)`, `zeros_like<D = void>(t, const Shape&)`, `ones_like` (same two), `full_like<D = void>(t, const V& value)`, `full_like<D = void>(t, const V& value, const Shape&)`, all returning `internal::like_t<D, MatrixType>`
  - `from_vector<TensorType>(const std::vector<U>&, const typename TensorType::options_type& = {})`, enabled only when `!std::is_same_v<U, typename TensorType::value_type> && std::is_convertible_v<U, typename TensorType::value_type>`. The constraint is there so it cannot be ambiguous with the next overload.
  - `from_vector<TensorType>(const std::vector<typename TensorType::value_type>&, const typename TensorType::options_type& = {})`
  
  Without a shape argument, the helpers use `t.shape()` and `t.get_upper_rank()`. With a shape argument, they use `shape.size() / 2`. They always use `t.get_matrix_options()`, and they never copy `axes_map`. Fill the result with `operator=(value_type)`. `from_vector` produces a rank-1 tensor with `upper_rank` 0, filled as the current `Tensor(comm, vector)` does (`tensor_impl.hpp:156-166`); move that body here.

- [ ] **Step 1: Write the failing tests** in `tests/tensor/creation.cc` (`TYPED_TEST` over `TensorTypes` unless noted; `all_equal(t, v)` = every local element equals `v`)

```cpp
TYPED_TEST(CreationHelpers, ZerosLikeInheritsEverything)   // A(Shape(2,3,4), 2); Z = zeros_like(A): shape, urank 2, all 0
TYPED_TEST(CreationHelpers, OnesLikeWithShape)             // ones_like(A, Shape(5, 6, 7, 8)): urank 2 (= 4/2), all 1
TYPED_TEST(CreationHelpers, BracedShapeArgument)           // zeros_like(A, {2, 3}) and zeros_like<complex>(A, {2, 3}) compile; shape (2,3)
TYPED_TEST(CreationHelpers, FullLikeValue)                 // full_like(A, 2.5): all 2.5; full_like(A, 7, Shape(3)): all 7
TEST(CreationHelpers, ValueTypeChange) {                   // TensorD A(Shape(2,2))
  auto Z = full_like<complex>(A, 1.0);
  static_assert(std::is_same_v<decltype(Z), TensorC>);
  // all elements == complex(1.0, 0.0)
}
TYPED_TEST(CreationHelpers, ZerosLikeOfTransposedTensor) { // Review Focus 2
  const TypeParam A(Shape(2, 3, 4), 1);
  const TypeParam T = transpose(A, Axes(2, 0, 1));
  const auto Z = zeros_like(T);
  EXPECT_EQ(Z.shape(), Shape(4, 2, 3)); EXPECT_EQ(Z.get_upper_rank(), T.get_upper_rank());
  EXPECT_EQ(Z.get_axes_map(), internal::identity_axes(3));
}
TEST(FromVector, Conversions) {
  const auto a = from_vector<TensorD>(std::vector<int>{1, 2, 3});
  const auto b = from_vector<TensorD>({1.0, 2.0, 3.0});
  const auto c = from_vector<TensorC>(std::vector<double>{1.0, 2.0});
  // a: shape (3), urank 0, a.flatten() == {1.0, 2.0, 3.0}; same checks for b and c
}
MPTENSOR_TEST_COMPILES(FromComplexVector, from_vector<T>(std::vector<complex>{}))
TEST(FromVector, NarrowingTypeDoesNotCompile) {
  static_assert(!FromComplexVector<TensorD>::value);
  static_assert(FromComplexVector<TensorC>::value);
}
#ifndef _NO_MPI
TEST_F(SubCommunicator, ZerosLikeKeepsSubCommunicator)     // in sub_communicator.cc: zeros_like(A).get_matrix_options().comm() == sub
#endif
```

- [ ] **Step 2: Run to verify failure**

Run: `cmake --build build/tc-gcc-nompi --target test_tensor`
Expected: `zeros_like` was not declared.

- [ ] **Step 3: Implement the helpers.** Then migrate the remaining call sites:
  - `tensor_impl.hpp:996` becomes `from_vector<LocalTensor>(get_matrix().flatten())`.
  - `:2549` becomes `from_vector<Tensor<MatrixType>>(b, a.get_matrix_options())`.
  - The deprecated `Tensor(comm, vector)` becomes `: Tensor(from_vector<Tensor>(v, options_type::with_comm(comm)))`.

- [ ] **Step 4: Run the per-task check.** Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add include/mptensor/tensor.hpp include/mptensor/tensor_impl.hpp tests/tensor
git commit -m "Add zeros_like, ones_like, full_like and from_vector"
```

---

### Task 6: Deprecate the comm-first constructors and pin the overload table

**Files:**
- Modify: `include/mptensor/tensor.hpp` (ctor block), `tensor_impl.hpp` (remove `Tensor(const comm_type&)` definition at 89)
- Create: `tests/tensor/overloads.cc`, `tests/tensor/deprecated_constructors.cc`; Modify: `tests/tensor/CMakeLists.txt`
- Modify: `tests/tensor/mpi_helpers.cc:21`, `tests/package/consumer/main.cc:13`, `examples/benchmark/rsvd.cc:67-68`

**Interfaces:**
- Consumes: everything above.
- Produces: the four comm-first constructors are `explicit` and `[[deprecated(...)]]`, with the exact messages from "Decisions taken in this plan". `Tensor(const comm_type&)` is removed.

- [ ] **Step 1: Write the failing tests**

`tests/tensor/overloads.cc` (types: `TensorD`, `TensorC`, `Tensor<lapack::Matrix<double>>`, `Tensor<lapack::Matrix<complex>>`; `N`, `M` are `std::size_t`):

```cpp
MPTENSOR_TEST_COMPILES(FromComm, T(std::declval<typename T::comm_type>()))
MPTENSOR_TEST_COMPILES(FromDoubleBraces, T({2.5, 2}))
MPTENSOR_TEST_COMPILES(Contract02, contract(std::declval<const T&>(), 0, 2))
MPTENSOR_TEST_COMPILES(Tensordot10, tensordot(std::declval<const T&>(), std::declval<const T&>(), 1, 0))
template <typename T> void static_rules() {
  static_assert(!FromComm<T>::value);
  static_assert(!FromDoubleBraces<T>::value);
  static_assert(Contract02<T>::value && Tensordot10<T>::value);
  static_assert(!std::is_convertible_v<Shape, T>);                                   // explicit
  static_assert(!std::is_convertible_v<typename T::options_type, T>);
}
TYPED_TEST(Overloads, StaticRules) { static_rules<TypeParam>(); }
TYPED_TEST(Overloads, BracedShapes) {
  const std::size_t N = 2, M = 3, ur = 1;
  using O = typename TypeParam::options_type; const O opts;
  const TypeParam a({3});           // shape (3), urank 0, comm == mpi::comm_world() (not 3)
  const TypeParam b({2, 3});        // shape (2,3), urank 1
  const TypeParam c({4}, 1);        // shape (4), urank 1
  const TypeParam d({N}, ur);       // shape (2), urank 1
  const TypeParam e({N, M}, 1);     // shape (2,3), urank 1
  const TypeParam f({N, M}, opts);  // shape (2,3), urank 1
  const TypeParam g({N, M}, 1, opts);
  const TypeParam h(opts);          // rank 0
  // EXPECT_EQ on shape() / get_upper_rank() / get_comm() for each, as commented
}
```

`tests/tensor/deprecated_constructors.cc`: wrap the file body in `#pragma GCC diagnostic push` / `ignored "-Wdeprecated-declarations"` / `pop`.

```cpp
TYPED_TEST(DeprecatedConstructors, MatchNewForms) {   // Review Focus 5
  const auto comm = mpi::comm_world();
  using O = typename TypeParam::options_type;
  const TypeParam a(comm, Shape(2, 3, 4), 2), b(Shape(2, 3, 4), 2, O::with_comm(comm));
  // equal shape(), get_upper_rank(), get_comm(), local_size()
  const TypeParam c(comm, Shape(2, 3));                 // shape (2,3), urank 1
  const TypeParam v(comm, std::vector<typename TypeParam::value_type>{1, 2});  // shape (2), urank 0
}
```

- [ ] **Step 2: Run to verify failure**

Run: `cmake --build build/tc-icx-mpi --target test_tensor`
Expected: `static_assert(!FromComm<T>::value)` fails. With Intel MPI, `Tensor({3})` may also be reported as ambiguous.

- [ ] **Step 3: Implement.** Mark the four comm-first constructors `explicit [[deprecated(...)]]` and delete `Tensor(const comm_type&)`. Migrate:
  - `mpi_helpers.cc:21` to `TypeParam A(Shape(2, 3), TypeParam::options_type::with_comm(mpi::comm_world()))`
  - `consumer/main.cc:13` the same way with `DTensor`
  - `rsvd.cc:67-68` to `ptensor o1(Shape(n + 2, n, n * n), 2, ptensor::options_type::with_comm(comm))` (and `o2` the same way)

- [ ] **Step 4: Run the full check over all four builds,** and also build every example target listed by `cmake --build build/tc-icx-mpi --target help` under `examples/`. Expected: everything passes, and every example compiles.

- [ ] **Step 5: Check that the build is free of deprecation warnings, and that the deprecation actually fires**

Run: `for b in tc-icx-mpi tc-gcc-mpi; do touch include/mptensor/tensor.hpp; cmake --build build/$b 2>&1 | grep -c "deprecated"; done`
Expected: `0` for both. The only intentional calls are in `deprecated_constructors.cc`, which suppresses the warning.

Run: `printf '#include <mptensor/mptensor.hpp>\nint main(){ mptensor::Tensor<mptensor::lapack::Matrix<double>> t(0, mptensor::Shape(2,3)); }\n' > /tmp/claude-1000/-home-morita-project-mptensor/6cf0c7fa-9b35-4273-b9d4-0ff02e06beb4/scratchpad/dep.cc && g++ -std=c++17 -fsyntax-only -Iinclude -Ibuild/tc-gcc-nompi/include -D_NO_MPI /tmp/claude-1000/-home-morita-project-mptensor/6cf0c7fa-9b35-4273-b9d4-0ff02e06beb4/scratchpad/dep.cc 2>&1 | grep -o "use Tensor(shape, options_type::with_comm(comm))"`
Expected: the message is printed. If the include path for the generated headers differs, use the one in `build/tc-gcc-nompi/compile_commands.json`.

- [ ] **Step 6: Build `tests/legacy` once** (`-DBUILD_LEGACY_TESTS=ON` in `tc-icx-mpi`). Expected: it compiles and passes. Deprecation warnings are allowed there because `tests/legacy` is frozen. Then switch the option back off.

- [ ] **Step 7: Commit**

```bash
git add include/mptensor tests examples
git commit -m "Deprecate comm-first Tensor constructors and remove Tensor(comm)"
```

---

## Finishing

- Full check over all four builds once more on the final commit.
- Rebuild the Doxygen docs if `BUILD_DOCS` is configured, and confirm there are no new warnings for `MatrixOptions`, `Shape` or the creation helpers.
- The release notes are not part of this plan. Spec §9 holds the breaking-change list to copy into them when the release is made.
