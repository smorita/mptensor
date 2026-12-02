# Tensor Constructors with Brace-Initialized Shapes and Matrix Options: Design

- Date: 2026-10-22
- Target branch: `develop`

## 1. Background and intent

We want users to write a tensor's shape as a braced list:

```cpp
DTensor A({2, 3});
DTensor B({3, 4, 5});
DTensor C({CHI, CHI}, 1);   // CHI may be size_t, int, ptrdiff_t, ...
```

Today this does not work reliably, for three reasons:

1. **The communicator is a bare integer in some builds.** `comm_type` is `int`
   for `lapack::Matrix`, for non-MPI builds, and for MPICH (where `MPI_Comm` is
   an `int` handle). With `explicit Tensor(const comm_type&)`, the call
   `Tensor({3})` resolves to the communicator constructor, because `{3} -> int`
   is an exact match while `{3} -> Shape` is a user-defined conversion. The
   result is an empty tensor with communicator 3: a silent bug.
2. **`Shape` is implicitly constructible from one integer**
   (`index.hpp:131`, documented as "`Axes a = 2;` creates `[2]`"). Combined
   with a non-explicit `Tensor(comm, Shape)`, the braced list `{2, 3}` can be
   read as "comm = 2, shape = (3)", which makes `Tensor({2, 3})` ambiguous. It
   also means a removed `Tensor(comm)` would silently become
   `Tensor(Shape(comm))`.
3. **Braced shapes narrow.** `Shape`'s `initializer_list<ptrdiff_t>` makes
   `{N, M}` with `size_t` variables a narrowing conversion: a hard error with
   clang-based compilers (icpx), a warning with GCC.

There is also a separation-of-concerns problem. `upper_rank` is a property of
the tensor; the communicator is a property of the distributed matrix that
stores it. Today both are mixed into one positional constructor list with the
communicator first. This design moves matrix-level settings into a dedicated
options type that `Tensor` passes through to the matrix without inspecting it.

The primary user is TeNeS. In TeNeS, almost all tensors are created with the
communicator of an existing tensor (`const auto comm = C1.get_comm();`
followed by `ptensor(comm, Shape(...))`). Inheriting settings from an existing
tensor is therefore the main path, and building options from a raw
communicator is the rare path.

## 2. Goals, non-goals, anti-goals

### Goals

- `Tensor({2, 3})`, `Tensor({N, M}, UpperRank(k))`, `Tensor({N, M}, opts)` and
  `Tensor({N, M}, UpperRank(k), opts)` resolve as intended for any mix of integer
  types, with GCC and clang-based compilers, with and without MPI.
- Matrix-level settings (currently only the communicator) travel in a
  per-backend `MatrixOptions` type. `Tensor` and `Matrix` exchange this type
  instead of `comm_type`.
- Creation helpers modelled on numpy: `zeros_like`, `ones_like`, `full_like`,
  `from_vector`.
- Existing comm-first `Tensor` constructors keep working for now, with a
  deprecation warning.

### Non-goals

- `sum` (reduction over axes). Requested, but a separate project to be
  designed after this one.
- Inferring a dimension from `-1` in `reshape` (still out of scope, as in the
  2026-10-02 signed-index design).
- Updating TeNeS. TeNeS will follow this change later.
- Adding block-size or process-grid settings to the options. The BLACS grid
  keeps being derived from the communicator.

### Anti-goals (would be a failure even if everything compiles)

- Any call that silently means something other than what it reads as, for
  example `Tensor({3})` becoming a communicator constructor, or a leftover
  `Tensor(comm)` becoming `Tensor(Shape(comm))`. Such calls must either work
  as written or fail to compile.
- Overload resolution that differs between GCC and clang-based compilers for
  the supported call forms.
- Losing `contract(A, 0, 2)`, `tensordot(A, B, 1, 0)`, `Axes a = 2;` or
  negative axes.

## 3. Matrix options

### 3.1 Types

One options type per backend, independent of the value type so that a
`Tensor` and its `rebind<D>` share it:

| Backend | Type | Holds |
|---|---|---|
| ScaLAPACK | `mptensor::scalapack::MatrixOptions` | an `MPI_Comm` |
| LAPACK | `mptensor::lapack::MatrixOptions` | nothing |

Each `Matrix<C>` exposes it as `using options_type = MatrixOptions;`.
`comm_type` stays on the matrix classes because `get_comm()` and the
deprecated `Tensor` constructors still use it.

### 3.2 Interface

```cpp
class MatrixOptions {
 public:
  MatrixOptions() = default;                       // default communicator
  static MatrixOptions with_comm(const comm_type& comm);
  const comm_type& comm() const;
  // private data: the communicator (ScaLAPACK only)
};
```

- ScaLAPACK: the default is `MPI_COMM_WORLD` (the current default of
  `scalapack::Matrix()`). `with_comm(c)` stores `c`.
- LAPACK: `with_comm(int)` accepts and ignores its argument; `comm()` returns
  `0`. This mirrors today's `comm_dummy` behaviour and lets generic code such
  as TeNeS (which switches backends with `_NO_MPI`) compile unchanged.

**Hard constraint:** `MatrixOptions` must have **no constructor taking a single
communicator or integer**, not even an `explicit` or `private` one, and must
not be an aggregate. GCC considers explicit and inaccessible constructors when
it checks whether `{3}` converts to `MatrixOptions`, and then reports
`Tensor({3})` as ambiguous with `Tensor(const Shape&)`. Construction from a
communicator goes only through the named function `with_comm`. This was
verified with GCC and icpx.

Users who build options from a raw communicator write
`DTensor::options_type::with_comm(comm)` or, in templates,
`typename tensor::options_type::with_comm(comm)`. We decided not to add a
shorter free function `mptensor::with_comm(comm)`; the expected everyday path is
`T.get_matrix_options()` or the `*_like` helpers.

### 3.3 Matrix constructors

Both backends end up with exactly two constructors:

```cpp
Matrix();                                    // same as Matrix(options_type{})
explicit Matrix(const options_type& opts);
```

Removed without deprecation (the matrix classes are rarely used directly):

- `Matrix(const comm_type&)`
- `Matrix(size_t n_row, size_t n_col)`: unused anywhere.
- `Matrix(const comm_type&, size_t n_row, size_t n_col)`: used only by
  `Matrix::transpose()`.
- `Matrix::transpose()`: has no callers. Tensor-level `transpose` does not use
  it.

Sizes keep being set through `init(n_row, n_col)`, as `Tensor` already does.
Add `const options_type& get_options() const;` to both matrix classes so that
`Tensor` can return its options. Each matrix stores the `MatrixOptions` it was
constructed with as a member, and `get_options()` returns that object. This
matters because `BlacsGrid::init_grid()` (`src/scalapack/blacsgrid.cc`) may
`MPI_Comm_dup` the communicator when a grid of a different shape already
exists for the same handle. In that case `get_comm()` returns the grid's
communicator, while `get_options().comm()` returns the one the user passed,
so tensors created through `zeros_like` or `get_matrix_options()` go through
the same grid logic again. `get_comm()`, `get_comm_size()` and
`get_comm_rank()` stay.

Update the documented interface in
`include/mptensor/matrix/interface/interface.hpp` and `interface_doc.hpp` to
match: `options_type`, the two constructors, `get_options()`.

## 4. Tensor

### 4.1 Types

Add `using options_type = typename MatrixType::options_type;`. Keep
`comm_type`.

### 4.2 Constructors

Every constructor with one argument, or with two or more arguments, is `explicit`.
The two-or-more case matters: GCC otherwise allows `{2, 3}` to convert to
`Tensor` through a two-argument constructor, which makes `Tensor({2, 3})`
ambiguous with the copy constructor.

New:

```cpp
Tensor();
explicit Tensor(const Shape& shape);
explicit Tensor(const Shape& shape, UpperRank upper_rank);
explicit Tensor(const Shape& shape, const options_type& opts);
explicit Tensor(const Shape& shape, UpperRank upper_rank, const options_type& opts);
explicit Tensor(const options_type& opts);                    // empty tensor
explicit Tensor(const Tensor<lapack::Matrix<value_type>>& t,  // distribute a
                const options_type& opts);                    // local tensor
```

- When `upper_rank` is omitted it is `rank / 2`, as today.
- `upper_rank` is passed as `mptensor::UpperRank`, a small type with an
  **explicit** constructor from any integer type (checked with
  `internal::checked_index_cast<size_t>`, so a negative value throws
  `std::out_of_range`) and `size_t value() const`. A plain integer is not
  accepted, so the migration slip `Tensor(shape, comm)` fails to compile on
  every platform instead of being read as `upper_rank = comm` where
  `MPI_Comm` is an integer. `upper_rank > shape.size()` throws
  `std::invalid_argument`.
- Only the constructors use `UpperRank`. `get_upper_rank()` still returns
  `size_t`, and `transpose(a, axes, urank_new)` keeps its `size_t` argument.
  The deprecated `Tensor(comm, shape, size_t)` keeps `size_t` as well.
- `Tensor(const options_type&)` replaces `Tensor(comm)`.
- `Tensor(t, opts)` keeps today's semantics of `Tensor(comm, t)`: shape and
  `upper_rank` come from `t`, and every process is assumed to hold the same
  data. Whether to also give it a default `opts` is left to the builder; the
  overload table in §7 must still hold.

Deprecated: kept, made `explicit`, marked
`[[deprecated("...")]]` with a message that names the replacement. Each one
forwards to the new form via `options_type::with_comm(comm)`:

| Deprecated | Replacement named in the message |
|---|---|
| `Tensor(const comm_type&, const Shape&)` | `Tensor(shape, opts)` |
| `Tensor(const comm_type&, const Shape&, size_t)` | `Tensor(shape, UpperRank(upper_rank), opts)` |
| `Tensor(const comm_type&, const Tensor<lapack::Matrix<value_type>>&)` | `Tensor(t, opts)` |
| `Tensor(const comm_type&, const std::vector<value_type>&)` | `from_vector` |

Removed: `explicit Tensor(const comm_type&)`. It is the one that captures
`Tensor({3})`. After removal, `Tensor(comm)` with an integer communicator
must fail to compile; §5 makes sure it does not turn into
`Tensor(Shape(comm))`.

There is deliberately **no** `Tensor(std::vector<value_type>)` or
`Tensor(std::vector<value_type>, opts)` constructor: `{2, 3}` would then read
as either a shape or a vector of values, making `Tensor({2, 3})` ambiguous
(verified with GCC and icpx). Use `from_vector`.

The internal constructor
`Tensor(const comm_type&, const internal::UShape&, size_t, internal::normalized_t)`
changes to take `const options_type&`. It is internal, so no deprecation is needed.

### 4.3 Accessors

- Add `const options_type& get_matrix_options() const;` (returns
  `Mat.get_options()`).
- Keep `get_comm()`, `get_comm_size()`, `get_comm_rank()`. Users need the raw
  communicator for their own MPI calls.

### 4.4 Internal call sites

Replace every internal use of the communicator constructors with the
options-based form. Known sites (line numbers as of this writing):

- `tensor_impl.hpp`: about 20 sites of the form
  `Tensor<MatrixType>(T.get_comm(), shape, urank, internal::normalized)`.
  These pass `T.get_matrix_options()` instead (for example at 1135, 1205,
  1279, 1349, 1417, 1602, 1764, 1907-1908, 2107, 2159, 2240, 2362, 2399 and
  2486).
- `tensor_impl.hpp:2549` (`solve` with `std::vector` arguments): calls the
  deprecated vector constructor `Tensor(a.get_comm(), b)`. Replace it with
  `from_vector<Tensor<MatrixType>>(b, a.get_matrix_options())`.
- `tensor_impl.hpp:996`, `2393` and `2478`: these build LAPACK tensors with
  `comm_type{}`. Use default options, or `from_vector` at 996.
- `tensor_impl.hpp:479` (`print_info_mpi`): declares a local `comm` that is
  never used. Remove it.
- `rsvd_impl.hpp`: three `get_comm()` uses.
- `matrix_lapack_impl.hpp:252` and `matrix_scalapack_impl.hpp:391`: removed
  with `Matrix::transpose()`.

The library must not trigger its own deprecation warnings.

## 5. Shape and Index

### 5.1 `Shape` becomes a distinct type

Today `Index`, `Axes` and `Shape` are all `BasicIndex<std::ptrdiff_t>`
(`index.hpp:209-215`). After this change:

- `Index` and `Axes` stay as they are: implicitly constructible from a single
  integer (`Axes a = 2;`, `contract(A, 0, 2)` keep working), with negative values
  allowed.
- `Shape` becomes a class derived from `Index`:
  - implicitly constructible from `Index`/`Axes`. This is safe: going from an
    integer to `Index` to `Shape` would need two user-defined conversions, and
    C++ never chains those implicitly;
  - implicitly constructible from a braced list and from two or more integers
    (`Shape(2, 3)`);
  - **explicit** when constructed from a single integer: `Shape s = 2;` and
    `reshape(A, 6)` no longer compile; `Shape(6)` still does;
  - elements stay signed (`ptrdiff_t`); negative sizes keep throwing in
    `to_internal_shape`, which is unchanged.
- `Tensor::shape()` returns `Shape`. Functions that take shapes
  (`Tensor` constructors, `reshape`, `extend`, the function form of `rsvd`)
  take `const Shape&`.

The builder must check how templated free functions over `BasicIndex<T>`
(for example `operator+`, `operator<<`) behave with the derived type. For
example, `a.shape() + b.shape()` yields `Index`, which converts back to `Shape`
implicitly. No caller in the library should need to change.

### 5.2 Braced elements accept any integer type

Introduce an element type (name suggestion: `internal::IndexValue<T>`,
templated on the target element type) with a non-explicit constructor
template from any integer type (and from unscoped enums, as
`is_index_value_v` allows today). It converts with the existing
`internal::checked_index_cast<T>`. The braced-list constructors of
`BasicIndex<T>` and of `Shape` take `std::initializer_list<IndexValue<T>>`.
Because `BasicIndex` is a template, this also applies to the internal
`internal::UIndex` (`BasicIndex<size_t>`), where the checked cast rejects
negative values.

Narrowing rules apply only to built-in conversions, so `{N, M, P}` with mixed
`size_t`, `int` and `ptrdiff_t` variables compiles without warnings, and range
errors are caught at run time. Floating-point elements (`{2.5, 2}`) do not
compile. This applies to `Index`/`Axes` as well as `Shape`; negative values
pass through `IndexValue` unchanged.

## 6. Creation helpers

All are free functions in namespace `mptensor`. The leading template parameter
`D` selects the value type of the result. It defaults to `void`, meaning "same
as the source". Put it first so that `zeros_like<complex>(T)` binds `complex`
to `D` and `MatrixType` is deduced.

```cpp
template <typename D = void, typename MatrixType>
auto zeros_like(const Tensor<MatrixType>& t);
template <typename D = void, typename MatrixType>
auto zeros_like(const Tensor<MatrixType>& t, const Shape& shape);

// ones_like: same two overloads.

template <typename D = void, typename MatrixType, typename V>
auto full_like(const Tensor<MatrixType>& t, const V& value);
template <typename D = void, typename MatrixType, typename V>
auto full_like(const Tensor<MatrixType>& t, const V& value, const Shape& shape);
```

The result type is `Tensor<MatrixType>` when `D` is `void`, otherwise
`typename Tensor<MatrixType>::template rebind<D>`.

What is inherited from `t`:

| Form | shape | upper_rank | options |
|---|---|---|---|
| without `shape` | from `t` | from `t` | from `t` |
| with `shape` | given | `rank / 2` of the new shape | from `t` |

The internal axis permutation (`axes_map`) is never inherited. The new tensor
starts with the identity mapping.

`full_like` takes the fill value second and the shape last, like
`numpy.full_like(a, fill_value, ..., shape=None)`. The value is converted to
the result's value type, so `full_like<complex>(T, 1.0)` is valid.

```cpp
template <typename TensorType, typename U>
TensorType from_vector(const std::vector<U>& v,
                       const typename TensorType::options_type& opts = {});
template <typename TensorType>
TensorType from_vector(const std::vector<typename TensorType::value_type>& v,
                       const typename TensorType::options_type& opts = {});
```

- `from_vector` returns a rank-1 tensor of length `v.size()` with
  `upper_rank` 0, as today's `Tensor(comm, vector)` does. All processes are
  assumed to hold the same `v`. For higher ranks, combine it with `reshape`.
- The tensor type must be given explicitly (`from_vector<DTensor>(v)`), because
  the options type does not carry the value type.
- Element conversion uses implicit conversion only. `int -> double` and
  `double -> complex` work; `complex -> double` does not compile.
- The non-template overload lets `from_vector<DTensor>({1.0, 2.0, 3.0})`
  compile, since a braced list cannot deduce `U`.

## 7. Required overload behaviour

These must hold with GCC and icpx, with and without MPI, with the deprecated
constructors present. `N`, `M` are `size_t`; `comm` is a `comm_type`; `opts`
is an `options_type`.

| Expression | Must resolve to |
|---|---|
| `Tensor({3})` | `Tensor(Shape)` |
| `Tensor({2, 3})` | `Tensor(Shape)` |
| `Tensor({4}, UpperRank(1))` | `Tensor(Shape, UpperRank)` |
| `Tensor({N}, UpperRank(ur))`, `Tensor({N, M}, UpperRank(1))` | `Tensor(Shape, UpperRank)`, no narrowing diagnostic |
| `Tensor({N, M}, opts)` | `Tensor(Shape, opts)` |
| `Tensor({N, M}, UpperRank(1), opts)` | `Tensor(Shape, UpperRank, opts)` |
| `Tensor({N, M}, 1)`, `Tensor(Shape(2, 3), comm)` | **does not compile** |
| `Tensor(opts)` | `Tensor(opts)` |
| `Tensor(lapack_tensor, opts)` | distribute constructor |
| `Tensor(comm, Shape(2, 3))` | deprecated constructor, warning |
| `Tensor(comm)` (integer `comm_type`) | **does not compile** |
| `Tensor({2.5, 2})` | **does not compile** |
| `contract(A, 0, 2)`, `tensordot(A, B, 1, 0)`, `Axes a = 2;` | unchanged |
| `Shape s = 2;`, `reshape(A, 6)` | **does not compile** |

All of these were checked on simplified models during design (scratch code,
not in the repository).

## 8. Tests

- Compile-time checks of §7 using `static_assert` with
  `std::is_constructible` / `std::is_convertible` (and an equivalent detection
  idiom for free functions), for both backends and both value types. Checks
  that "must resolve to" a particular overload can be done by giving each
  candidate an observable effect in a runtime test, or by asserting the
  resulting state (shape, upper_rank, local size).
- Runtime tests for the creation helpers: inherited shape/upper_rank/options
  rules, values (`0`, `1`, fill value), value-type change via `<D>`, and
  `from_vector` with converted element types.
- Runtime tests for `IndexValue`: mixed integer types, out-of-range values
  (unsigned values larger than `PTRDIFF_MAX`), and negative sizes still throwing
  through `to_internal_shape`.
- MPI tests (existing `gtest-mpi` setup): a tensor built with
  `with_comm(sub_communicator)` reports that communicator from `get_comm()`,
  and `zeros_like` of it keeps the sub-communicator.
- Update `tests/index/basic_index.cc:42` and `:76`, which test the implicit
  single-integer conversion for `SIndex` (`Index`). They still hold for `Index`
  and need a new counterpart asserting that `Shape` is not implicitly
  convertible from one integer.
- Existing tests and examples must keep compiling. Migrate their uses of the
  deprecated constructors so the build is warning-free. Known site:
  `examples/benchmark/rsvd.cc:67-68`
  (`ptensor o1(comm, Shape(...), 2)`); the tests use none.

## 9. Breaking changes (for release notes)

- `Tensor(comm)` removed. Use `Tensor(opts)` or `zeros_like`.
- `Tensor(comm, ...)` constructors deprecated and now `explicit`. Copy-list
  initialization such as `return {comm, shape};` stops compiling.
- Multi-argument `Tensor` constructors are `explicit`.
- `Shape` is a distinct type; `Shape s = 2;` and passing a single integer where a
  `Shape` is expected stop compiling.
- `Matrix` constructors other than `Matrix()` and `Matrix(options)` removed;
  `Matrix::transpose()` removed.

## 10. Decisions made by the designer (not discussed explicitly)

- Name `get_matrix_options()` on `Tensor` (follows `get_comm()`,
  `get_matrix()`, `get_upper_rank()`). `get_options()` on `Matrix`.
- `IndexValue` is applied to `Index`/`Axes` as well as `Shape`. It is
  templated on the element type, so the internal `UIndex` gets it too.
- `Matrix` stores its `MatrixOptions` as a member. `get_options()` returns the
  options the user passed, even if the BLACS grid duplicated the communicator.
- `Shape` elements stay signed.
- `full_like` converts the fill value to the result value type.
- `from_vector` produces rank-1 tensors only and permits only implicit element
  conversions.
- Compile-time overload tests via `static_assert`.

## 11. Left to the builder

- Exact file placement of `MatrixOptions` (with each matrix header or a new
  header per backend).
- Wording of deprecation messages.
- Whether `Tensor(t, opts)` also has a default `opts`, as long as §7 holds.
- Doxygen updates beyond the interface documentation named above.
