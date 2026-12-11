# multiply_vector with a List of Vectors: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an overload `Tensor::multiply_vector(vecs, axes)`. It multiplies `vecs[k]` along `axes[k]` for every `k`, takes any number of vectors, and does not copy them.

**Architecture:**
- Vectors are passed as `std::reference_wrapper<const std::vector<T>>`:
  - braced lists go through a `std::initializer_list` overload;
  - lists built at run time go through a `std::vector` overload.
- There is one set for `double` vectors and one set for `value_type` vectors. For real tensors the second set takes an unused type, so it never collides with the first.
- All four overloads forward to one private template that:
  1. checks every argument first;
  2. then runs one OpenMP loop over the local elements.

**Tech Stack:** C++17 (no `requires`, no `std::span`), OpenMP, MPI/ScaLAPACK, CMake/ctest, GoogleTest.

**Spec:** `docs/superpowers/specs/2026-12-11-multiply-vector-list-design.md`

**Issue:** smorita/mptensor#19

## Global Constraints

- Stay on C++17. `target_compile_features(mptensor PUBLIC cxx_std_17)` does not change.
- The existing overloads are not changed. Every current call must still compile and give the same result:
  - `multiply_vector(vec, ax)`
  - `multiply_vector(vec0, ax0, vec1, ax1)` and the 3- and 4-vector forms
- The new overloads never copy a vector, and they reject temporaries at compile time. That rejection comes from `std::reference_wrapper`'s deleted rvalue constructor.
- All vectors in one call have the same element type: `double`, or the tensor's `value_type`.
- Errors are thrown in Release builds as well, before the tensor is touched. A throw leaves the tensor unchanged.
- Each vector must be the same on every rank. This is the same requirement as the existing overloads. The new code does no communication.
- Work on branch `feature/multiply-vector-list` from `develop`. Never stage `.vscode/`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- TeNeS is not changed here.

## Decisions

The spec gives the reasons. This table is a summary for the builder.

| Topic | Decision |
|---|---|
| Argument form | A list of vectors and a list of axes (`Axes`), not a variadic template. |
| How vectors are held | `std::reference_wrapper<const std::vector<T>>`, so there are no copies and temporaries are rejected. |
| Element types | A `double` set, plus a `value_type` set for complex tensors. A real tensor gets the second set with `internal::MultiplyVectorUnused` in place of `value_type` (`std::conditional_t`). |
| `vecs.size() != axes.size()` | Throw `std::invalid_argument`. |
| `vecs[k].size() < shape()[axes[k]]` | Throw `std::invalid_argument`. Today's overloads only `assert`. |
| Axis out of range | Throw `std::out_of_range`, via `normalize_axis`, as in the existing overloads. |
| Repeated axis | Allowed. The factors multiply. Documented. |
| Empty list | No-op. Pass an empty `std::vector<VectorRef<double>>`: a bare `{}` is ambiguous between the overloads, and that is acceptable. |
| Order of multiplication | `Mat[i] *= ((v0 * v1) * v2) * ...`, the same order as the fixed overloads. The results are then bitwise equal to the 2-, 3- and 4-vector overloads. |

## File Structure

| File | Change |
|---|---|
| `include/mptensor/vector_ref.hpp` (new) | `VectorRef<T>` and `internal::MultiplyVectorUnused`. Includes `<functional>` and `<vector>`. |
| `include/mptensor/tensor.hpp` | Include `vector_ref.hpp` and `<initializer_list>` at the top. Add the member alias `multiply_vector_alt_type`, four public declarations and one private helper declaration. Include `multiply_vector_impl.hpp` at the end, after `tensor_impl.hpp`. |
| `include/mptensor/multiply_vector_impl.hpp` (new) | Every `multiply_vector` definition: the existing 1–4 vector overloads (moved in Task 1), then the new overloads and the helper (Task 3). Same include guard and license header style as `tensor_impl.hpp`. |
| `include/mptensor/tensor_impl.hpp` | Lose the existing `multiply_vector` definitions (lines 759-910), moved in Task 1. |
| `tests/tensor/multiply_vector.cc` | New typed tests (`TensorTypes` = real and complex; LAPACK and ScaLAPACK through the build). |
| `tests/tensor/CMakeLists.txt` | Add `multiply_vector.cc` to `test_tensor`. Sources are listed explicitly, so no GLOB re-configure is needed beyond the normal one. |

## Review Focus

1. **Overload resolution.**
   - The existing calls `T.multiply_vector(v, 2)` and `T.multiply_vector(v, 1, w, 0)` must still pick the old overloads (Task 2, `OldOverloadsUnchanged`).
   - `{a, b}` must pick the `initializer_list` overload and not the `std::vector` one.
   - On a real tensor, `{d, d}` must not be ambiguous.
2. **No copies.** The helper reads through `vecs[k].get()`. Nothing builds a `std::vector<std::vector<...>>`.
3. **Exception safety.** All checks run before `prep_local_to_global()` and before the loop.
4. **Unused instantiation.** The `MultiplyVectorUnused` overloads are declared for real tensors but never called. Member functions of a class template are instantiated only when used, so their bodies are never compiled for `Unused`. The repository has no explicit instantiation `template class Tensor<...>`. If one is ever added, these bodies would fail to compile; note this in a comment.

---

### Task 1: Move the existing overloads (no behaviour change)

**Files:**
- Create: `include/mptensor/multiply_vector_impl.hpp`
- Modify: `include/mptensor/tensor_impl.hpp`, `include/mptensor/tensor.hpp`

- [ ] **Step 1: Create the branch**

```bash
git switch develop && git pull --ff-only && git switch -c feature/multiply-vector-list
```

- [ ] **Step 2: Move the code**

Move the four existing `multiply_vector` definitions, with their Doxygen, from `tensor_impl.hpp` (lines 759-910) into the new `multiply_vector_impl.hpp`. Do not change them.

The new file:
- gets the same license header as `tensor_impl.hpp`;
- gets the include guard `_MPTENSOR_MULTIPLY_VECTOR_IMPL_HPP_`;
- includes what the moved code uses (`<cassert>`, `<vector>`, `mptensor/index.hpp`, `mptensor/tensor.hpp`).

At the end of `tensor.hpp`, add `#include "mptensor/multiply_vector_impl.hpp"` after `#include "mptensor/tensor_impl.hpp"`.

- [ ] **Step 3: Build and test**

Run the loop from Task 3, Step 3. Expected: 0 warnings, and every test passes, as on `develop`.

- [ ] **Step 4: Commit**

```bash
git add include/mptensor/multiply_vector_impl.hpp include/mptensor/tensor_impl.hpp include/mptensor/tensor.hpp
git commit -m "Move multiply_vector definitions to multiply_vector_impl.hpp"
```

### Task 2: Tests first

**Files:**
- Create: `tests/tensor/multiply_vector.cc`
- Modify: `tests/tensor/CMakeLists.txt`

- [ ] **Step 1: Write the tests**

Use the helpers from `tests/tensor/negative_index.cc`: `fill_tensor`, `func4_1`, `kL`, `kEps`, `max_abs`. Use a rank-5 tensor so that the 5-vector case exists. Fill it with a deterministic function, for example `func5_1` if `test_functions.hpp` has one; otherwise use a small local lambda.

```cpp
#include <functional>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "tensor_types.hpp"
#include "test_functions.hpp"

namespace mptensor_test {
namespace {

template <typename TensorType>
class MultiplyVectorList : public ::testing::Test {};
TYPED_TEST_SUITE(MultiplyVectorList, TensorTypes);

// v_k[i] = 1 + 0.25 * (k + 1) * i, long enough for every axis of the tensor.
std::vector<std::vector<double>> make_vectors(std::size_t n, std::size_t len);
```

Tests (each a `TYPED_TEST`):

| Name | Checks |
|---|---|
| `MatchesFixedOverloads` | For 1, 2, 3 and 4 vectors, the list call and the existing fixed overload give results whose `max_abs` difference is exactly `0.0`. Use the axes `(4, 0, 2, 1)`, out of order on purpose. |
| `FiveVectors` | `T.multiply_vector({v0, v1, v2, v3, v4}, Axes(0, 1, 2, 3, 4))` matches five single-vector calls in turn, within `kEps`. |
| `NegativeAxes` | `Axes(-5, -1)` gives the same result as `Axes(0, 4)`, exactly. |
| `RuntimeList` | The `local_gauge` pattern: `std::vector<VectorRef<double>> r(lam.begin(), lam.end()); r[connect] = std::cref(lam_inv);`. The result matches the 4-vector fixed overload with `lam_inv` at `connect`, for every `connect` in 0..3. |
| `ValueTypeVectors` | `std::vector<T>` vectors, with `T = value_type` (complex for `TensorC`), match the fixed overloads exactly. On `TensorD` this is the `double` set again, which is still worth running. |
| `RepeatedAxis` | `{v, w}` with `Axes(2, 2)` equals a single call with the element-wise product `v[i] * w[i]` on axis 2, within `kEps`. |
| `EmptyList` | An empty `std::vector<VectorRef<double>>` with `Axes()` leaves the tensor bitwise unchanged. |
| `Errors` | Each of the following throws, and the tensor is still bitwise equal to the original afterwards (the `TensorUnchangedAfterThrow` pattern):<br>• size mismatch `{v0, v1}` with `Axes(0)` → `std::invalid_argument`;<br>• a vector that is too short → `std::invalid_argument`;<br>• axis `5` or `-6` on a rank-5 tensor → `std::out_of_range`. |
| `OldOverloadsUnchanged` | `T.multiply_vector(v, 2)` and `T.multiply_vector(v, 1, w, 0)` still compile and give the same results as before. This guards the overload resolution after the new declarations. |

Compile-time negative checks cannot be gtests. Instead, record them in a comment at the top of the file, as cases checked by hand in Task 4:
- a temporary `{std::vector<double>(3)}` is rejected;
- a mixed list `{d, z}` is rejected.

- [ ] **Step 2: Register the file**

In `tests/tensor/CMakeLists.txt`, add after the `negative_index.cc` line:

```cmake
target_sources(test_tensor PRIVATE multiply_vector.cc)
```

- [ ] **Step 3: Confirm the new tests fail to compile**

```bash
cmake build/tc-gcc-nompi && cmake --build build/tc-gcc-nompi -j 8 2>&1 | grep -m3 error
```

Expected: `no matching function for call to ...multiply_vector(<brace-enclosed initializer list>, ...)`, or `VectorRef` was not declared.

### Task 3: Declarations and implementation

**Files:**
- Create: `include/mptensor/vector_ref.hpp`
- Modify: `include/mptensor/tensor.hpp`
- Modify: `include/mptensor/multiply_vector_impl.hpp`

- [ ] **Step 1: `vector_ref.hpp` and the declarations in `tensor.hpp`**

`vector_ref.hpp` (license header, include guard `_MPTENSOR_VECTOR_REF_HPP_`, `<functional>`, `<vector>`), inside `namespace mptensor`:

```cpp
//! Reference to a vector, for Tensor::multiply_vector with a list of vectors.
template <typename T>
using VectorRef = std::reference_wrapper<const std::vector<T>>;

namespace internal {
//! Element type of the unused multiply_vector overloads of a real tensor.
struct MultiplyVectorUnused {};
}  // namespace internal
```

Include it at the top of `tensor.hpp`, with `<initializer_list>`. In the class, next to `value_type`:

```cpp
  //! \cond
  // value_type for complex tensors; an unused type for real tensors, so that
  // the value_type overloads of multiply_vector do not repeat the double ones.
  using multiply_vector_alt_type =
      std::conditional_t<std::is_same_v<value_type, double>,
                         internal::MultiplyVectorUnused, value_type>;
  //! \endcond
```

After the 4-vector `multiply_vector` declaration:

```cpp
  Tensor<MatrixType> &multiply_vector(std::initializer_list<VectorRef<double>> vecs,
                                      const Axes &axes);
  Tensor<MatrixType> &multiply_vector(const std::vector<VectorRef<double>> &vecs,
                                      const Axes &axes);
  Tensor<MatrixType> &multiply_vector(
      std::initializer_list<VectorRef<multiply_vector_alt_type>> vecs, const Axes &axes);
  Tensor<MatrixType> &multiply_vector(
      const std::vector<VectorRef<multiply_vector_alt_type>> &vecs, const Axes &axes);
```

In the private section:

```cpp
  template <typename D>
  Tensor<MatrixType> &multiply_vector_list(const VectorRef<D> *vecs, size_t n,
                                           const Axes &axes);
```

- [ ] **Step 2: Implementation in `multiply_vector_impl.hpp`**

Append after the moved overloads. Add `<initializer_list>`, `<sstream>` and `<stdexcept>` to its includes.

Put the Doxygen on the first `initializer_list` overload. Use `\overload` on the other three. It must cover:
- the meaning `T_{ijk} := v_j w_i T_{ijk}` for `T.multiply_vector({v, w}, Axes(1, 0))`;
- that the vectors are referenced, not copied;
- that temporaries are rejected;
- the three throws;
- that repeated axes multiply;
- the example of building a list at run time.

```cpp
template <typename MatrixType>
Tensor<MatrixType> &Tensor<MatrixType>::multiply_vector(
    std::initializer_list<VectorRef<double>> vecs, const Axes &axes) {
  return multiply_vector_list(vecs.begin(), vecs.size(), axes);
}
// The std::vector overload and both alt_type overloads forward the same way,
// with vecs.data() for std::vector.

template <typename MatrixType>
template <typename D>
Tensor<MatrixType> &Tensor<MatrixType>::multiply_vector_list(
    const VectorRef<D> *vecs, size_t n, const Axes &axes) {
  if (n != axes.size()) {
    std::ostringstream ss;
    ss << "mptensor: multiply_vector(): " << n << " vectors but " << axes.size()
       << " axes " << axes;
    throw std::invalid_argument(ss.str());
  }
  const internal::UAxes ax = normalize_axes(axes, rank());  // may throw out_of_range
  std::vector<const D *> ptr(n);
  for (size_t k = 0; k < n; ++k) {
    const std::vector<D> &v = vecs[k].get();
    if (v.size() < Dim[ax[k]]) {
      std::ostringstream ss;
      ss << "mptensor: multiply_vector(): vector " << k << " has " << v.size()
         << " elements, fewer than dimension " << Dim[ax[k]] << " of axis "
         << +axes[k];
      throw std::invalid_argument(ss.str());
    }
    ptr[k] = v.data();
  }
  if (n == 0) return *this;

  const size_t local_size = this->local_size();
  prep_local_to_global();
#pragma omp parallel default(shared)
  {
    internal::UIndex idx;
    idx.resize(rank());
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      global_index_fast(i, idx);
      auto factor = ptr[0][idx[ax[0]]];
      for (size_t k = 1; k < n; ++k) factor *= ptr[k][idx[ax[k]]];
      Mat[i] *= factor;
    }
  }
  return *this;
}
```

Notes:
- `Dim` and `global_index_fast` are the names the existing overloads use. Check them against the current code before writing.
- `auto factor` has type `D`. For a complex tensor with `double` vectors, it is a `double` multiplied into a `complex`. That matches today's `vec0[...] * vec1[...]`, so the results stay bitwise equal.
- Add a comment on the alt-type overloads about the explicit-instantiation risk (Review Focus 4).

- [ ] **Step 3: Build and run the tests in all four build directories**

Run this for each of `tc-icx-mpi`, `tc-icx-nompi`, `tc-gcc-mpi` and `tc-gcc-nompi`:

```bash
for d in tc-icx-mpi tc-icx-nompi tc-gcc-mpi tc-gcc-nompi; do
  cmake build/$d >/dev/null && cmake --build build/$d -j 8 2>&1 | grep -c 'warning:'
  (cd build/$d && ctest -j 4 2>&1 | grep 'tests passed')
done
```

Expected: 0 warnings, and every test passes. With MPI, `test_tensor` runs on 1–4 processes, so ScaLAPACK is covered.

- [ ] **Step 4: Commit**

```bash
git add include/mptensor/vector_ref.hpp include/mptensor/tensor.hpp \
        include/mptensor/multiply_vector_impl.hpp \
        tests/tensor/multiply_vector.cc tests/tensor/CMakeLists.txt
git commit -m "Add multiply_vector overloads that take a list of vectors and axes"
```

### Task 4: Compile-time checks and performance

- [ ] **Step 1: Negative compile checks (by hand, not committed)**

In the scratchpad, write a small file that includes `<mptensor/tensor.hpp>`. Confirm each of the following fails to compile with a readable error:
1. `T.multiply_vector({std::vector<double>(n)}, Axes(0));` (a temporary);
2. `Tc.multiply_vector({d, z}, Axes(0, 1));` (mixed `double` and complex vectors);
3. `T.multiply_vector({}, Axes());` (empty braced list, ambiguous, as decided).

Record the outcome in the PR description.

- [ ] **Step 2: Timing against the fixed overloads**

In the scratchpad, write a program that times the following on a rank-5 tensor of about 10⁷ elements, with `-O2` and the Release build of the library:
- the 4-vector fixed overload;
- the list overload with 4 vectors;

Use OMP_NUM_THREADS=1 and 8. Expected: within about 10%. Each element already pays for `global_index_fast`, which costs more than the inner `k` loop.

If the list overload is clearly slower, add specialised loops for `n` = 1–4 inside the helper, then measure again. Report the numbers in the PR either way.

### Task 5: Documentation and PR

- [ ] **Step 1:** Mention the new overload in the issue #19 thread. Ask the user before posting.
- [ ] **Step 2:** Rebuild the Doxygen output if the repository builds docs, and check that the four overloads render.
- [ ] **Step 3:** Push the branch and open a PR against `develop`, only when the user asks. The PR description should list:
  - the decisions table;
  - the negative compile checks;
  - the timing results.

## Out of Scope

- Moving headers into subdirectories (`tensor/`, `detail/`). Header organization, including `tensor_impl.hpp` and `rsvd_impl.hpp`, is deferred.
- Changing or deprecating the existing 1–4 vector overloads. They can forward to the helper later.
- A variadic-template overload.
- Moving to C++20 (`requires`, `std::span`).
- Updating TeNeS (`ftensor` wrapper, `local_gauge.cpp`).
