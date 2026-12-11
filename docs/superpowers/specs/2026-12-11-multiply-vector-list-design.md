# multiply_vector with a list of vectors: short design

Issue: smorita/mptensor#19

## Intent

`Tensor::multiply_vector` has one overload for each number of vectors: 1, 2, 3 and 4. Each overload takes `(vec, axis)` pairs. Two needs are not met:

- **More vectors.** A tensor with more legs cannot have one vector per leg multiplied in one call.
- **Axes chosen at run time.** Some callers pick the axes or vectors at run time. TeNeS's `local_gauge.cpp` is an example: it multiplies λ on every leg, except λ⁻¹ on leg `connect`. These callers have to branch on every case, because the number of arguments is fixed in the source.

Multiplying several vectors in one call is also cheaper than one call per vector. The loop over local elements, and the global index computed for each element, are paid only once.

In TeNeS (develop), every vector passed is a `std::vector<double>`. That includes the vectors multiplied into complex tensors.

## Goals / non-goals

- Goal: an overload taking a list of vectors and a list of axes, with any number of entries, including entries chosen at run time.
- Goal: no copies of the vectors.
- Goal: stay on C++17.
- Goal: existing calls keep compiling and give the same results.
- Non-goal: changing or deprecating the 1–4 vector overloads. They may forward to the new code later.
- Non-goal: per-vector element types within one call.
- Non-goal: updating TeNeS.

## Approaches

### A: variadic template, `T.multiply_vector(v0, ax0, v1, ax1, ...)`

Pros:
- Existing calls are unchanged. One template replaces the four overloads.
- Each vector keeps its own element type.
- Vectors are bound by reference, so there are no copies.
- The count is known at compile time, so the product of factors can be unrolled.

Cons:
- The count is fixed in the source, so axes chosen at run time still need a branch per case.
- Pairing the arguments needs `std::index_sequence` and fold expressions. It also needs `static_assert`s: an even number of arguments, and vectors alternating with integers.
- Errors for wrong arguments are hard to read.
- The overload is hard to document in Doxygen.
- Wrappers such as TeNeS's `ftensor` must be variadic as well.

### B (chosen): a list of vectors and `Axes`, `T.multiply_vector({v0, v1}, Axes(ax0, ax1))`

Pros:
- The count is chosen at run time. For example, a `local_gauge`-style call becomes one call: take the list of λ, replace entry `connect` with λ⁻¹, and pass it.
- Axes are given as `Axes`, as in `transpose` and `contract`. Negative axes work.
- Plain function signatures, clear documentation and clear errors.
- A wrapper forwards it with one function.

Cons:
- One element type per call.
- `vecs.size() == axes.size()` can only be checked at run time.
- There is an inner loop over the vectors for each element. The per-element `global_index_fast` costs more than this loop; Task 4 of the plan measures it.
- A naive `std::vector<std::vector<D>>` copies every vector. This is avoided below.

### Not chosen

- C++20 `requires` (to drop the duplicate overload for real tensors) and `std::span` (for the list). They would need the minimum standard raised from C++17, and that is not worth it for this feature.

## Design

### Holding the vectors

Vectors are held through `std::reference_wrapper<const std::vector<T>>`, exposed as:

```cpp
template <typename T>
using VectorRef = std::reference_wrapper<const std::vector<T>>;
```

- An lvalue converts to it implicitly, so `{lambda[0], lambda[1]}` works without `&`.
- Its constructor from an rvalue is deleted, so a temporary such as `{std::vector<double>(3)}` is a compile error. A dangling reference cannot be created.
- `std::vector<VectorRef<T>>` can be built and changed at run time, for example `r[connect] = std::cref(lambda_inv);`.

The following was checked with g++ in C++17:
- The `initializer_list<VectorRef<double>>` form accepts `{a, b}` without copies: the address of the referenced vector equals `&a`.
- It rejects a temporary.
- The element type cannot be a deduced template parameter. With `template <typename D> f(std::initializer_list<VectorRef<D>>)`, the call `f({a, b})` fails, because implicit conversions are not considered during deduction. So the element type is fixed by the class, not deduced.

### API

```cpp
// in class Tensor<MatrixType>
Tensor &multiply_vector(std::initializer_list<VectorRef<double>> vecs, const Axes &axes);
Tensor &multiply_vector(const std::vector<VectorRef<double>> &vecs, const Axes &axes);
Tensor &multiply_vector(std::initializer_list<VectorRef<multiply_vector_alt_type>> vecs,
                        const Axes &axes);
Tensor &multiply_vector(const std::vector<VectorRef<multiply_vector_alt_type>> &vecs,
                        const Axes &axes);
```

- `vecs[k]` is multiplied along `axes[k]`. For example, `T.multiply_vector({v, w}, Axes(1, 0))` gives `T_{ijk} := v_j w_i T_{ijk}`.
- The `initializer_list` form is for braced lists. The `std::vector` form is for lists built at run time. For a braced list, overload resolution prefers the `initializer_list` form.
- Existing calls such as `multiply_vector(v, 2)` and `multiply_vector(v, 1, w, 0)` are not affected:
  - a `std::vector<double>` converts neither to an `initializer_list` nor to a `std::vector<VectorRef>`;
  - the existing templates cannot deduce from a braced list.

### Two element types without duplicate overloads

`value_type` is `double` for real tensors. In that case the `double` set and a `value_type` set would declare the same functions twice. The second set therefore uses:

```cpp
using multiply_vector_alt_type =
    std::conditional_t<std::is_same_v<value_type, double>,
                       internal::MultiplyVectorUnused, value_type>;
```

- **Real tensors.** The second set takes `VectorRef<MultiplyVectorUnused>`. Nothing ever passes that type, so these overloads are never selected.
- **Complex tensors.** The second set takes `std::complex<double>` vectors.
- This was checked with g++ in C++17:
  - `{d, d}` picks the `double` set on both real and complex tensors;
  - `{z, z}` picks the `value_type` set on complex tensors.
- **Why not `enable_if`.** A template overload with `template <typename U = value_type, enable_if_t<...>>` and a `VectorRef<U>` parameter does not work: `{z, z}` fails to deduce `U`, so the overload is never viable.
- **Instantiation.** The bodies of the unused overloads are never instantiated, because members of a class template are instantiated only when used. An explicit instantiation `template class Tensor<...>` would instantiate them and fail. The repository has none, and the code carries a comment saying so.

### Semantics and errors

| Situation | Behaviour |
|---|---|
| `vecs.size() != axes.size()` | Throws `std::invalid_argument`. |
| `vecs[k].size() < shape()[axes[k]]` | Throws `std::invalid_argument`, in Release builds too. The existing overloads only `assert`. |
| Axis outside `[-rank, rank)` | Throws `std::out_of_range`, through `normalize_axes`, as elsewhere. |
| Repeated axis | Allowed. The factors multiply, as the existing overloads already do. |
| Empty list | No-op. A bare `{}` is ambiguous between the overloads; pass an empty `std::vector<VectorRef<double>>`. |
| Mixed element types in one braced list | Compile error. |

- All checks run before the tensor is touched, so a throw leaves it unchanged.
- No communication happens. As with the existing overloads, each vector must be the same on every rank.

### File layout

| File | Contents |
|---|---|
| `include/mptensor/vector_ref.hpp` (new) | `VectorRef<T>` and `internal::MultiplyVectorUnused`. Included at the top of `tensor.hpp`, because the declarations use them. |
| `include/mptensor/tensor.hpp` | Declarations only: the four overloads, `multiply_vector_alt_type` and the private helper. They must be inside `class Tensor`. |
| `include/mptensor/multiply_vector_impl.hpp` (new) | Every `multiply_vector` definition: the new overloads, the helper, and the existing 1–4 vector overloads moved from `tensor_impl.hpp`. Included at the end of `tensor.hpp`, after `tensor_impl.hpp`. |

- Moving the existing overloads is a separate commit with no behaviour change.
- Both new files go directly under `include/mptensor/`, like the existing headers. Organizing the headers into subdirectories (`tensor/`, `detail/`) is deferred. It would also cover `tensor_impl.hpp` and `rsvd_impl.hpp`.

### Implementation

All four overloads forward `(pointer to first VectorRef, count, axes)` to one private template, `multiply_vector_list<D>`. That template:

1. checks the arguments as in the table above;
2. keeps `const D*` pointers to the vector data;
3. runs the existing OpenMP loop over local elements.

In the loop, the factor is computed as `((v0 * v1) * v2) * ...` and then multiplied into the element. This is the same order as the 2-, 3- and 4-vector overloads, so the results are bitwise equal to theirs.

### Tests (`tests/tensor/multiply_vector.cc`, typed over real/complex)

- Bitwise equal to the 1–4 vector overloads, with axes out of order.
- Five vectors on a rank-5 tensor, equal to five single calls.
- Negative axes.
- A list built at run time, with one entry replaced (the `local_gauge` pattern).
- `value_type` vectors.
- A repeated axis.
- An empty list.
- Each error case, with the tensor unchanged afterwards.
- Existing overload calls are unchanged.
- Compile-time rejection (temporary, mixed types, bare `{}`) is checked by hand, not in the test suite.

## Left to the builder

- Exact Doxygen wording, and where the new declarations sit within `class Tensor`.
- Whether to add dedicated loops for 1–4 vectors inside the helper. Only if the timing in the plan shows the generic loop is clearly slower.
