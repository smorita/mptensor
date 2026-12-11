/*
  mptensor - Parallel Library for Tensor Network Methods

  Copyright 2016 Satoshi Morita

  mptensor is free software: you can redistribute it and/or modify it
  under the terms of the GNU Lesser General Public License as
  published by the Free Software Foundation, either version 3 of the
  License, or (at your option) any later version.

  mptensor is distributed in the hope that it will be useful, but
  WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
  Lesser General Public License for more details.

  You should have received a copy of the GNU Lesser General Public
  License along with mptensor.  If not, see
  <https://www.gnu.org/licenses/>.
*/

/*!
  \file   tensor.hpp
  \author Satoshi Morita
  \date   Jan 14 2015

  \brief  Tensor class
*/

#ifndef _TENSOR_HPP_
#define _TENSOR_HPP_

#include <algorithm>
#include <cassert>
#include <initializer_list>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

#include "mptensor/complex.hpp"
#include "mptensor/index.hpp"
#include "mptensor/matrix/matrix.hpp"
#include "mptensor/vector_ref.hpp"

namespace mptensor {

template <typename MatrixType>
class Tensor;

namespace internal {
//! \ingroup Internal
//! Tag: the shape argument of the constructor is already normalized.
struct normalized_t {
  explicit normalized_t() = default;
};
//! \ingroup Internal
//! Value of normalized_t.
inline constexpr normalized_t normalized{};

// Declared before the Tensor class: Doxygen 1.9.8 otherwise applies the
// class's trailing private access to a later namespace block.
//! \ingroup Internal
//! Body of transpose(): \c axes are already normalized.
template <typename MatrixType>
Tensor<MatrixType> transpose_impl(const Tensor<MatrixType> &a, const UAxes &axes,
                                  size_t urank_new);
//! \ingroup Internal
//! Body of reshape(): \c shape_new is already normalized.
template <typename MatrixType>
Tensor<MatrixType> reshape_impl(const Tensor<MatrixType> &a, const UShape &shape_new);
}  // namespace internal

//! \ingroup TensorConstructor
//! Upper rank given to a Tensor constructor, e.g. <tt>Tensor({2, 3, 4}, UpperRank(1))</tt>.
/*!
  The upper rank is the number of leading axes that form the rows of the
  matrix representation; it is a layout hint and does not change values.
  The constructor is explicit, so a plain integer (or an integer
  communicator, as in the slip <tt>Tensor(shape, comm)</tt>) is never taken
  as an upper rank.
  \throw std::out_of_range if the value is negative.
*/
class UpperRank {
 public:
  template <typename I, typename = std::enable_if_t<internal::is_index_value_v<I>>>
  explicit UpperRank(I n) : value_(internal::checked_index_cast<size_t>(n)) {}
  size_t value() const { return value_; }

 private:
  size_t value_;
};

/* Class definition */
//! Tensor class. The main object of mptensor.
/*!
  Axes and element indices accept negative values, which count from the end
  as in numpy. Out-of-range values throw std::out_of_range, and negative sizes
  in a Shape throw std::invalid_argument, before any communication starts.
  With MPI, collective operations must receive the same arguments on all
  processes; then all processes throw together and may catch and continue.

  \ingroup Tensor
*/
template <typename MatrixType>
class Tensor {
 public:
  using value_type  = typename MatrixType::value_type;  //!< \c double or \c complex
  using matrix_type = MatrixType;                       //!< type of Matrix class
  using comm_type   = typename MatrixType::comm_type;   //!< type of communicator. \c MPI_Comm or \c int.
  using options_type = typename MatrixType::options_type;  //!< matrix-level settings (e.g. the communicator).

  template <typename D>
  using rebind = Tensor<typename MatrixType::template rebind<D>>;  //!< Tensor with scalar type replaced by \c D.

  //! \cond
  // value_type for complex tensors; an unused type for real tensors, so that
  // the value_type overloads of multiply_vector do not repeat the double ones.
  using multiply_vector_alt_type =
      std::conditional_t<std::is_same_v<value_type, double>,
                         internal::MultiplyVectorUnused, value_type>;
  //! \endcond

  //! \ingroup TensorConstructor
  //! \{
  Tensor();
  explicit Tensor(const Shape &shape);
  explicit Tensor(const Shape &shape, UpperRank upper_rank);
  explicit Tensor(const Shape &shape, const options_type &opts);
  explicit Tensor(const Shape &shape, UpperRank upper_rank, const options_type &opts);
  explicit Tensor(const options_type &opts);
  explicit Tensor(const Tensor<lapack::Matrix<value_type>> &t, const options_type &opts);
  //! \cond
  explicit Tensor(const options_type &, const internal::UShape &shape, size_t upper_rank,
         internal::normalized_t);  // internal use: shape is already normalized
  //! \endcond
  [[deprecated("use Tensor(shape, options_type::with_comm(comm))")]]
  explicit Tensor(const comm_type &, const Shape &);
  [[deprecated("use Tensor(shape, UpperRank(upper_rank), options_type::with_comm(comm))")]]
  explicit Tensor(const comm_type &, const Shape &, size_t upper_rank);
  [[deprecated("use Tensor(t, options_type::with_comm(comm))")]]
  explicit Tensor(const comm_type &, const Tensor<lapack::Matrix<value_type>> &);
  [[deprecated("use from_vector<Tensor>(v, options_type::with_comm(comm))")]]
  explicit Tensor(const comm_type &, const std::vector<value_type> &);
  //! \}

  Shape shape() const;
  const internal::UShape &internal_shape() const;  //!< Shape as the internal type.
  size_t rank() const;
  size_t ndim() const;
  size_t local_size() const;
  size_t get_upper_rank() const;
  const internal::UAxes &get_axes_map() const;

  const MatrixType &get_matrix() const;
  MatrixType &get_matrix();

  const options_type &get_matrix_options() const;
  const comm_type &get_comm() const;
  int get_comm_size() const;
  int get_comm_rank() const;

  Index global_index(size_t i) const;
  void global_index_fast(size_t i, internal::UIndex &idx) const;
  void local_position(const internal::UIndex &idx, int &comm_rank,
                      size_t &local_idx) const;

  const value_type &operator[](size_t local_idx) const;
  value_type &operator[](size_t local_idx);

  bool get_value(const Index &idx, value_type &val) const;
  void set_value(const Index &idx, value_type val);

  void print_info(std::ostream &out, const std::string &tag = "") const;
  void print_info_mpi(std::ostream &, const std::string &tag = "") const;

  void save(const std::string &filename) const;
  void load(const std::string &filename);

  Tensor<MatrixType> &transpose(const Axes &axes);

  template <typename D>
  Tensor<MatrixType> &multiply_vector(const std::vector<D> &vec, std::ptrdiff_t n_axes);
  template <typename D0, typename D1>
  Tensor<MatrixType> &multiply_vector(const std::vector<D0> &vec0,
                                      std::ptrdiff_t n_axes0,
                                      const std::vector<D1> &vec1,
                                      std::ptrdiff_t n_axes1);
  template <typename D0, typename D1, typename D2>
  Tensor<MatrixType> &multiply_vector(
      const std::vector<D0> &vec0, std::ptrdiff_t n_axes0, const std::vector<D1> &vec1,
      std::ptrdiff_t n_axes1, const std::vector<D2> &vec2, std::ptrdiff_t n_axes2);
  template <typename D0, typename D1, typename D2, typename D3>
  Tensor<MatrixType> &multiply_vector(
      const std::vector<D0> &vec0, std::ptrdiff_t n_axes0, const std::vector<D1> &vec1,
      std::ptrdiff_t n_axes1, const std::vector<D2> &vec2, std::ptrdiff_t n_axes2,
      const std::vector<D3> &vec3, std::ptrdiff_t n_axes3);
  Tensor<MatrixType> &multiply_vector(std::initializer_list<VectorRef<double>> vecs,
                                      const Axes &axes);
  Tensor<MatrixType> &multiply_vector(const std::vector<VectorRef<double>> &vecs,
                                      const Axes &axes);
  Tensor<MatrixType> &multiply_vector(
      std::initializer_list<VectorRef<multiply_vector_alt_type>> vecs, const Axes &axes);
  Tensor<MatrixType> &multiply_vector(
      const std::vector<VectorRef<multiply_vector_alt_type>> &vecs, const Axes &axes);

  Tensor<MatrixType> &set_slice(const Tensor &a, std::ptrdiff_t n_axes,
                                std::ptrdiff_t i_begin, std::ptrdiff_t i_end);
  Tensor<MatrixType> &set_slice(const Tensor &a, const Index &index_begin,
                                const Index &index_end);

  Tensor<lapack::Matrix<value_type>> gather();
  std::vector<value_type> flatten();

  Tensor<MatrixType> &operator+=(const Tensor &rhs);
  Tensor<MatrixType> &operator-=(const Tensor &rhs);
  Tensor<MatrixType> &operator*=(value_type rhs);
  Tensor<MatrixType> &operator/=(value_type rhs);
  Tensor<MatrixType> &operator=(value_type rhs);

  template <typename UnaryOperation>
  Tensor<MatrixType> &map(UnaryOperation op);

  void prep_global_to_local() const;
  void prep_local_to_global() const;

  void make_l2g_map() const;
  void global_index_l2g_map(size_t lindex, size_t gindex[]) const;
  void global_index_l2g_map_transpose(size_t lindex, const size_t axes_trans[],
                                      size_t index_new[]) const;

  void local_position_fast(size_t g_row, size_t g_col, int &comm_rank,
                           size_t &local_idx) const;

 private:
  MatrixType Mat;  //!< local storage.
  internal::UShape Dim;  //!< Shape of tensor.

  size_t upper_rank;  //!< Upper rank for matrix representation.

  //! Map of axes for lazy evaluation of transpose.
  /*!
    This is the inverse permutation of axes given in transpose(), i.e.
    axes_map[axes[i]]=i. The i-th index of the orignal tensor is moved to the
    (axes_map[i])-th index of the transposed tensor.
  */
  internal::UAxes axes_map;

  void init(const internal::UShape &, size_t upper_rank);
  void init(const internal::UShape &, size_t upper_rank, const internal::UAxes &map);
  void change_configuration(const size_t new_upper_rank,
                            const internal::UAxes &new_axes_map);
  bool local_index(const internal::UIndex &, size_t &i) const;
  Tensor<MatrixType> &transpose_internal(const internal::UAxes &axes);  // axes already normalized
  template <typename D>
  Tensor<MatrixType> &multiply_vector_list(const VectorRef<D> *vecs, size_t n,
                                           const Axes &axes);

  mutable std::vector<size_t> l2g_map_row;
  mutable std::vector<size_t> l2g_map_col;

  void save_ver_0_2(const char *filename) const;
  void load_ver_0_2(const char *filename);
};

/* Creation helpers */
namespace internal {
//! \ingroup Internal
//! Result type of the *_like helpers: \c Tensor<MatrixType>, or its rebind<D>.
template <typename D, typename MatrixType>
struct like {
  using type = typename Tensor<MatrixType>::template rebind<D>;
};
template <typename MatrixType>
struct like<void, MatrixType> {
  using type = Tensor<MatrixType>;
};
//! \ingroup Internal
template <typename D, typename MatrixType>
using like_t = typename like<D, MatrixType>::type;
}  // namespace internal

//! \ingroup TensorConstructor
//! \{
template <typename D = void, typename MatrixType>
internal::like_t<D, MatrixType> zeros_like(const Tensor<MatrixType> &t);
template <typename D = void, typename MatrixType>
internal::like_t<D, MatrixType> zeros_like(const Tensor<MatrixType> &t,
                                           const Shape &shape);
template <typename D = void, typename MatrixType>
internal::like_t<D, MatrixType> ones_like(const Tensor<MatrixType> &t);
template <typename D = void, typename MatrixType>
internal::like_t<D, MatrixType> ones_like(const Tensor<MatrixType> &t,
                                          const Shape &shape);
template <typename D = void, typename MatrixType, typename V>
internal::like_t<D, MatrixType> full_like(const Tensor<MatrixType> &t,
                                          const V &value);
template <typename D = void, typename MatrixType, typename V>
internal::like_t<D, MatrixType> full_like(const Tensor<MatrixType> &t,
                                          const V &value, const Shape &shape);

template <typename TensorType, typename U,
          typename = std::enable_if_t<
              !std::is_same_v<U, typename TensorType::value_type> &&
              std::is_convertible_v<U, typename TensorType::value_type>>>
TensorType from_vector(const std::vector<U> &v,
                       const typename TensorType::options_type &opts = {});
template <typename TensorType>
TensorType from_vector(const std::vector<typename TensorType::value_type> &v,
                       const typename TensorType::options_type &opts = {});
//! \}

/* Operations */
//! \ingroup ShapeChange
//! \{
template <typename MatrixType>
Tensor<MatrixType> transpose(Tensor<MatrixType> a, const Axes &axes);
template <typename MatrixType>
Tensor<MatrixType> transpose(const Tensor<MatrixType> &a, const Axes &axes,
                             size_t urank_new);
template <typename MatrixType>
Tensor<MatrixType> reshape(const Tensor<MatrixType> &a, const Shape &shape_new);
template <typename MatrixType>
Tensor<MatrixType> slice(const Tensor<MatrixType> &a, std::ptrdiff_t n_axes,
                         std::ptrdiff_t i_begin, std::ptrdiff_t i_end);
template <typename MatrixType>
Tensor<MatrixType> slice(const Tensor<MatrixType> &a, const Index &index_begin,
                         const Index &index_end);
template <typename MatrixType>
Tensor<MatrixType> extend(const Tensor<MatrixType> &a, const Shape &shape_new);
//! \}

//! \ingroup LinearAlgebra
//! \{
template <typename MatrixType>
typename MatrixType::value_type trace(const Tensor<MatrixType> &a);
template <typename MatrixType>
typename MatrixType::value_type trace(const Tensor<MatrixType> &a, const Axes &axes_1, const Axes &axes_2);
template <typename MatrixType>
typename MatrixType::value_type trace(const Tensor<MatrixType> &a, const Tensor<MatrixType> &b,
                                      const Axes &axes_a, const Axes &axes_b);
template <typename MatrixType>
Tensor<MatrixType> contract(const Tensor<MatrixType> &a, const Axes &axes_1,
                            const Axes &axes_2);
template <typename MatrixType>
Tensor<MatrixType> tensordot(const Tensor<MatrixType> &a,
                             const Tensor<MatrixType> &b, const Axes &axes_a,
                             const Axes &axes_b);
template <typename MatrixType>
Tensor<MatrixType> kron(const Tensor<MatrixType> &a,
                        const Tensor<MatrixType> &b);
//! \}

//! \ingroup Decomposition
//! \{
template <typename MatrixType>
int svd(const Tensor<MatrixType> &a, std::vector<double> &s);
template <typename MatrixType>
int svd(const Tensor<MatrixType> &a, Tensor<MatrixType> &u,
        std::vector<double> &s, Tensor<MatrixType> &vt);
template <typename MatrixType>
int svd(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
        std::vector<double> &s);
template <typename MatrixType>
int svd(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
        Tensor<MatrixType> &u, std::vector<double> &s, Tensor<MatrixType> &vt);

template <typename MatrixType>
int psvd(const Tensor<MatrixType> &a, std::vector<double> &s,
         const size_t target_rank);
template <typename MatrixType>
int psvd(const Tensor<MatrixType> &a, Tensor<MatrixType> &u,
         std::vector<double> &s, Tensor<MatrixType> &vt,
         const size_t target_rank);
template <typename MatrixType>
int psvd(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
         std::vector<double> &s, const size_t target_rank);
template <typename MatrixType>
int psvd(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
         Tensor<MatrixType> &u, std::vector<double> &s, Tensor<MatrixType> &vt,
         const size_t target_rank);

template <typename MatrixType>
int qr(const Tensor<MatrixType> &a, Tensor<MatrixType> &q, Tensor<MatrixType> &r);
template <typename MatrixType>
int qr(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
       Tensor<MatrixType> &q, Tensor<MatrixType> &r);

template <typename MatrixType>
int eigh(const Tensor<MatrixType> &a, std::vector<double> &eigval,
         Tensor<MatrixType> &eigvec);
template <typename MatrixType>
int eigh(const Tensor<MatrixType> &a, std::vector<double> &eigval);
template <typename MatrixType>
int eigh(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
         std::vector<double> &eigval, Tensor<MatrixType> &eigvec);
template <typename MatrixType>
int eigh(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
         std::vector<double> &eigval);
template <typename MatrixType>
int eigh(const Tensor<MatrixType> &a, const Axes &axes_row_a,
         const Axes &axes_col_a, const Tensor<MatrixType> &b,
         const Axes &axes_row_b, const Axes &axes_col_b,
         std::vector<double> &eigval, Tensor<MatrixType> &eigvec);


template <typename MatrixType>
int eig(const Tensor<MatrixType> &a, std::vector<complex> &eigval,
        typename Tensor<MatrixType>::template rebind<complex> &eigvec);
template <typename MatrixType>
int eig(const Tensor<MatrixType> &a, std::vector<complex> &eigval);
template <typename MatrixType>
int eig(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
        std::vector<complex> &eigval,
        typename Tensor<MatrixType>::template rebind<complex> &eigvec);
template <typename MatrixType>
int eig(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
        std::vector<complex> &eigval);
//! \}

//! \ingroup LinearEq
//! \{
template <typename MatrixType>
int solve(const Tensor<MatrixType> &a,
          const std::vector<typename MatrixType::value_type> &b,
          std::vector<typename MatrixType::value_type> &x);
template <typename MatrixType>
int solve(const Tensor<MatrixType> &a, const Tensor<MatrixType> &b,
          Tensor<MatrixType> &x);
template <typename MatrixType>
int solve(const Tensor<MatrixType> &a, const Tensor<MatrixType> &b,
          Tensor<MatrixType> &x, const Axes &axes_row_a, const Axes &axes_col_a,
          const Axes &axes_row_b, const Axes &axes_col_b);
//! \}

//! \ingroup Arithmetic
//! \{
template <typename MatrixType>
Tensor<MatrixType> operator+(Tensor<MatrixType> rhs);
template <typename MatrixType>
Tensor<MatrixType> operator-(Tensor<MatrixType> rhs);
template <typename MatrixType>
Tensor<MatrixType> operator+(Tensor<MatrixType> lhs,
                             const Tensor<MatrixType> &rhs);
template <typename MatrixType>
Tensor<MatrixType> operator-(Tensor<MatrixType> lhs,
                             const Tensor<MatrixType> &rhs);
template <typename MatrixType, typename D>
Tensor<MatrixType> operator*(Tensor<MatrixType> lhs, D rhs);
template <typename MatrixType, typename D>
Tensor<MatrixType> operator/(Tensor<MatrixType> lhs, D rhs);
template <typename MatrixType, typename D>
Tensor<MatrixType> operator*(D lhs, Tensor<MatrixType> rhs);
//! \}

//! \ingroup Misc
//! \{
template <typename MatrixType>
Tensor<MatrixType> sqrt(
    Tensor<MatrixType> t);  //!< Take square-root of each element.
template <typename MatrixType>
Tensor<MatrixType> conj(
    Tensor<MatrixType> t);  //!< Take conjugate of each element.

template <typename MatrixType>
double max(const Tensor<MatrixType> &t);
template <typename MatrixType>
double min(const Tensor<MatrixType> &t);
template <typename MatrixType>
double max_abs(const Tensor<MatrixType> &t);
template <typename MatrixType>
double min_abs(const Tensor<MatrixType> &t);
//! \}

//! \ingroup Output
//! \{
template <typename MatrixType>
std::ostream &operator<<(std::ostream &out, const Tensor<MatrixType> &t);
//! \}

}  // namespace mptensor

#include "mptensor/tensor_impl.hpp"
#include "mptensor/multiply_vector_impl.hpp"

#endif  // _TENSOR_HPP_
