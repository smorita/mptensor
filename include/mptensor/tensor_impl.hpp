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
  \file   tensor_impl.hpp
  \author Satoshi Morita
  \date   Jan 14 2015

  \brief  Implementation of tensor class
*/

#ifndef _TENSOR_IMPL_HPP_
#define _TENSOR_IMPL_HPP_

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "mptensor/complex.hpp"
#include "mptensor/index.hpp"
#include "mptensor/matrix/matrix.hpp"
#include "mptensor/tensor.hpp"

namespace mptensor {

/* Utilities */
bool is_no_transpose(const internal::UAxes& axes, const internal::UAxes& axes_map, size_t rank);
namespace debug {
bool check_total_size(const internal::UShape& s1, const internal::UShape& s2);
bool check_extend(const internal::UShape& s_old, const internal::UShape& s_new);
bool check_transpose_axes(const internal::UAxes& axes, size_t rank);
bool check_svd_axes(const internal::UAxes& axes_row, const internal::UAxes& axes_col, size_t rank);
bool check_trace_axes(const internal::UAxes& axes_1, const internal::UAxes& axes_2, size_t rank);
bool check_trace_axes(const internal::UAxes& axes_a, const internal::UAxes& axes_b,
                      const internal::UShape& shape_a, const internal::UShape& shape_b);
bool check_contract_axes(const internal::UAxes& axes_1, const internal::UAxes& axes_2, size_t rank);
bool check_square(const internal::UShape& shape, size_t urank);
}  // namespace debug

/* ---------- constructors ---------- */

//! Default constructor: an empty tensor with default matrix options.
/*!
  \note Communicator is set to MPI_COMM_WORLD or MPI_COMM_SELF depending on
  Matrix class.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor() : Mat(), upper_rank(0), axes_map(){};

//! Constructor of tensor.
/*!
  \param[in] shape Shape of tensor, e.g. <tt>{2, 3}</tt>.
  \note Default matrix options. Upper rank is set to \c rank/2.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const Shape &shape)
    : Tensor(shape, UpperRank(shape.size() / 2), options_type()){};

//! Constructor of tensor.
/*!
  \param[in] shape Shape of tensor.
  \param[in] upper_rank Upper rank for matrix representation, e.g. <tt>UpperRank(1)</tt>.
  \note Default matrix options.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const Shape &shape, UpperRank upper_rank)
    : Tensor(shape, upper_rank, options_type()){};

//! Constructor of tensor.
/*!
  \param[in] shape Shape of tensor.
  \param[in] opts Matrix options, e.g. <tt>T.get_matrix_options()</tt>.
  \note Upper rank is set to \c rank/2.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const Shape &shape, const options_type &opts)
    : Tensor(shape, UpperRank(shape.size() / 2), opts){};

//! Constructor of tensor.
/*!
  \param[in] shape Shape of tensor.
  \param[in] upper_rank Upper rank for matrix representation, e.g. <tt>UpperRank(1)</tt>.
  \param[in] opts Matrix options, e.g. <tt>T.get_matrix_options()</tt>.
  \throw std::invalid_argument if a size is negative or
  <tt>upper_rank > shape.size()</tt>.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const Shape &shape, UpperRank upper_rank,
                           const options_type &opts)
    : Mat(opts) {
  if (upper_rank.value() > shape.size()) {
    std::ostringstream ss;
    ss << "mptensor: upper_rank " << upper_rank.value()
       << " is larger than the rank " << shape.size() << " of shape " << shape;
    throw std::invalid_argument(ss.str());
  }
  init(to_internal_shape(shape), upper_rank.value());
};

//! Constructor of an empty tensor.
/*!
  \param[in] opts Matrix options.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const options_type &opts)
    : Mat(opts), upper_rank(0), axes_map(){};

//! \cond
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const options_type &opts, const internal::UShape &shape,
                           const size_t upper_rank, internal::normalized_t)
    : Mat(opts) {
  init(shape, upper_rank);
};
//! \endcond

//! Constructor of tensor from non-distributed tensor.
/*!
  \param[in] t Non-distributed tensor. Shape and upper rank are taken from it.
  \param[in] opts Matrix options.
  \attention It is assumed that all processes have the same data.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const Tensor<lapack::Matrix<value_type>> &t,
                           const options_type &opts)
    : Mat(opts) {
  init(t.internal_shape(), t.get_upper_rank());
  const size_t n = Mat.local_size();
  size_t idx;
  int dummy;
  internal::UIndex g;
  g.resize(Dim.size());
  for (size_t i = 0; i < n; ++i) {
    global_index_fast(i, g);
    t.local_position(g, dummy, idx);
    Mat[i] = t[idx];
  }
};

//! Constructor of tensor.
/*!
  \param[in] comm Communicator.
  \param[in] shape Shape of tensor.
  \deprecated Use <tt>Tensor(shape, options_type::with_comm(comm))</tt>.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const comm_type &comm, const Shape &shape)
    : Tensor(shape, options_type::with_comm(comm)){};

//! Constructor of tensor.
/*!
  \param[in] comm Communicator.
  \param[in] shape Shape of tensor.
  \param[in] upper_rank Upper rank for matrix representation.
  \deprecated Use <tt>Tensor(shape, UpperRank(upper_rank), options_type::with_comm(comm))</tt>.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const comm_type &comm, const Shape &shape,
                           const size_t upper_rank)
    : Tensor(shape, UpperRank(upper_rank), options_type::with_comm(comm)){};

//! Constructor of tensor from non-distributed tensor.
/*!
  \param[in] comm Communicator.
  \param[in] t Non-distributed tensor.
  \attention It is assumed that all processes have the same data.
  \deprecated Use <tt>Tensor(t, options_type::with_comm(comm))</tt>.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const comm_type &comm,
                           const Tensor<lapack::Matrix<value_type>> &t)
    : Tensor(t, options_type::with_comm(comm)){};

//! Constructor of tensor from non-distributed vector.
/*!
  \param[in] comm Communicator.
  \param[in] v Non-distributed vector.
  \attention It is assumed that all processes have the same data.
  \deprecated Use <tt>from_vector<Tensor>(v, options_type::with_comm(comm))</tt>.
*/
template <typename MatrixType>
Tensor<MatrixType>::Tensor(const comm_type &comm, const std::vector<value_type> &v)
    : Tensor(from_vector<Tensor>(v, options_type::with_comm(comm))){};

/* ---------- inline member functions ---------- */

//! Shape of tensor.
template <typename MatrixType>
inline Shape Tensor<MatrixType>::shape() const {
  return to_public(Dim);
}

//! Shape of tensor as the internal type.
template <typename MatrixType>
inline const internal::UShape &Tensor<MatrixType>::internal_shape() const {
  return Dim;
};

//! Rank of tensor.
template <typename MatrixType>
inline size_t Tensor<MatrixType>::rank() const {
  return Dim.size();
};

//! Rank of tensor.
/*!
  \note Same as rank(). This function is for numpy compatibility with numpy.
 */
template <typename MatrixType>
inline size_t Tensor<MatrixType>::ndim() const {
  return Dim.size();
};

//! Size of local storage.
template <typename MatrixType>
inline size_t Tensor<MatrixType>::local_size() const {
  return Mat.local_size();
};

//! Upper rank for matrix representation
template <typename MatrixType>
inline size_t Tensor<MatrixType>::get_upper_rank() const {
  return upper_rank;
};

//! Map of axes for lazy evaluation of transpose
/*!
  `axes_map` stores an index mapping from a before-transposed tensor to an after-transposed tensor.

  Let `V` a 3-leg tensor with `shape=[10, 20, 30]` and `axes_map=[0, 1, 2]`.
  When we transpose `V` as `T = V.transpose(Axes(1, 2, 0));`, `T` has `shape=[20, 30, 10]` and `axes_map=[2, 0, 1]`. Thus, `axes_map` satisfies `axes_map[iV] = iT`.
*/
template <typename MatrixType>
inline const internal::UAxes &Tensor<MatrixType>::get_axes_map() const {
  return axes_map;
};

//! distributed Matrix
template <typename MatrixType>
inline const MatrixType &Tensor<MatrixType>::get_matrix() const {
  return Mat;
};

//! distributed Matrix
template <typename MatrixType>
inline MatrixType &Tensor<MatrixType>::get_matrix() {
  return Mat;
};

//! Communicator
template <typename MatrixType>
inline const typename Tensor<MatrixType>::comm_type &
Tensor<MatrixType>::get_comm() const {
  return Mat.get_comm();
};

//! Matrix options, e.g. to create another tensor on the same communicator.
template <typename MatrixType>
inline const typename Tensor<MatrixType>::options_type &
Tensor<MatrixType>::get_matrix_options() const {
  return Mat.get_options();
};

//! Size of communicator
template <typename MatrixType>
inline int Tensor<MatrixType>::get_comm_size() const {
  return Mat.get_comm_size();
};

//! Rank of process
template <typename MatrixType>
inline int Tensor<MatrixType>::get_comm_rank() const {
  return Mat.get_comm_rank();
};

//! Const array subscript operator
/*!
  \attention This function does not check validity of local index.
 */
template <typename MatrixType>
inline const typename MatrixType::value_type &Tensor<MatrixType>::operator[](size_t local_idx) const {
  return Mat[local_idx];
}

//! Array subscript operator
/*!
  \attention This function does not check validity of local index.
 */
template <typename MatrixType>
inline typename MatrixType::value_type &Tensor<MatrixType>::operator[](size_t local_idx) {
  return Mat[local_idx];
}

//! Preprocess for fast conversion from global index to local one.
template <typename MatrixType>
inline void Tensor<MatrixType>::prep_global_to_local() const {
  Mat.prep_global_to_local();
};

//! Preprocess for fast conversion from local index to global one.
template <typename MatrixType>
inline void Tensor<MatrixType>::prep_local_to_global() const {
  Mat.prep_local_to_global();
};

//! Preprocess for fast conversion from local index to global one.
template <typename MatrixType>
inline void Tensor<MatrixType>::make_l2g_map() const {
  const size_t rank = Dim.size();
  const size_t rank0 = upper_rank;
  const size_t rank1 = rank - rank0;  // lower_rank
  const size_t l_row = Mat.local_row_size();
  const size_t l_col = Mat.local_col_size();
  // When rank0 (== upper_rank) or rank1 (== lower_rank) is zero, the
  // corresponding range is empty; taking the base address of an empty range
  // (&axes_map[rank0] one past the end, or &l2g_map_row[0] on an empty vector)
  // is undefined behavior and aborts under _GLIBCXX_ASSERTIONS. Guard with a
  // null pointer that is never dereferenced (the matching loops are skipped).
  const size_t *axes_map0 = rank0 > 0 ? &(axes_map[0]) : nullptr;
  const size_t *axes_map1 = rank1 > 0 ? &(axes_map[rank0]) : nullptr;

  l2g_map_row.resize(l_row * rank0);
  l2g_map_col.resize(l_col * rank1);

#pragma omp parallel default(shared)
  {
    // Type int instead of size_t is used because of std::div()
    std::vector<int> dim0(rank0);
    std::vector<int> dim1(rank1);
    for (size_t i = 0; i < rank0; ++i) dim0[i] = int(Dim[axes_map0[i]]);
    for (size_t i = 0; i < rank1; ++i) dim1[i] = int(Dim[axes_map1[i]]);

    int g_row, g_col;  // global matrix row- and column-index
    std::div_t divresult;
    size_t *map;
    if (rank0 > 0) {
#pragma omp for
      for (size_t k = 0; k < l_row; ++k) {
        map = &(l2g_map_row[k * rank0]);
        g_row = int(Mat.global_row_index(k));
        for (size_t i = 0; i < rank0; ++i) {
          divresult = std::div(g_row, dim0[i]);
          map[i] = divresult.rem;
          g_row = divresult.quot;
        }
      }
    }
    if (rank1 > 0) {
#pragma omp for
      for (size_t k = 0; k < l_col; ++k) {
        map = &(l2g_map_col[k * rank1]);
        g_col = int(Mat.global_col_index(k));
        for (size_t i = 0; i < rank1; ++i) {
          divresult = std::div(g_col, dim1[i]);
          map[i] = divresult.rem;
          g_col = divresult.quot;
        }
      }
    }
  }

  return;
};

//! Convert local index to global index using l2g_map.
/*!
  \param[in] lindex Local index
  \param[out] gindex Global index.

  \warning The size of gindex should be larger than the rank of tensor.
*/
template <typename MatrixType>
inline void Tensor<MatrixType>::global_index_l2g_map(size_t lindex,
                                                    size_t gindex[]) const {
  const size_t rank = Dim.size();
  const size_t rank0 = upper_rank;
  const size_t rank1 = rank - rank0;  // lower_rank
  const size_t lindex_row = Mat.local_row_index(lindex);
  const size_t lindex_col = Mat.local_col_index(lindex);
  // Guard against empty upper/lower ranges (see make_l2g_map): a null base
  // pointer is safe because the matching loop below is then empty.
  const size_t *map_row = rank0 > 0 ? &(l2g_map_row[lindex_row * rank0]) : nullptr;
  const size_t *map_col = rank1 > 0 ? &(l2g_map_col[lindex_col * rank1]) : nullptr;
  const size_t *axes_map0 = rank0 > 0 ? &(axes_map[0]) : nullptr;
  const size_t *axes_map1 = rank1 > 0 ? &(axes_map[rank0]) : nullptr;
  for (size_t i = 0; i < rank0; ++i) {
    gindex[axes_map0[i]] = map_row[i];
  }
  for (size_t i = 0; i < rank1; ++i) {
    gindex[axes_map1[i]] = map_col[i];
  }
  return;
};

//! Convert local index to global index of transposed tensor using l2g_map.
/*!
  \param[in] lindex Local index.
  \param[in] axes_trans axes mapping (see below).
  \param[out] index_new Global index of transposed tensor.

  \code axes_trans[i] = axes_inv[axes_map[i]] \endcode
  Here axes_inv is inverse of axes in transpose().

  \warning The size of axes_trans and index_new should be larger than the rank
  of tensor.
*/
template <typename MatrixType>
inline void Tensor<MatrixType>::global_index_l2g_map_transpose(
    size_t lindex, const size_t axes_trans[], size_t index_new[]) const {
  const size_t rank = Dim.size();
  const size_t rank0 = upper_rank;
  const size_t rank1 = rank - rank0;  // lower_rank
  const size_t lindex_row = Mat.local_row_index(lindex);
  const size_t lindex_col = Mat.local_col_index(lindex);
  // Guard against empty upper/lower ranges (see make_l2g_map): a null base
  // pointer is safe because the matching loop below is then empty.
  const size_t *map_row = rank0 > 0 ? &(l2g_map_row[lindex_row * rank0]) : nullptr;
  const size_t *map_col = rank1 > 0 ? &(l2g_map_col[lindex_col * rank1]) : nullptr;
  // const size_t* axes_map0 = &(axes_map[0]);
  // const size_t* axes_map1 = &(axes_map[rank0]);
  for (size_t i = 0; i < rank0; ++i) {
    index_new[axes_trans[i]] = map_row[i];
    // index_new[axes_inv[axes_map0[i]]] = map_row[i];
  }
  for (size_t i = 0; i < rank1; ++i) {
    index_new[axes_trans[i + rank0]] = map_col[i];
    // index_new[axes_inv[axes_map1[i]]] = map_col[i];
  }
  return;
};

template <typename MatrixType>
inline void Tensor<MatrixType>::local_position_fast(size_t g_row, size_t g_col,
                                                   int &comm_rank,
                                                   size_t &local_idx) const {
  Mat.local_position(g_row, g_col, comm_rank, local_idx);
}

/* ---------- member functions ---------- */

//! Initialization.
/*!
  \param shape Shape of tensor.
  \param urank Upper rank for matrix representation.
*/
template <typename MatrixType>
inline void Tensor<MatrixType>::init(const internal::UShape &shape, size_t urank) {
  init(shape, urank, internal::identity_axes(shape.size()));
}

//! Initialization.
/*!
  \param shape Shape of tensor.
  \param urank Upper rank for matrix representation.
  \param map Axes mapping.
*/
template <typename MatrixType>
void Tensor<MatrixType>::init(const internal::UShape &shape, size_t urank,
                             const internal::UAxes &map) {
  Dim = shape;
  axes_map = map;
  const size_t rank = Dim.size();
  assert(urank <= rank);
  upper_rank = urank;

  size_t n_row = 1;
  size_t n_col = 1;
  for (size_t i = 0; i < upper_rank; ++i) n_row *= shape[map[i]];
  for (size_t i = upper_rank; i < rank; ++i) n_col *= shape[map[i]];
  Mat.init(n_row, n_col);
}

//! Output information of tensor.
/*!
  Every process outputs information to output stream.

  \param out Output stream.
  \param tag (optional) A tag which is inserted at the head of the line.
*/
template <typename MatrixType>
void Tensor<MatrixType>::print_info(std::ostream &out,
                                   const std::string &tag) const {
  if (tag.size() > 0) {
    out << tag << ":\t";
  }
  out << "Tensor: shape= " << Dim << " upper_rank= " << upper_rank
      << " axes_map= " << axes_map << "\t";
  Mat.print_info(out);
};

//! Output information of tensor.
/*!
  All processes output information of a tensor one by one.
  \note Since this function uses MPI_Barrier, all the processes should call this
  function at the same time. \param out Output stream. \param tag (optional) A
  tag which is inserted at the head of each line.
*/
template <typename MatrixType>
void Tensor<MatrixType>::print_info_mpi(std::ostream &out,
                                       const std::string &tag) const {
  const int mpisize = get_comm_size();
  const int mpirank = get_comm_rank();
  Mat.barrier();
  for (int i = 0; i < mpisize; ++i) {
    if (i == mpirank) {
      if (tag.size() > 0) {
        out << tag << ":\t";
      }
      out << "mpirank: " << mpirank << "\t";
      print_info(out, "");
    }
    Mat.barrier();
  }
}

//! Convert global index to local index.
/*!
  If the calling process does not have the element, lindex is not changed.

  \param[in] gindex Global index.
  \param[out] lindex Local index.

  \return True if my process has the element specified by the global index.
*/
template <typename MatrixType>
bool Tensor<MatrixType>::local_index(const internal::UIndex &gindex, size_t &lindex) const {
  const size_t rank = gindex.size();
  assert(rank == Dim.size());
  assert(rank > 0);
  size_t g_row(0), g_col(0);
  size_t d_row(1), d_col(1);
  for (size_t i = 0; i < upper_rank; ++i) {
    size_t j = axes_map[i];
    g_row += gindex[j] * d_row;
    d_row *= Dim[j];
  }
  for (size_t i = upper_rank; i < rank; ++i) {
    size_t j = axes_map[i];
    g_col += gindex[j] * d_col;
    d_col *= Dim[j];
  }
  return Mat.local_index(g_row, g_col, lindex);
};

//! Convert local index to global index
/*!
  \param[in] lindex Local index
  \return Global index
*/
template <typename MatrixType>
Index Tensor<MatrixType>::global_index(size_t lindex) const {
  internal::UIndex gindex;
  gindex.resize(Dim.size());
  global_index_fast(lindex, gindex);
  return to_public(gindex);
};

//! Convert local index to global index fast.
/*!
  \param[in] lindex Local index
  \param[out] gindex Global index.

  \warning The size of gindex should be larger than the rank of tensor.
*/
template <typename MatrixType>
void Tensor<MatrixType>::global_index_fast(size_t lindex, internal::UIndex &gindex) const {
  const size_t rank = Dim.size();
  size_t g_row, g_col;
  Mat.global_index(lindex, g_row, g_col);
  std::div_t divresult;
  for (size_t i = 0; i < upper_rank; ++i) {
    size_t j = axes_map[i];
    divresult = std::div(int(g_row), int(Dim[j]));
    gindex[j] = divresult.rem;
    g_row = divresult.quot;
  }
  for (size_t i = upper_rank; i < rank; ++i) {
    size_t j = axes_map[i];
    divresult = std::div(int(g_col), int(Dim[j]));
    gindex[j] = divresult.rem;
    g_col = divresult.quot;
  }
  return;
};

//! Get an element.
/*!
  \param[in] idx Global index.
  \param[out] val Value of the element.
  \return True if my process has the element specified by the global index.
*/
template <typename MatrixType>
bool Tensor<MatrixType>::get_value(const Index &idx, value_type &val) const {
  size_t li;
  if (local_index(normalize_index(idx, Dim), li)) {
    val = Mat[li];
    return true;
  } else {
    return false;
  }
}

//! Set an element.
/*!
  If my process does not have the element, this function does nothing.

  \param[in] idx Global index.
  \param[in] val Value of the element.
*/
template <typename MatrixType>
void Tensor<MatrixType>::set_value(const Index &idx, value_type val) {
  size_t li;
  if (local_index(normalize_index(idx, Dim), li)) {
    Mat[li] = val;
  }
}

//! Calculate rank which has the given global index and its local index.
/*!
  \param[in] index Global index.
  \param[out] comm_rank Rank which has the element at the global index.
  \param[out] local_idx Local index in comm_rank.
*/
template <typename MatrixType>
void Tensor<MatrixType>::local_position(const internal::UIndex &index, int &comm_rank,
                                       size_t &local_idx) const {
  const size_t rank = Dim.size();
  size_t g_row(0), g_col(0);
  size_t d_row(1), d_col(1);
  for (size_t i = 0; i < upper_rank; ++i) {
    size_t j = axes_map[i];
    g_row += index[j] * d_row;
    d_row *= Dim[j];
  }
  for (size_t i = upper_rank; i < rank; ++i) {
    size_t j = axes_map[i];
    g_col += index[j] * d_col;
    d_col *= Dim[j];
  }
  Mat.local_position(g_row, g_col, comm_rank, local_idx);
  return;
}

//! Change the upper rank and the axes map.
/*!
  \param[in] new_upper_rank New upper rank.
  \param[in] new_axes_map New axes map.

  \note This function may cause communications.
*/
template <typename MatrixType>
void Tensor<MatrixType>::change_configuration(const size_t new_upper_rank,
                                             const internal::UAxes &new_axes_map) {
  if ((upper_rank == new_upper_rank) && (axes_map == new_axes_map)) return;

  Tensor<MatrixType> T_old(*this);

  const size_t rank = this->rank();
  internal::UShape dim;
  internal::UAxes axes;
  dim.resize(rank);
  axes.resize(rank);
  for (size_t i = 0; i < rank; ++i) {
    dim[i] = Dim[new_axes_map[i]];
    axes[new_axes_map[i]] = i;
  }
  init(dim, new_upper_rank);
  transpose_internal(axes);

  /* create lists of local position and destination rank */
  const size_t local_size = T_old.local_size();
  std::vector<int> dest_mpirank(local_size);
  std::vector<size_t> local_position(local_size);

  T_old.prep_local_to_global();
  this->prep_global_to_local();

#pragma omp parallel default(shared)
  {
    internal::UIndex index;
    index.resize(rank);

#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      T_old.global_index_fast(i, index);

      int dest;
      size_t pos;
      this->local_position(index, dest, pos);

      local_position[i] = pos;
      dest_mpirank[i] = dest;
    }
  }

  /* exchange data */
  replace_matrix_data(T_old.get_matrix(), dest_mpirank, local_position, Mat);

  return;
}

//! Transposition of tensor with lazy evaluation
/*!
  When \c axes=[1,2,0], \f$ T_{ijk} \f$ is transformed into \f$ T_{jki} \f$.
  \param[in] axes Order of axes.
*/
template <typename MatrixType>
Tensor<MatrixType> &Tensor<MatrixType>::transpose(const Axes &axes) {
  return transpose_internal(normalize_axes(axes, Dim.size()));
}

//! \cond
template <typename MatrixType>
Tensor<MatrixType> &Tensor<MatrixType>::transpose_internal(
    const internal::UAxes &axes) {
  const size_t rank = Dim.size();
  assert(debug::check_transpose_axes(axes, rank));

  internal::UShape dim_now = Dim;
  internal::UAxes map_now = axes_map;
  internal::UAxes axes_inv;
  axes_inv.resize(rank);
  for (size_t i = 0; i < rank; ++i) {
    axes_inv[axes[i]] = i;
  }
  for (size_t i = 0; i < rank; ++i) {
    Dim[i] = dim_now[axes[i]];
    axes_map[i] = axes_inv[map_now[i]];
  }
  return (*this);
}
//! \endcond

//! Element-wise vector multiplication.
/*!
  For example, \c T.multiply_vector(v,1) is equivalent to
  \f$
  T_{ijk} := v_j T_{ijk}.
  \f$
  \param vec Vector
  \param n_axes Axes to multiply the vector
  \attention The size of \c vec should be larger than the bond dimension of \c
  n_axes.
*/
template <typename MatrixType>
template <typename D>
Tensor<MatrixType> &Tensor<MatrixType>::multiply_vector(const std::vector<D> &vec,
                                                      std::ptrdiff_t n_axes) {
  const size_t ax = normalize_axis(n_axes, rank());
  assert(Dim[ax] <= vec.size());
  const size_t local_size = this->local_size();
  prep_local_to_global();
#pragma omp parallel default(shared)
  {
    internal::UIndex idx;
    idx.resize(rank());
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      global_index_fast(i, idx);
      Mat[i] *= vec[idx[ax]];
    }
  }
  return (*this);
};

//! Element-wise vector multiplication.
/*!
  For example, \c T.multiply_vector(v,1,w,0) is equivalent to
  \f$
  T_{ijk} := v_j w_i T_{ijk}.
  \f$
  \param vec0 Vector
  \param n_axes0 Axes to multiply the vector \c vec0.
  \param vec1 Vector
  \param n_axes1 Axes to multiply the vector \c vec1.
  \attention The size of \c vecX should be larger than the bond dimension of \c
  n_axesX.
*/
template <typename MatrixType>
template <typename D0, typename D1>
Tensor<MatrixType> &Tensor<MatrixType>::multiply_vector(
    const std::vector<D0> &vec0, std::ptrdiff_t n_axes0, const std::vector<D1> &vec1,
    std::ptrdiff_t n_axes1) {
  const size_t ax0 = normalize_axis(n_axes0, rank());
  const size_t ax1 = normalize_axis(n_axes1, rank());
  assert(Dim[ax0] <= vec0.size());
  assert(Dim[ax1] <= vec1.size());
  const size_t local_size = this->local_size();
  prep_local_to_global();
#pragma omp parallel default(shared)
  {
    internal::UIndex idx;
    idx.resize(rank());
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      global_index_fast(i, idx);
      Mat[i] *= vec0[idx[ax0]] * vec1[idx[ax1]];
    }
  }
  return (*this);
};

//! Element-wise vector multiplication.
/*!
  For example, \c T.multiply_vector(v,1,w,0,x,2) is equivalent to
  \f$
  T_{ijkl} := v_j w_i x_k T_{ijkl}.
  \f$
  \param vec0 Vector
  \param n_axes0 Axes to multiply the vector \c vec0.
  \param vec1 Vector
  \param n_axes1 Axes to multiply the vector \c vec1.
  \param vec2 Vector
  \param n_axes2 Axes to multiply the vector \c vec2.
  \attention The size of \c vecX should be larger than the bond dimension of \c
  n_axesX.
*/
template <typename MatrixType>
template <typename D0, typename D1, typename D2>
Tensor<MatrixType> &Tensor<MatrixType>::multiply_vector(
    const std::vector<D0> &vec0, std::ptrdiff_t n_axes0, const std::vector<D1> &vec1,
    std::ptrdiff_t n_axes1, const std::vector<D2> &vec2, std::ptrdiff_t n_axes2) {
  const size_t ax0 = normalize_axis(n_axes0, rank());
  const size_t ax1 = normalize_axis(n_axes1, rank());
  const size_t ax2 = normalize_axis(n_axes2, rank());
  assert(Dim[ax0] <= vec0.size());
  assert(Dim[ax1] <= vec1.size());
  assert(Dim[ax2] <= vec2.size());
  const size_t local_size = this->local_size();
  prep_local_to_global();
#pragma omp parallel default(shared)
  {
    internal::UIndex idx;
    idx.resize(rank());
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      global_index_fast(i, idx);
      Mat[i] *= vec0[idx[ax0]] * vec1[idx[ax1]] * vec2[idx[ax2]];
    }
  }
  return (*this);
};

//! Element-wise vector multiplication.
/*!
  For example, \c T.multiply_vector(v,1,w,0,x,2,y,4) is equivalent to
  \f$
  T_{ijklm} := v_j w_i x_k y_m T_{ijklm}.
  \f$
  \param vec0 Vector
  \param n_axes0 Axes to multiply the vector \c vec0.
  \param vec1 Vector
  \param n_axes1 Axes to multiply the vector \c vec1.
  \param vec2 Vector
  \param n_axes2 Axes to multiply the vector \c vec2.
  \param vec3 Vector
  \param n_axes3 Axes to multiply the vector \c vec3.
  \attention The size of \c vecX should be larger than the bond dimension of \c
  n_axesX.
*/
template <typename MatrixType>
template <typename D0, typename D1, typename D2, typename D3>
Tensor<MatrixType> &Tensor<MatrixType>::multiply_vector(
    const std::vector<D0> &vec0, std::ptrdiff_t n_axes0, const std::vector<D1> &vec1,
    std::ptrdiff_t n_axes1, const std::vector<D2> &vec2, std::ptrdiff_t n_axes2,
    const std::vector<D3> &vec3, std::ptrdiff_t n_axes3) {
  const size_t ax0 = normalize_axis(n_axes0, rank());
  const size_t ax1 = normalize_axis(n_axes1, rank());
  const size_t ax2 = normalize_axis(n_axes2, rank());
  const size_t ax3 = normalize_axis(n_axes3, rank());
  assert(Dim[ax0] <= vec0.size());
  assert(Dim[ax1] <= vec1.size());
  assert(Dim[ax2] <= vec2.size());
  assert(Dim[ax3] <= vec3.size());
  const size_t local_size = this->local_size();
  prep_local_to_global();
#pragma omp parallel default(shared)
  {
    internal::UIndex idx;
    idx.resize(rank());
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      global_index_fast(i, idx);
      Mat[i] *= vec0[idx[ax0]] * vec1[idx[ax1]] * vec2[idx[ax2]] *
                vec3[idx[ax3]];
    }
  }
  return (*this);
};

//! Inverse of slice().
/*!
  <tt>T.set_slice( slice(T,r,i,j), r,i,j)</tt> does nothing.
  For example, <tt>T.set_slice(A,1,4,10);</tt> is equal to
  <tt>T[:,4:10,:]=A[:,:,:]</tt> in Python.

  \param[in] a A sliced tensor to be set.
  \param[in] n_axes sliced Axes.
  \param[in] i_begin Start index of slice.
  \param[in] i_end End index of slice.
*/
template <typename MatrixType>
Tensor<MatrixType> &Tensor<MatrixType>::set_slice(const Tensor<MatrixType> &a,
                                                const std::ptrdiff_t n_axes,
                                                const std::ptrdiff_t i_begin,
                                                const std::ptrdiff_t i_end) {
  const size_t ax = normalize_axis(n_axes, rank());
  const std::pair<size_t, size_t> be =
      internal::normalize_slice_range(i_begin, i_end, Dim[ax], ax);
  const size_t begin = be.first;
  assert(rank() == a.rank());
  assert(be.second - begin == a.internal_shape()[ax]);

  /* create lists of local position and destination rank */
  const size_t local_size = a.local_size();
  std::vector<int> dest_mpirank(local_size);
  std::vector<size_t> local_position(local_size);

  a.prep_local_to_global();
  prep_global_to_local();

#pragma omp parallel default(shared)
  {
    internal::UIndex index;
    index.resize(rank());
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      a.global_index_fast(i, index);
      index[ax] += begin;

      int dest;
      size_t pos;
      this->local_position(index, dest, pos);

      local_position[i] = pos;
      dest_mpirank[i] = dest;
    }
  }

  /* exchange data */
  replace_matrix_data(a.get_matrix(), dest_mpirank, local_position,
                      get_matrix());

  return (*this);
}

//! Inverse of slice().
/*!
  If <tt>index_begin[r]==index_end[r]</tt>, this rank is not sliced.
  <tt>T.set_slice( slice(T,i,j), i,j)</tt> does nothing.
  For example, <tt>T.set_slice(A,Index(1,0,3),Index(4,0,6));</tt>
  is equal to <tt>T[1:4,:,3:6]=A[:,:,:]</tt> in Python.

  \param[in] a A sliced tensor to be set.
  \param[in] index_begin Start indices.
  \param[in] index_end End indices.
*/
template <typename MatrixType>
Tensor<MatrixType> &Tensor<MatrixType>::set_slice(const Tensor<MatrixType> &a,
                                                const Index &index_begin,
                                                const Index &index_end) {
  const size_t nr = rank();
  assert(nr == a.rank());
  internal::UIndex begin, end;
  internal::normalize_slice_ranges(index_begin, index_end, Dim, begin, end);
  for (size_t r = 0; r < nr; ++r) {
    assert(end[r] - begin[r] == a.internal_shape()[r]);
  }

  /* create lists of local position and destination rank */
  const size_t local_size = a.local_size();
  std::vector<int> dest_mpirank(local_size);
  std::vector<size_t> local_position(local_size);

  a.prep_local_to_global();
  prep_global_to_local();

#pragma omp parallel default(shared)
  {
    internal::UIndex index;
    index.resize(nr);
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      a.global_index_fast(i, index);
      for (size_t r = 0; r < nr; ++r) {
        index[r] += begin[r];
      }

      int dest;
      size_t pos;
      this->local_position(index, dest, pos);

      local_position[i] = pos;
      dest_mpirank[i] = dest;
    }
  }

  /* exchange data */
  replace_matrix_data(a.get_matrix(), dest_mpirank, local_position,
                      get_matrix());

  return (*this);
}


//! Gather all elements into a non-distributed tensor.
/*!
  \return A non-distributed global tensor.
  \attention A non-distributed global tensor may require huge memory.
*/
template <typename MatrixType>
Tensor<lapack::Matrix<typename MatrixType::value_type>> Tensor<MatrixType>::gather() {
  const size_t n = rank();
  if (!(axes_map == internal::identity_axes(n))) {
    change_configuration(n / 2, internal::identity_axes(n));
  }
  // A LAPACK tensor has no communicator: use the default LAPACK options.
  using LocalTensor = Tensor<lapack::Matrix<typename MatrixType::value_type>>;
  LocalTensor T = from_vector<LocalTensor>(get_matrix().flatten());
  return internal::reshape_impl(T, Dim);
}


//! Return a copy of the flattened vector.
/*!
  \return A flattened vector, which is global (not distriuted).
  \attention A flattened vector may require huge memory.
*/
template <typename MatrixType>
std::vector<typename MatrixType::value_type> Tensor<MatrixType>::flatten() {
  const size_t n = rank();
  if (!(axes_map == internal::identity_axes(n))) {
    change_configuration(n / 2, internal::identity_axes(n));
  }
  return get_matrix().flatten();
}

//! Addition assignment.
template <typename MatrixType>
Tensor<MatrixType> &Tensor<MatrixType>::operator+=(const Tensor<MatrixType> &rhs) {
  assert(Dim == rhs.internal_shape());
  change_configuration(rhs.get_upper_rank(), rhs.get_axes_map());
  Mat += rhs.get_matrix();
  return (*this);
}

//! Subtraction assignment.
template <typename MatrixType>
Tensor<MatrixType> &Tensor<MatrixType>::operator-=(const Tensor<MatrixType> &rhs) {
  assert(Dim == rhs.internal_shape());
  change_configuration(rhs.get_upper_rank(), rhs.get_axes_map());
  Mat -= rhs.get_matrix();
  return (*this);
}

//! Scalar-multiplication assignment.
template <typename MatrixType>
Tensor<MatrixType> &Tensor<MatrixType>::operator*=(value_type rhs) {
  Mat *= rhs;
  return (*this);
}

//! Scalar-division assignment.
template <typename MatrixType>
Tensor<MatrixType> &Tensor<MatrixType>::operator/=(value_type rhs) {
  Mat /= rhs;
  return (*this);
}

//! Initialize all elements by rhs.
template <typename MatrixType>
Tensor<MatrixType> &Tensor<MatrixType>::operator=(value_type rhs) {
  const size_t n = Mat.local_size();
  for (size_t i = 0; i < n; ++i) Mat[i] = rhs;
  return (*this);
}

//! Apply a unary operation to each element.
/*!
  \param op Unary operation.
  \return Result.
*/
template <typename MatrixType>
template <typename UnaryOperation>
Tensor<MatrixType> &Tensor<MatrixType>::map(UnaryOperation op) {
  Mat.map(op);
  return (*this);
}

/* ---------- non-member functions (Opeations) ---------- */

//! Transposition of tensor with lazy evaluation
/*!
  When \c axes=[1,2,0], \f$ T_{ijk} \f$ is transformed into \f$ T_{jki} \f$.
  \param[in] T Tensor to be transposed.
  \param[in] axes Order of axes
  \return Transposed tensor
*/
template <typename MatrixType>
inline Tensor<MatrixType> transpose(Tensor<MatrixType> T, const Axes &axes) {
  return T.transpose(axes);
}

//! Transposition of tensor \b without lazy evaluation
/*!
  When \c axes=[1,2,0], \f$ T_{ijk} \f$ is transformed into \f$ T_{jki} \f$.
  \param[in] T Tensor to be transposed.
  \param[in] axes Order of axes.
  \param[in] urank_new Upper rank of new tensor.
  \return Transposed tensor

  \note This function may cause communications.
*/
template <typename MatrixType>
Tensor<MatrixType> transpose(const Tensor<MatrixType> &T, const Axes &axes,
                            size_t urank_new) {
  return internal::transpose_impl(T, normalize_axes(axes, T.rank()), urank_new);
}

//! Change the shape of tensor.
/*!

  \param[in] T Tensor to be reshaped.
  \param[in] shape_new New shape.

  \return Reshaped tensor.

  \note The new shape should be compatible with the original shape.
  The total size of tensor does not change.
  \warning mptensor uses the column major, unlike NumPy.
*/
template <typename MatrixType>
Tensor<MatrixType> reshape(const Tensor<MatrixType> &T, const Shape &shape_new) {
  return internal::reshape_impl(T, to_internal_shape(shape_new));
}

namespace internal {
template <typename MatrixType>
Tensor<MatrixType> transpose_impl(const Tensor<MatrixType> &T, const UAxes &axes,
                                  size_t urank_new) {
  const size_t rank = T.rank();
  assert(debug::check_transpose_axes(axes, rank));
  assert(urank_new <= rank);

  if (urank_new == T.get_upper_rank()) {
    if (is_no_transpose(axes, T.get_axes_map(), rank)) return T;
  }

  /* new index dimension */
  UShape dim_old = T.internal_shape();
  UShape dim_new;
  dim_new.resize(rank);
  for (size_t r = 0; r < rank; ++r) {
    dim_new[r] = dim_old[axes[r]];
  }

  /* new tensor */
  Tensor<MatrixType> T_new(T.get_matrix_options(), dim_new, urank_new, normalized);

  /* create lists of local position and destination rank */
  const size_t local_size = T.local_size();
  std::vector<int> dest_mpirank(local_size);
  std::vector<size_t> local_position(local_size);

  T.make_l2g_map();
  T_new.prep_global_to_local();

#pragma omp parallel default(shared)
  {
    // Assuming axes_map of T_new is [0,1,2,...]
    std::vector<size_t> d_offset(rank);
    size_t d_row(1), d_col(1);
    for (size_t r = 0; r < urank_new; ++r) {
      d_offset[r] = d_row;
      d_row *= dim_new[r];
    }
    for (size_t r = urank_new; r < rank; ++r) {
      d_offset[r] = d_col;
      d_col *= dim_new[r];
    }

    UAxes axes_map = T.get_axes_map();
    std::vector<size_t> axes_inv(rank);
    std::vector<size_t> axes_trans(rank);
    for (size_t r = 0; r < rank; ++r) {
      axes_inv[axes[r]] = r;
    }
    for (size_t r = 0; r < rank; ++r) {
      axes_trans[r] = axes_inv[axes_map[r]];
    }

    std::vector<size_t> index_new(rank);

#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      T.global_index_l2g_map_transpose(i, axes_trans.data(), index_new.data());

      size_t g_row(0),
          g_col(0);  // indices of global matrix for transposed tensor
      for (size_t r = 0; r < urank_new; ++r) {
        g_row += index_new[r] * d_offset[r];
      }
      for (size_t r = urank_new; r < rank; ++r) {
        g_col += index_new[r] * d_offset[r];
      }

      T_new.local_position_fast(g_row, g_col, dest_mpirank[i],
                                local_position[i]);
    }
  }

  /* exchange data */
  replace_matrix_data(T.get_matrix(), dest_mpirank, local_position,
                      T_new.get_matrix());

  return T_new;
};

template <typename MatrixType>
Tensor<MatrixType> reshape_impl(const Tensor<MatrixType> &T, const UShape &shape_new) {
  assert(debug::check_total_size(shape_new, T.internal_shape()));

  const UShape &shape = T.internal_shape();
  const size_t rank = shape.size();
  const size_t rank_new = shape_new.size();

  /* initialize new tensor */
  Tensor<MatrixType> T_new(T.get_matrix_options(), shape_new, shape_new.size() / 2,
                           normalized);

  /* create lists of local position and destination rank */
  const size_t local_size = T.local_size();
  std::vector<int> dest_mpirank(local_size);
  std::vector<size_t> local_position(local_size);

  T.prep_local_to_global();
  T_new.prep_global_to_local();

#pragma omp parallel default(shared)
  {
    UIndex index, index_new;
    index.resize(rank);
    index_new.resize(rank_new);
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      T.global_index_fast(i, index);
      size_t global_position(0);
      size_t dim(1);
      for (size_t r = 0; r < rank; ++r) {
        global_position += index[r] * dim;
        dim *= shape[r];
      }

      for (size_t r = 0; r < rank_new; ++r) {
        index_new[r] = global_position % shape_new[r];
        global_position /= shape_new[r];
      }

      int dest;
      size_t pos;
      T_new.local_position(index_new, dest, pos);

      local_position[i] = pos;
      dest_mpirank[i] = dest;
    }
  }

  /* exchange data */
  replace_matrix_data(T.get_matrix(), dest_mpirank, local_position,
                      T_new.get_matrix());

  return T_new;
};
}  // namespace internal

//! Slice a tensor.
/*!
  This function mimics slicing in python such as \c [start:end].

  \param[in] T Tensor to be sliced.
  \param[in] n_axes Axes to be sliced.
  \param[in] i_begin Start of index.
  \param[in] i_end End of index.

  \return Sliced tensor.
*/
template <typename MatrixType>
Tensor<MatrixType> slice(const Tensor<MatrixType> &T, std::ptrdiff_t n_axes,
                        std::ptrdiff_t i_begin, std::ptrdiff_t i_end) {
  const int mpisize = T.get_comm_size();
  const internal::UShape &shape = T.internal_shape();
  const size_t ax = normalize_axis(n_axes, T.rank());
  const std::pair<size_t, size_t> be =
      internal::normalize_slice_range(i_begin, i_end, shape[ax], ax);
  const size_t begin = be.first;
  const size_t end = be.second;

  internal::UShape shape_new = shape;
  shape_new[ax] = end - begin;

  /* initialize new tensor */
  Tensor<MatrixType> T_new(T.get_matrix_options(), shape_new, shape_new.size() / 2,
                           internal::normalized);

  /* create lists of local position and destination rank */
  const size_t local_size = T.local_size();
  std::vector<int> dest_mpirank(local_size);
  std::vector<size_t> local_position(local_size);

  T.prep_local_to_global();
  T_new.prep_global_to_local();

#pragma omp parallel default(shared)
  {
    internal::UIndex index;
    index.resize(T.rank());
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      T.global_index_fast(i, index);
      if (index[ax] >= begin && index[ax] < end) {
        index[ax] -= begin;

        int dest;
        size_t pos;
        T_new.local_position(index, dest, pos);

        local_position[i] = pos;
        dest_mpirank[i] = dest;
      } else {
        // not send
        local_position[i] = 0;
        dest_mpirank[i] = mpisize;
      }
    }
  }

  /* exchange data */
  replace_matrix_data(T.get_matrix(), dest_mpirank, local_position,
                      T_new.get_matrix());

  return T_new;
}

//! Slice a tensor.
/*!
  This function mimics slicing in python such as \c [start:end].
  If <tt>index_begin[r]==index_end[r]</tt>, this rank is not sliced.
  For example,
  \code slice(T, Index(1,0,3), Index(4,0,6)); \endcode
  will return T[1:4, :, 3:6].

  \param[in] T Tensor to be sliced.
  \param[in] index_begin Start of indices.
  \param[in] index_end End of indices.

  \return Sliced tensor.
*/
template <typename MatrixType>
Tensor<MatrixType> slice(const Tensor<MatrixType> &T, const Index &index_begin,
                        const Index &index_end) {
  const int mpisize = T.get_comm_size();
  const internal::UShape &shape = T.internal_shape();
  const size_t rank = T.rank();
  internal::UIndex begin, end;
  internal::normalize_slice_ranges(index_begin, index_end, shape, begin, end);

  internal::UShape shape_new;
  shape_new.resize(rank);
  for (size_t r = 0; r < rank; ++r) shape_new[r] = end[r] - begin[r];

  /* initialize new tensor */
  Tensor<MatrixType> T_new(T.get_matrix_options(), shape_new, shape_new.size() / 2,
                           internal::normalized);

  /* create lists of local position and destination rank */
  const size_t local_size = T.local_size();
  std::vector<int> dest_mpirank(local_size);
  std::vector<size_t> local_position(local_size);

  T.prep_local_to_global();
  T_new.prep_global_to_local();

#pragma omp parallel default(shared)
  {
    internal::UIndex index;
    index.resize(T.rank());
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      T.global_index_fast(i, index);

      bool is_send = true;
      for (size_t r = 0; r < rank; ++r) {
        const size_t idx = index[r];
        if (idx >= begin[r] && idx < end[r]) {
          index[r] -= begin[r];
        } else {
          is_send = false;
          break;
        }
      }

      if (is_send) {
        int dest;
        size_t pos;
        T_new.local_position(index, dest, pos);

        local_position[i] = pos;
        dest_mpirank[i] = dest;
      } else {
        // not send
        local_position[i] = 0;
        dest_mpirank[i] = mpisize;
      }
    }
  }

  /* exchange data */
  replace_matrix_data(T.get_matrix(), dest_mpirank, local_position,
                      T_new.get_matrix());

  return T_new;
};

//! Extend the size of a tensor.
/*!
  \param[in] T Tensor to be extended.
  \param[in] shape_new New shape.

  \return Extended tensor.

  \note New shape should be larger than the original shape.
*/
template <typename MatrixType>
Tensor<MatrixType> extend(const Tensor<MatrixType> &T, const Shape &shape_new) {
  const internal::UShape ushape = to_internal_shape(shape_new);
  assert(T.rank() == ushape.size());
  assert(debug::check_extend(T.internal_shape(), ushape));

  /* initialize new tensor */
  Tensor<MatrixType> T_new(T.get_matrix_options(), ushape, ushape.size() / 2,
                           internal::normalized);

  /* create lists of local position and destination rank */
  const size_t local_size = T.local_size();
  std::vector<int> dest_mpirank(local_size);
  std::vector<size_t> local_position(local_size);

  T.prep_local_to_global();
  T_new.prep_global_to_local();

#pragma omp parallel default(shared)
  {
    internal::UIndex index;
    index.resize(T.rank());
#pragma omp for
    for (size_t i = 0; i < local_size; ++i) {
      T.global_index_fast(i, index);

      int dest;
      size_t pos;
      T_new.local_position(index, dest, pos);

      local_position[i] = pos;
      dest_mpirank[i] = dest;
    }
  }

  /* exchange data */
  replace_matrix_data(T.get_matrix(), dest_mpirank, local_position,
                      T_new.get_matrix());

  return T_new;
}

//! Trace of matrix (rank-2 tensor)
/*!
  \param M Rank-2 tensor

  \return Value of trace. \f$ \sum_i M_{ii} \f$
*/
template <typename MatrixType>
typename MatrixType::value_type trace(const Tensor<MatrixType> &M) {
  assert(M.rank() == 2);
  return matrix_trace(M.get_matrix());
};

//! Full trace of tensor.
/*!
  \c axes_1[k] and \c axes_2[k] are contracted. For example,
  \code
  trace(T, Axes(0,1,3), Axes(2,4,5))
  \endcode
  returns \f$ \sum_{ijk} T_{ijikjk}\f$.

  \param T Tensor to trace.
  \param axes_1 Axes of tensor.
  \param axes_2 Axes of tensor.

  \return Value of tensor.
*/
template <typename MatrixType>
typename MatrixType::value_type trace(const Tensor<MatrixType> &T, const Axes &axes_1, const Axes &axes_2) {
  const internal::UAxes ax1 = normalize_axes(axes_1, T.rank());
  const internal::UAxes ax2 = normalize_axes(axes_2, T.rank());
  assert(ax1.size() == ax2.size());
  assert(ax1.size() + ax2.size() == T.rank());
  assert(debug::check_trace_axes(ax1, ax2, T.rank()));

  if (T.rank() == 2) return trace(T);

  const size_t n = T.local_size();
  const size_t l = ax1.size();
  internal::UIndex index;
  bool check;
  typename MatrixType::value_type sum(0.0);

  index.resize(T.rank());
  for (size_t i = 0; i < n; ++i) {
    T.global_index_fast(i, index);
    check = true;
    for (size_t k = 0; k < l; ++k) {
      if (index[ax1[k]] != index[ax2[k]]) {
        check = false;
        break;
      }
    }
    if (check) {
      sum += T[i];
    }
  }

  return T.get_matrix().allreduce_sum(sum);
};

//! Full contraction of two tensors.
/*!
  \c axes_a[k] and \c axes_b[k] are contracted. For example,
  \code trace(A, B, Axes(0,1,2), Axes(2,0,1)) \endcode
  returns \f$ \sum_{ijk} A_{ijk} B_{kij} \f$.
  \param A Tensor to contract.
  \param B Tensor to contract.
  \param axes_a Axes order of tensor \c A.
  \param axes_b Axes order of tensor \c B.

  \return Value of full contraction.

  \note This function is more effective than tensordot and MPI_Bcast.
*/
template <typename MatrixType>
typename MatrixType::value_type trace(const Tensor<MatrixType> &A, const Tensor<MatrixType> &B,
        const Axes &axes_a, const Axes &axes_b) {
  const internal::UAxes ax_a = normalize_axes(axes_a, A.rank());
  const internal::UAxes ax_b = normalize_axes(axes_b, B.rank());
  assert(A.rank() == B.rank());
  assert(A.rank() == ax_a.size());
  assert(B.rank() == ax_b.size());
  assert(debug::check_trace_axes(ax_a, ax_b, A.internal_shape(), B.internal_shape()));

  const size_t rank = A.rank();
  internal::UAxes axes;
  internal::UAxes axes_a_inv;
  internal::UAxes axes_map = A.get_axes_map();
  axes.resize(rank);
  axes_a_inv.resize(rank);

  for (size_t i = 0; i < rank; ++i) {
    axes_a_inv[ax_a[i]] = i;
  }
  for (size_t i = 0; i < rank; ++i) {
    axes[i] = ax_b[axes_a_inv[axes_map[i]]];
  }

  const size_t n = A.local_size();
  Tensor<MatrixType> B_t = internal::transpose_impl(B, axes, A.get_upper_rank());
  typename MatrixType::value_type sum(0.0);

  for (size_t i = 0; i < n; ++i) {
    sum += A[i] * B_t[i];
  }

  return A.get_matrix().allreduce_sum(sum);
}

//! Partial trace of tensor.
/*!
  \c axes_1[k] and \c axes_2[k] are contracted. For example.
  \code B = trace(A, Axes(0,2), Axes(5,4)) \endcode
  returns \f$ B_{ab} = \sum_{ij} A_{iajbji} \f$.
  \param T Tensor to partially trace.
  \param axes_1 Axes to trace.
  \param axes_2 Axes to trace.

  \return Contracted tensor.
*/
template <typename MatrixType>
Tensor<MatrixType> contract(const Tensor<MatrixType> &T, const Axes &axes_1,
                           const Axes &axes_2) {
  const int mpisize = T.get_comm_size();
  const internal::UAxes ax1 = normalize_axes(axes_1, T.rank());
  const internal::UAxes ax2 = normalize_axes(axes_2, T.rank());
  assert(ax1.size() == ax2.size());
  assert(ax1.size() + ax2.size() < T.rank());
  if (ax1.size() == 0) return T;
  assert(debug::check_contract_axes(ax1, ax2, T.rank()));

  internal::UShape shape = T.internal_shape();
  internal::UShape shape_new;
  internal::UAxes axes_new;
  {
    internal::UAxes v = ax1 + ax2;
    v.sort();
    size_t k = 0;
    size_t n = v.size();
    for (size_t i = 0; i < T.rank(); ++i) {
      if (k < n && i == v[k]) {
        ++k;
      } else {
        shape_new.push(shape[i]);
        axes_new.push(i);
      }
    }
  }

  /* initialize new tensor */
  Tensor<MatrixType> T_new(T.get_matrix_options(), shape_new, shape_new.size() / 2,
                           internal::normalized);

  /* create lists of local position and destination rank */
  std::vector<int> dest_mpirank(T.local_size());
  std::vector<size_t> local_position(T.local_size());

  internal::UIndex index, index_new;
  index.resize(T.rank());
  index_new.resize(T_new.rank());
  bool check;
  const size_t n = ax1.size();

  for (size_t i = 0; i < T.local_size(); ++i) {
    T.global_index_fast(i, index);
    check = true;
    for (size_t k = 0; k < n; ++k) {
      if (index[ax1[k]] != index[ax2[k]]) {
        check = false;
        continue;
      }
    }

    if (check) {
      for (size_t k = 0; k < index_new.size(); ++k) {
        index_new[k] = index[axes_new[k]];
      }

      int dest;
      size_t pos;
      T_new.local_position(index_new, dest, pos);

      local_position[i] = pos;
      dest_mpirank[i] = dest;
    } else {
      // not send
      local_position[i] = 0;
      dest_mpirank[i] = mpisize;
    }
  }

  /* sum data */
  sum_matrix_data(T.get_matrix(), dest_mpirank, local_position,
                  T_new.get_matrix());

  return T_new;
}

//! Compute the Kronecker product
/*!
  \param a Tensor to product.
  \param b Tensor to product.

  \return The Kronecker product of a and b.

  If A.shape() = A[r0,...,rN] and B.shape() = B[s0,...,sN], the Kronecker product has shape [r0*s0,..., rN*sN].
  Each element is given as
  \code kron(A, B)[k0,...,kN] = A[i0,...,iN] * B[j0,...,jN] \endcode
  where
  \code kt = it + jt * st \endcode

  \note The rank of \c a and \c b should be the same.

  \warning To be consistent with the reshape operation, the new indices of the Kronecker product are determined by the column major, unlike in NumPy. Thus, if the shapes of A and B are [r0, r1] and [s0, s1], the Kronecker product of A and B satisfies
  \code reshape(kron(A, B), [r0, s0, r1, s1])[i, j, k, l] = A[i, k] * B[j, l] \endcode
*/
template <typename MatrixType>
Tensor<MatrixType> kron(const Tensor<MatrixType> &a, const Tensor<MatrixType> &b) {
  assert(a.rank() == b.rank());
  assert(a.get_comm() == b.get_comm());

  const internal::UShape shape_a = a.internal_shape();
  const internal::UShape shape_b = b.internal_shape();
  internal::UShape shape_c = shape_a;
  const size_t n = shape_a.size();
  internal::UAxes axes_trans;
  axes_trans.resize(2 * n);
  for (size_t i = 0; i < shape_b.size(); ++i) {
    shape_c[i] *= shape_b[i];
    axes_trans[2 * i] = i;
    axes_trans[2 * i + 1] = i + n;
  }

  Tensor<MatrixType> ab =
      tensordot(internal::reshape_impl(a, shape_a + internal::UShape(1)),
                internal::reshape_impl(b, internal::UShape(1) + shape_b), Axes(n),
                Axes(0));
  ab.transpose(to_public(axes_trans));
  return internal::reshape_impl(ab, shape_c);
};

//! Compute tensor dot product.
/*!
  For example, \f$ T_{abcd} = \sum_{ij} A_{iajb} B_{cjdi} \f$ is
  \code T = tensordot(A, B, Axes(0,2), Axes(3,1)); \endcode

  \param a Tensor.
  \param b Tensor.
  \param axes_a Axes of tensor \c a to contract.
  \param axes_b Axes of tensor \c b to contract.

  \return Result.
*/
template <typename MatrixType>
Tensor<MatrixType> tensordot(const Tensor<MatrixType> &a,
                            const Tensor<MatrixType> &b, const Axes &axes_a,
                            const Axes &axes_b) {
  const internal::UAxes ax_a = normalize_axes(axes_a, a.rank());
  const internal::UAxes ax_b = normalize_axes(axes_b, b.rank());
  assert(ax_a.size() == ax_b.size());
  assert(a.get_comm() == b.get_comm());
  const internal::UShape shape_a = a.internal_shape();
  const internal::UShape shape_b = b.internal_shape();
  for (size_t i = 0; i < ax_a.size(); ++i) {
    assert(shape_a[ax_a[i]] == shape_b[ax_b[i]]);
  }

  const typename Tensor<MatrixType>::options_type &opts = a.get_matrix_options();

  internal::UShape shape_c;
  const size_t rank_row_c = a.rank() - ax_a.size();
  const size_t rank_col_c = b.rank() - ax_b.size();
  shape_c.resize(rank_row_c + rank_col_c);

  internal::UAxes trans_axes_a;
  internal::UAxes trans_axes_b;
  size_t urank_a;
  size_t urank_b;

  {
    const size_t rank = a.rank();
    const size_t rank_row = rank - ax_a.size();
    const size_t rank_col = ax_a.size();
    std::vector<size_t> v(rank);
    for (size_t i = 0; i < rank; ++i) v[i] = i;
    for (size_t i = 0; i < rank_col; ++i) v[ax_a[i]] = rank;
    std::sort(v.begin(), v.end());
    for (size_t i = 0; i < rank_col; ++i) v[rank_row + i] = ax_a[i];

    trans_axes_a.assign(rank, v.data());
    urank_a = rank_row;

    for (size_t i = 0; i < rank_row; ++i) shape_c[i] = shape_a[v[i]];
  }

  {
    const size_t rank = b.rank();
    const size_t rank_row = ax_b.size();
    const size_t rank_col = rank - ax_b.size();
    std::vector<size_t> v(rank);
    for (size_t i = 0; i < rank; ++i) v[i] = i;
    for (size_t i = 0; i < rank_row; ++i) v[ax_b[i]] = 0;
    std::sort(v.begin(), v.end());
    for (size_t i = 0; i < rank_row; ++i) v[i] = ax_b[i];

    trans_axes_b.assign(rank, v.data());
    urank_b = rank_row;

    for (size_t i = 0; i < rank_col; ++i)
      shape_c[i + rank_row_c] = shape_b[v[i + rank_row]];
  }

  Tensor<MatrixType> c(opts, shape_c, rank_row_c, internal::normalized);
  matrix_product(internal::transpose_impl(a, trans_axes_a, urank_a).get_matrix(),
                 internal::transpose_impl(b, trans_axes_b, urank_b).get_matrix(),
                 c.get_matrix());

  return c;
};

//! Singular value decomposition for rank-2 tensor (matrix)
/*!
  This function only caluculates singular values.

  \param[in] a Rank-2 tensor to be decomposed.
  \param[out] s Singular values.

  \return Information from linear-algebra library.
*/
template <typename MatrixType>
int svd(const Tensor<MatrixType> &a, std::vector<double> &s) {
  assert(a.rank() == 2);
  int info;
  info = svd(a, Axes(0), Axes(1), s);
  return info;
}

//! Singular value decomposition for rank-2 tensor (matrix)
/*!
  \f[
  a_{ij} = \sum_k u_{ik} s_k (v^{\dagger})_{kj}
  \f]

  \param[in] a Rank-2 tensor to be decomposed.
  \param[out] u Tensor correspond to left singular vectors.
  \param[out] s Singular values.
  \param[out] vt Tensor correspond to right singular vectors.

  \return Information from linear-algebra library.
*/
template <typename MatrixType>
int svd(const Tensor<MatrixType> &a, Tensor<MatrixType> &u,
        std::vector<double> &s, Tensor<MatrixType> &vt) {
  assert(a.rank() == 2);
  int info;
  info = svd(a, Axes(0), Axes(1), u, s, vt);
  return info;
}

//! Singular value decomposition for tensor.
/*!
  This function only calculates singular values.

  \param[in] a Tensor to be decomposed.
  \param[in] axes_row Axes for left singular vectors.
  \param[in] axes_col Axes for right singular vectors.
  \param[out] s Singular values.

  \return Information from linear-algebra library.
*/
template <typename MatrixType>
int svd(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
        std::vector<double> &s) {
  const internal::UAxes row = normalize_axes(axes_row, a.rank());
  const internal::UAxes col = normalize_axes(axes_col, a.rank());
  const internal::UAxes axes = row + col;
  assert(row.size() > 0);
  assert(col.size() > 0);
  assert(debug::check_svd_axes(row, col, a.rank()));

  const size_t rank = a.rank();
  const size_t urank = row.size();


  Tensor<MatrixType> a_t = internal::transpose_impl(a, axes, urank);
  const internal::UShape &shape = a_t.internal_shape();

  size_t d_row(1), d_col(1);
  for (size_t i = 0; i < urank; ++i) d_row *= shape[i];
  for (size_t i = urank; i < rank; ++i) d_col *= shape[i];
  size_t size = (d_row < d_col) ? d_row : d_col;

  s.resize(size);

  int info;
  info = matrix_svd(a_t.get_matrix(), s);

  return info;
}

//! Singular value decomposition for tensor.
/*! This may be useful for creation of an isometry.
  For example,
  \code
  svd(A, Axes(0,3), Axes(1,2), U, S, VT)
  \endcode
  calculates the following decomposition.
  \f[
  A_{abcd} = \sum_i U_{adi} S_i (V^\dagger)_{ibc}.
  \f]

  \param[in] a A tensor to be decomposed.
  \param[in] axes_row Axes for left singular vectors.
  \param[in] axes_col Axes for right singular vectors.
  \param[out] u Tensor \f$ U \f$ corresponds to left singular vectors.
  \param[out] s Singular values.
  \param[out] vt Tensor \f$ V^\dagger \f$ corresponds to right singular vectors.

  \return Information from linear-algebra library.
*/
template <typename MatrixType>
int svd(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
        Tensor<MatrixType> &u, std::vector<double> &s, Tensor<MatrixType> &vt) {
  const internal::UAxes row = normalize_axes(axes_row, a.rank());
  const internal::UAxes col = normalize_axes(axes_col, a.rank());
  const internal::UAxes axes = row + col;
  assert(row.size() > 0);
  assert(col.size() > 0);
  assert(debug::check_svd_axes(row, col, a.rank()));

  const size_t rank = a.rank();
  const size_t urank = row.size();


  Tensor<MatrixType> a_t = internal::transpose_impl(a, axes, urank);
  const internal::UShape &shape = a_t.internal_shape();

  size_t d_row(1), d_col(1);
  for (size_t i = 0; i < urank; ++i) d_row *= shape[i];
  for (size_t i = urank; i < rank; ++i) d_col *= shape[i];
  size_t size = (d_row < d_col) ? d_row : d_col;

  internal::UShape shape_u;
  shape_u.resize(urank + 1);
  for (size_t i = 0; i < urank; ++i) shape_u[i] = shape[i];
  shape_u[urank] = size;

  internal::UShape shape_vt;
  shape_vt.resize(rank - urank + 1);
  shape_vt[0] = size;
  for (size_t i = urank; i < rank; ++i) shape_vt[i - urank + 1] = shape[i];

  size_t urank_u = urank;
  size_t urank_vt = 1;

  u = Tensor<MatrixType>(a.get_matrix_options(), shape_u, urank_u, internal::normalized);
  vt = Tensor<MatrixType>(a.get_matrix_options(), shape_vt, urank_vt, internal::normalized);
  s.resize(size);

  int info;
  info = matrix_svd(a_t.get_matrix(), u.get_matrix(), s, vt.get_matrix());

  return info;
}

//! Partial SVD for rank-2 tensor (matrix)
/*!
  This function only caluculates singular values.

  \param[in] a Rank-2 tensor to be decomposed.
  \param[out] s Singular values.
  \param[in] target_rank The number of singular values to be calculated.

  \return Information from linear-algebra library.

  \attention Computational cost is the same as full SVD.
*/
template <typename MatrixType>
int psvd(const Tensor<MatrixType> &a, std::vector<double> &s,
         const size_t target_rank) {
  if (target_rank == 0) {
    throw std::invalid_argument("mptensor: psvd() target_rank must be positive");
  }
  int info = svd(a, s);
  if (s.size() > target_rank) s.resize(target_rank);
  return info;
}

//! Partial SVD for rank-2 tensor (matrix)
/*!
  \f[
  a_{ij} = \sum_k u_{ik} s_k (v^{\dagger})_{kj}
  \f]

  \param[in] a Rank-2 tensor to be decomposed.
  \param[out] u Tensor correspond to left singular vectors.
  \param[out] s Singular values.
  \param[out] vt Tensor correspond to right singular vectors.
  \param[in] target_rank The number of singular values to be calculated.

  \return Information from linear-algebra library.

  \attention Computational cost is the same as full SVD.
*/
template <typename MatrixType>
int psvd(const Tensor<MatrixType> &a, Tensor<MatrixType> &u,
         std::vector<double> &s, Tensor<MatrixType> &vt,
         const size_t target_rank) {
  if (target_rank == 0) {
    throw std::invalid_argument("mptensor: psvd() target_rank must be positive");
  }
  int info = svd(a, u, s, vt);
  if (s.size() > target_rank) {
    s.resize(target_rank);
    u = slice(u, 1, 0, target_rank);
    vt = slice(vt, 0, 0, target_rank);
  }
  return info;
}

//! Partial SVD for tensor.
/*!
  This function only calculates singular values.

  \param[in] a Tensor to be decomposed.
  \param[in] axes_row Axes for left singular vectors.
  \param[in] axes_col Axes for right singular vectors.
  \param[out] s Singular values.
  \param[in] target_rank The number of singular values to be calculated.

  \return Information from linear-algebra library.

  \attention Computational cost is the same as full SVD.
*/
template <typename MatrixType>
int psvd(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
         std::vector<double> &s, const size_t target_rank) {
  if (target_rank == 0) {
    throw std::invalid_argument("mptensor: psvd() target_rank must be positive");
  }
  int info = svd(a, axes_row, axes_col, s);
  if (s.size() > target_rank) s.resize(target_rank);
  return info;
}

//! Partial SVD for tensor.
/*! This may be useful for creation of an isometry.
  For example,
  \code
  psvd(A, Axes(0,3), Axes(1,2), U, S, VT, n)
  \endcode
  calculates the following decomposition.
  \f[
  A_{abcd} \simeq \sum_{i=0}^{n-1} U_{adi} S_i (V^\dagger)_{ibc}.
  \f]

  \param[in] a A tensor to be decomposed.
  \param[in] axes_row Axes for left singular vectors.
  \param[in] axes_col Axes for right singular vectors.
  \param[out] u Tensor \f$ U \f$ corresponds to left singular vectors.
  \param[out] s Singular values.
  \param[out] vt Tensor \f$ V^\dagger \f$ corresponds to right singular vectors.
  \param[in] target_rank The number of singular values to be calculated.

  \return Information from linear-algebra library.

  \attention Computational cost is the same as full SVD.
*/
template <typename MatrixType>
int psvd(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
         Tensor<MatrixType> &u, std::vector<double> &s, Tensor<MatrixType> &vt,
         const size_t target_rank) {
  if (target_rank == 0) {
    throw std::invalid_argument("mptensor: psvd() target_rank must be positive");
  }
  int info = svd(a, axes_row, axes_col, u, s, vt);
  if (s.size() > target_rank) {
    s.resize(target_rank);
    u = slice(u, axes_row.size(), 0, target_rank);
    vt = slice(vt, 0, 0, target_rank);
  }
  return info;
}

//! QR decomposition of matrix (rank-2 tensor)
/*!
  The sizes of \c q and \c r are reduced.
  When \c a is \f$ m\times n \f$ matrix and \f$ k=\min\{m,n\} \f$,
  the dimensions of \c q and \c r is \f$ m\times k \f$ and
  \f$ k\times n \f$.

  \param[in] a A matrix (rank-2 tensor) to be decomposed
  \param[out] q Orthogonal matrix
  \param[out] r Upper triangular matrix

  \return Information from linear-algebra library.
*/
template <typename MatrixType>
int qr(const Tensor<MatrixType> &a, Tensor<MatrixType> &q, Tensor<MatrixType> &r) {
  assert(a.rank() == 2);
  int info;
  info = qr(a, Axes(0), Axes(1), q, r);
  return info;
}

//! QR decomposition of tensor
/*! This may be useful for creation of an isometry.
  For example,
  \code
  qr(A, Axes(0,3), Axes(1,2), Q, R)
  \endcode
  calculates the following decomposition,
  \f[
  A_{abcd} = \sum_i Q_{adi} R_{ibc},
  \f]
  where the tensor Q satisfies
  \f[
  \sum_{ab} Q_{abi} Q_{abj}^{*} = \delta_{ij},
  \f]
  and the tensor R corresponds to the upper triangular matrix.

  \param[in] a A tensor to be decomposed.
  \param[in] axes_row Axes for the orthogonal matrix.
  \param[in] axes_col Axes for the upper triangular matrix.
  \param[out] q Decomposed tensor corresponds to orthogonal matrix
  \param[out] r Decomposed tensor corresponds to upper triangular matrix

  \return Information from linear-algebra library.
*/
template <typename MatrixType>
int qr(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
       Tensor<MatrixType> &q, Tensor<MatrixType> &r) {
  const internal::UAxes row = normalize_axes(axes_row, a.rank());
  const internal::UAxes col = normalize_axes(axes_col, a.rank());
  const internal::UAxes axes = row + col;
  assert(row.size() > 0);
  assert(col.size() > 0);
  assert(debug::check_svd_axes(row, col, a.rank()));

  const size_t rank = a.rank();
  const size_t urank = row.size();
  const internal::UShape shape_a = a.internal_shape();

  internal::UShape shape;
  shape.resize(rank);
  for (size_t i = 0; i < rank; ++i) shape[i] = shape_a[axes[i]];

  size_t d_row(1), d_col(1);
  for (size_t i = 0; i < urank; ++i) d_row *= shape[i];
  for (size_t i = urank; i < rank; ++i) d_col *= shape[i];
  size_t size = (d_row < d_col) ? d_row : d_col;

  // rank-2 tensors (matrices)
  Tensor<MatrixType> mat_q =
      internal::reshape_impl(internal::transpose_impl(a, axes, urank), internal::UShape(d_row, d_col));
  Tensor<MatrixType> mat_r(mat_q.get_matrix_options(), mat_q.internal_shape(), 1, internal::normalized);

  // QR decomposition. Elements of mat_q change from a to q.
  int info;
  info = matrix_qr(mat_q.get_matrix(), mat_r.get_matrix());

  // Get shape of q and r.
  internal::UShape shape_q;
  shape_q.resize(urank + 1);
  for (size_t i = 0; i < urank; ++i) shape_q[i] = shape[i];
  shape_q[urank] = size;

  internal::UShape shape_r;
  shape_r.resize(rank - urank + 1);
  shape_r[0] = size;
  for (size_t i = urank; i < rank; ++i) shape_r[i - urank + 1] = shape[i];

  // Reshape q and r.
  if (d_row > d_col) {
    q = internal::reshape_impl(mat_q, shape_q);
    r = internal::reshape_impl(slice(mat_r, 0, 0, size), shape_r);
  } else if (d_row < d_col) {
    q = internal::reshape_impl(slice(mat_q, 1, 0, size), shape_q);
    r = internal::reshape_impl(mat_r, shape_r);
  } else {  // d_row==d_col
    q = internal::reshape_impl(mat_q, shape_q);
    r = internal::reshape_impl(mat_r, shape_r);
  }

  return info;
}

//! Compute the eigenvalues and eigenvectors of a complex Hermitian or real
//! symmetric matrix (rank-2 tensor)
/*!
  \param[in] a Rank-2 tensor
  \param[out] w Eigenvalues
  \param[out] z Eigenvectors

  \return Information from linear-algebra library.
*/
template <typename MatrixType>
int eigh(const Tensor<MatrixType> &a, std::vector<double> &w,
         Tensor<MatrixType> &z) {
  assert(a.rank() == 2);
  const internal::UShape shape = a.internal_shape();
  assert(shape[0] == shape[1]);

  Tensor<MatrixType> a_t = internal::transpose_impl(a, internal::UAxes(0, 1), 1);

  size_t n = shape[0];
  w.resize(n);
  z = Tensor<MatrixType>(a.get_matrix_options(), internal::UShape(n, n), 1, internal::normalized);

  int info;
  info = matrix_eigh(a_t.get_matrix(), w, z.get_matrix());
  return info;
};

//! Compute only the eigenvalues of a complex Hermitian or real symmetric matrix
//! (rank-2 tensor)
/*!
  \param[in] a Rank-2 tensor
  \param[out] w Eigenvalues

  \return Information from linear-algebra library.
*/
template <typename MatrixType>
int eigh(const Tensor<MatrixType> &a, std::vector<double> &w) {
  assert(a.rank() == 2);
  const internal::UShape shape = a.internal_shape();
  assert(shape[0] == shape[1]);

  Tensor<MatrixType> a_t = internal::transpose_impl(a, internal::UAxes(0, 1), 1);

  size_t n = shape[0];
  w.resize(n);

  int info;
  info = matrix_eigh(a_t.get_matrix(), w);
  return info;
};

//! Compute the eigenvalues and eigenvectors of a complex Hermitian or real
//! symmetric tensor
/*!
  For example,
  \code
  eigh(A, Axes(0,3), Axes(1,2), w, U)
  \endcode
  calculates the following decomposition.
  \f[
  A_{abcd} = A_{(ad)(bc)} = \sum_i U_{adi} w_i (U^\dagger)_{ibc}.
  \f]

  \param[in] a A tensor
  \param[in] axes_row Axes for left singular vectors.
  \param[in] axes_col Axes for right singular vectors.
  \param[out] w Eigenvalues
  \param[out] z Tensor corresponds to Eigenvectors

  \return Information from linear-algebra library.

  \warning Input tensor should be Hermite.
*/
template <typename MatrixType>
int eigh(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
         std::vector<double> &w, Tensor<MatrixType> &z) {
  const internal::UAxes row = normalize_axes(axes_row, a.rank());
  const internal::UAxes col = normalize_axes(axes_col, a.rank());
  const internal::UAxes axes = row + col;
  assert(row.size() > 0);
  assert(col.size() > 0);

  const size_t rank = a.rank();
  const size_t urank = row.size();


  Tensor<MatrixType> a_t = internal::transpose_impl(a, axes, urank);
  const internal::UShape &shape = a_t.internal_shape();

  size_t d_row(1), d_col(1);
  for (size_t i = 0; i < urank; ++i) d_row *= shape[i];
  for (size_t i = urank; i < rank; ++i) d_col *= shape[i];
  size_t size = (d_row < d_col) ? d_row : d_col;

  assert(d_row == d_col);

  internal::UShape shape_z;
  shape_z.resize(urank + 1);
  for (size_t i = 0; i < urank; ++i) shape_z[i] = shape[i];
  shape_z[urank] = size;

  z = Tensor<MatrixType>(a.get_matrix_options(), shape_z, urank, internal::normalized);
  w.resize(size);

  int info;
  info = matrix_eigh(a_t.get_matrix(), w, z.get_matrix());
  return info;
};

//! Compute the eigenvalues of a complex Hermitian or real symmetric tensor
/*!
  \param[in] a A tensor
  \param[in] axes_row Axes for left singular vectors.
  \param[in] axes_col Axes for right singular vectors.
  \param[out] w Eigenvalues

  \return Information from linear-algebra library.

  \warning Input tensor should be Hermite.
*/
template <typename MatrixType>
int eigh(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
         std::vector<double> &w) {
  const internal::UAxes row = normalize_axes(axes_row, a.rank());
  const internal::UAxes col = normalize_axes(axes_col, a.rank());
  const internal::UAxes axes = row + col;
  assert(row.size() > 0);
  assert(col.size() > 0);

  const size_t rank = a.rank();
  const size_t urank = row.size();


  Tensor<MatrixType> a_t = internal::transpose_impl(a, axes, urank);
  const internal::UShape &shape = a_t.internal_shape();

  size_t d_row(1), d_col(1);
  for (size_t i = 0; i < urank; ++i) d_row *= shape[i];
  for (size_t i = urank; i < rank; ++i) d_col *= shape[i];
  size_t size = (d_row < d_col) ? d_row : d_col;
  w.resize(size);

  assert(d_row == d_col);

  int info;
  info = matrix_eigh(a_t.get_matrix(), w);
  return info;
};

//! Solve a generalized eigenvalue problem \f$ A \vec{v} = \lambda B \vec{v} \f$
//! for a complex Hermitian or real symmetric tensor
/*!
  \param[in] a A complex Hermitian or real symmetric tensor.
  \param[in] axes_row_a Axes of tensor \c a to be row after matricization.
  \param[in] axes_col_a Axes of tensor \c a to be column after matricization.
  \param[in] b A complex Hermitian or real symmetric definitive positive tensor.
  \param[in] axes_row_b Axes of tensor \c b to be row after matricization.
  \param[in] axes_col_b Axes of tensor \c b to be column after matricization.
  \param[out] w Eigenvalues
  \param[out] z Tensor corresponds to Eigenvectors

  \return Information from linear-algebra library.

  For example,
  \code
  eigh(A, Axes(0,3), Axes(1,2), B, Axes(1, 3), Axes(2, 0), w, U)
  \endcode
  solve a generalized eigenvalue problem
  \f[
  \sum_{bc} A_{abcd} U_{bck} = \sum_{bc} B_{cabd} U_{bck} w_k.
  \f]
  In the matricized representation, it is written as
  \f[
  \sum_{bc} A'_{(ad)(bc)} U'_{(bc)(k)} = \sum_{bc} B_{(ad)(bc)} U'_{(bc)(k)}
  w_k, \f] where \f$ A \f$ and \f$ B \f$ are matricized as \f$ A_{abcd} =
  A'_{(ad)(bc)} \f$ and \f$ B_{cabd} = B'_{(ad)(bc)} \f$.

  \warning The matricies obtained by \c a and \c b should be square and have the
  same size.

  \note The shape of \c z is determined by \c axes_col_a.
*/
template <typename MatrixType>
int eigh(const Tensor<MatrixType> &a, const Axes &axes_row_a,
         const Axes &axes_col_a, const Tensor<MatrixType> &b,
         const Axes &axes_row_b, const Axes &axes_col_b, std::vector<double> &w,
         Tensor<MatrixType> &z) {
  const internal::UAxes row_a = normalize_axes(axes_row_a, a.rank());
  const internal::UAxes col_a = normalize_axes(axes_col_a, a.rank());
  const internal::UAxes axes_a = row_a + col_a;
  const internal::UAxes row_b = normalize_axes(axes_row_b, b.rank());
  const internal::UAxes col_b = normalize_axes(axes_col_b, b.rank());
  const internal::UAxes axes_b = row_b + col_b;
  assert(row_a.size() > 0);
  assert(col_a.size() > 0);
  assert(row_b.size() > 0);
  assert(col_b.size() > 0);

  const size_t rank_a = a.rank();
  const size_t rank_b = b.rank();
  const size_t urank_a = row_a.size();
  const size_t urank_b = row_b.size();
  Tensor<MatrixType> a_t = internal::transpose_impl(a, axes_a, urank_a);
  Tensor<MatrixType> b_t = internal::transpose_impl(b, axes_b, urank_b);
  const internal::UShape &shape_a = a_t.internal_shape();
  const internal::UShape &shape_b = b_t.internal_shape();
  size_t d_row_a(1), d_col_a(1);
  size_t d_row_b(1), d_col_b(1);
  for (size_t i = 0; i < urank_a; ++i) d_row_a *= shape_a[i];
  for (size_t i = 0; i < urank_b; ++i) d_row_b *= shape_b[i];
  for (size_t i = urank_a; i < rank_a; ++i) d_col_a *= shape_a[i];
  for (size_t i = urank_b; i < rank_b; ++i) d_col_b *= shape_b[i];

  assert(d_row_a == d_col_a);
  assert(d_row_b == d_col_b);
  assert(d_row_a == d_row_b);
  size_t size = d_row_a;

  internal::UShape shape_z;
  shape_z.resize(rank_a - urank_a + 1);
  for (size_t i = urank_a; i < rank_a; ++i) shape_z[i - urank_a] = shape_a[i];
  shape_z[rank_a - urank_a] = size;

  z = Tensor<MatrixType>(a.get_matrix_options(), shape_z, urank_a, internal::normalized);
  w.resize(size);

  int info;
  info = matrix_eigh(a_t.get_matrix(), b_t.get_matrix(), w, z.get_matrix());

  return info;
};

//! Compute the eigenvalues and eigenvectors of a general matrix (rank-2 tensor)
/*!
  \param[in] a Rank-2 tensor
  \param[out] w Eigenvalues
  \param[out] z Eigenvectors

  \return Information from linear-algebra library.
  \warning This function may require huge memory because it uses LAPACK routines.
*/
template <typename MatrixType>
int eig(const Tensor<MatrixType> &a, std::vector<complex> &w,
        typename Tensor<MatrixType>::template rebind<complex> &z) {
  assert(a.rank() == 2);
  const internal::UShape shape = a.internal_shape();
  assert(shape[0] == shape[1]);

  Tensor<lapack::Matrix<typename MatrixType::value_type>> a_t = internal::transpose_impl(a, internal::UAxes(0, 1), 1).gather();

  size_t n = shape[0];
  w.resize(n);

  // A LAPACK tensor has no communicator: use the default LAPACK options.
  Tensor<lapack::Matrix<complex>> z_t(lapack::Matrix<complex>::options_type(), internal::UShape(n, n), 1,
                                      internal::normalized);

  int info;
  info = matrix_eig(a_t.get_matrix(), w, z_t.get_matrix());

  z = typename Tensor<MatrixType>::template rebind<complex>(z_t, a.get_matrix_options());

  return info;
};

//! Compute only the eigenvalues of a general matrix (rank-2 tensor)
/*!
  \param[in] a Rank-2 tensor
  \param[out] w Eigenvalues

  \return Information from linear-algebra library.
  \warning This function may require huge memory because it uses LAPACK routines.
*/
template <typename MatrixType>
int eig(const Tensor<MatrixType> &a, std::vector<complex> &w) {
  assert(a.rank() == 2);
  const internal::UShape shape = a.internal_shape();
  assert(shape[0] == shape[1]);

  Tensor<lapack::Matrix<typename MatrixType::value_type>> a_t = internal::transpose_impl(a, internal::UAxes(0, 1), 1).gather();

  size_t n = shape[0];
  w.resize(n);

  int info;
  info = matrix_eig(a_t.get_matrix(), w);
  return info;
};

//! Compute the eigenvalues and eigenvectors of a general tensor
/*!
  For example,
  \code
  eig(A, Axes(0,3), Axes(1,2), w, U)
  \endcode
  calculates the following decomposition.
  \f[
  A_{abcd} = A_{(ad)(bc)} = \sum_i U_{adi} w_i (U^\dagger)_{ibc}.
  \f]

  \param[in] a A tensor
  \param[in] axes_row Axes for left singular vectors.
  \param[in] axes_col Axes for right singular vectors.
  \param[out] w Eigenvalues
  \param[out] z Tensor corresponds to Eigenvectors

  \return Information from linear-algebra library.

  \warning This function may require huge memory because it uses LAPACK routines.
*/
template <typename MatrixType>
int eig(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
        std::vector<complex> &w, typename Tensor<MatrixType>::template rebind<complex> &z) {
  const internal::UAxes row = normalize_axes(axes_row, a.rank());
  const internal::UAxes col = normalize_axes(axes_col, a.rank());
  const internal::UAxes axes = row + col;
  assert(row.size() > 0);
  assert(col.size() > 0);

  const size_t rank = a.rank();
  const size_t urank = row.size();


  Tensor<lapack::Matrix<typename MatrixType::value_type>> a_t = internal::transpose_impl(a, axes, urank).gather();
  const internal::UShape &shape = a_t.internal_shape();

  size_t d_row(1), d_col(1);
  for (size_t i = 0; i < urank; ++i) d_row *= shape[i];
  for (size_t i = urank; i < rank; ++i) d_col *= shape[i];
  size_t size = (d_row < d_col) ? d_row : d_col;

  assert(d_row == d_col);

  internal::UShape shape_z;
  shape_z.resize(urank + 1);
  for (size_t i = 0; i < urank; ++i) shape_z[i] = shape[i];
  shape_z[urank] = size;

  // A LAPACK tensor has no communicator: use the default LAPACK options.
  Tensor<lapack::Matrix<complex>> z_t(lapack::Matrix<complex>::options_type(), shape_z, urank,
                                      internal::normalized);

  w.resize(size);

  int info;
  info = matrix_eig(a_t.get_matrix(), w, z_t.get_matrix());

  z = typename Tensor<MatrixType>::template rebind<complex>(z_t, a.get_matrix_options());

  return info;
};

//! Compute the eigenvalues of a general tensor
/*!
  \param[in] a A tensor
  \param[in] axes_row Axes for left singular vectors.
  \param[in] axes_col Axes for right singular vectors.
  \param[out] w Eigenvalues

  \return Information from linear-algebra library.

  \warning This function may require huge memory because it uses LAPACK routines.
*/
template <typename MatrixType>
int eig(const Tensor<MatrixType> &a, const Axes &axes_row, const Axes &axes_col,
        std::vector<complex> &w) {
  const internal::UAxes row = normalize_axes(axes_row, a.rank());
  const internal::UAxes col = normalize_axes(axes_col, a.rank());
  const internal::UAxes axes = row + col;
  assert(row.size() > 0);
  assert(col.size() > 0);

  const size_t rank = a.rank();
  const size_t urank = row.size();


  Tensor<lapack::Matrix<typename MatrixType::value_type>> a_t = internal::transpose_impl(a, axes, urank).gather();
  const internal::UShape &shape = a_t.internal_shape();

  size_t d_row(1), d_col(1);
  for (size_t i = 0; i < urank; ++i) d_row *= shape[i];
  for (size_t i = urank; i < rank; ++i) d_col *= shape[i];
  size_t size = (d_row < d_col) ? d_row : d_col;
  w.resize(size);

  assert(d_row == d_col);

  int info;
  info = matrix_eig(a_t.get_matrix(), w);
  return info;
};


//! Solve linear equation \f$ A\vec{x}=\vec{b}\f$.
/*!
  \param[in] a The coefficient square matrix A.
  \param[in] b (global) The right hand side vector \f$ \vec{b}\f$.
  \param[out] x (global) The solution \f$ \vec{x}\f$.

  \return Information from linear-algebra library.
*/
template <typename MatrixType>
int solve(const Tensor<MatrixType> &a, const std::vector<typename MatrixType::value_type> &b,
          std::vector<typename MatrixType::value_type> &x) {
  assert(a.rank() == 2);
  assert(a.internal_shape()[0] == a.internal_shape()[1]);
  assert(a.internal_shape()[0] == b.size());

  Tensor<MatrixType> x_t;
  int info;
  info = solve(a, from_vector<Tensor<MatrixType>>(b, a.get_matrix_options()), x_t, Axes(0), Axes(1),
               Axes(0), Axes());
  x = x_t.flatten();

  return info;
};

//! Solve linear equation \f$ AX=B\f$.
/*!
  \param[in] a The coefficient matrix A. a.shape() = (M,M)
  \param[in] b The right hand side matrix or vector B. b.shape() = (M,N) or (M)
  \param[out] x The solution X. Returned shape is identical to b.

  \return Information from linear-algebra library.
*/
template <typename MatrixType>
int solve(const Tensor<MatrixType> &a, const Tensor<MatrixType> &b,
          Tensor<MatrixType> &x) {
  assert(a.rank() == 2);
  assert(b.rank() == 2 || b.rank() == 1);
  assert(a.internal_shape()[0] == a.internal_shape()[1]);
  assert(a.internal_shape()[0] == b.internal_shape()[0]);
  int info;

  if (b.rank() == 2) {
    info = solve(a, b, x, Axes(0), Axes(1), Axes(0), Axes(1));
  } else {
    info = solve(a, b, x, Axes(0), Axes(1), Axes(0), Axes());
  }

  return info;
};

//! Solve linear equation \f$ AX=B\f$.
/*!
  \param[in] a The coefficient tensor A, which is a square matrix after
  matricization. \param[in] b The right hand side tensor B. \param[out] x The
  solution X. \param[in] axes_row_a Axes in A to reorder to the left. \param[in]
  axes_col_a Axes in A to reorder to the right. \param[in] axes_row_b Axes in B
  to reorder to the left. \param[in] axes_col_b Axes in B to reorder to the
  right.

  \return Information from linear-algebra library.

  The last four arguments define the way of matricization of tensors, A and B.
  The order of axes in solution X is deterimined by \c axes_col_a and \c
  axes_col_b.

  An equation \f$ \sum_{ik} A_{ijkl}X_{ikm} = B_{mlj} \f$ can be solved by
  \code
  solve(A,B,X,Axes(1,3),Axes(0,2),Axes(2,1),Axes(0)),
  \endcode
  where the equation after reordering is written as
  \f$\sum_{ik} A'_{(jl),(ik)}X_{(ik),(m)} = B'_{(jl),(m)} \f$.

  The length of \c axes_col_b may be zero. For example,
  \code
  solve(A,B,X,Axes(0,1),Axes(2,3),Axes(0,1),Axes()),
  \endcode
  solves \f$ \sum_{kl} A_{ijkl} X_{kl} = B_{ij} \f$.
*/
template <typename MatrixType>
int solve(const Tensor<MatrixType> &a, const Tensor<MatrixType> &b,
          Tensor<MatrixType> &x, const Axes &axes_row_a, const Axes &axes_col_a,
          const Axes &axes_row_b, const Axes &axes_col_b) {
  const internal::UAxes row_a = normalize_axes(axes_row_a, a.rank());
  const internal::UAxes col_a = normalize_axes(axes_col_a, a.rank());
  const internal::UAxes axes_a = row_a + col_a;
  const internal::UAxes row_b = normalize_axes(axes_row_b, b.rank());
  const internal::UAxes col_b = normalize_axes(axes_col_b, b.rank());
  const internal::UAxes axes_b = row_b + col_b;
  assert(a.rank() == row_a.size() + col_a.size());
  assert(b.rank() == row_b.size() + col_b.size());
  assert(row_a.size() > 0);
  assert(col_a.size() > 0);
  assert(row_b.size() > 0);
  assert(col_b.size() >= 0);

  // size_t rank_a = a.rank();
  // size_t rank_b = b.rank();
  size_t rank_row_a = row_a.size();
  size_t rank_col_a = col_a.size();
  size_t rank_row_b = row_b.size();
  size_t rank_col_b = col_b.size();

  Tensor<MatrixType> a_t = internal::transpose_impl(a, axes_a, rank_row_a);
  Tensor<MatrixType> b_t = internal::transpose_impl(b, axes_b, rank_row_b);
  const internal::UShape &shape_a = a_t.internal_shape();
  const internal::UShape &shape_b = b_t.internal_shape();

  assert(debug::check_square(shape_a, rank_row_a));

  internal::UShape shape_x;
  shape_x.resize(rank_col_a + rank_col_b);
  for (size_t i = 0; i < rank_col_a; ++i) shape_x[i] = shape_a[i + rank_row_a];
  for (size_t i = 0; i < rank_col_b; ++i)
    shape_x[i + rank_col_a] = shape_b[i + rank_row_b];

  int info;
  info = matrix_solve(a_t.get_matrix(), b_t.get_matrix());
  x = internal::reshape_impl(b_t, shape_x);
  return info;
};

//! Unary plus
template <typename MatrixType>
inline Tensor<MatrixType> operator+(Tensor<MatrixType> rhs) {
  return rhs;
}
//! Unary minus
template <typename MatrixType>
inline Tensor<MatrixType> operator-(Tensor<MatrixType> rhs) {
  return (rhs *= -1.0);
}
//! Addition
template <typename MatrixType>
inline Tensor<MatrixType> operator+(Tensor<MatrixType> lhs,
                                   const Tensor<MatrixType> &rhs) {
  return (lhs += rhs);
}
//! Subtraction
template <typename MatrixType>
inline Tensor<MatrixType> operator-(Tensor<MatrixType> lhs,
                                   const Tensor<MatrixType> &rhs) {
  return (lhs -= rhs);
}
//! Tensor-scalar multiplication
template <typename MatrixType, typename D>
inline Tensor<MatrixType> operator*(Tensor<MatrixType> lhs, D rhs) {
  return (lhs *= rhs);
}
//! Scalar division
template <typename MatrixType, typename D>
inline Tensor<MatrixType> operator/(Tensor<MatrixType> lhs, D rhs) {
  return (lhs /= rhs);
}
//! Scalar-tensor multiplication
template <typename MatrixType, typename D>
inline Tensor<MatrixType> operator*(D lhs, Tensor<MatrixType> rhs) {
  return (rhs *= lhs);
}

//! Return the maximum element. For complex, same as max_abs().
template <typename MatrixType>
inline double max(const Tensor<MatrixType> &t) {
  return max(t.get_matrix());
}
//! Return the minimum element. For complex, same as min_abs().
template <typename MatrixType>
inline double min(const Tensor<MatrixType> &t) {
  return min(t.get_matrix());
}
//! Return maximum of the absolute value of an element.
template <typename MatrixType>
inline double max_abs(const Tensor<MatrixType> &t) {
  return max_abs(t.get_matrix());
}
//! Return minimum of the absolute value of an element.
template <typename MatrixType>
inline double min_abs(const Tensor<MatrixType> &t) {
  return min_abs(t.get_matrix());
}

//! \cond
template <typename MatrixType>
inline Tensor<MatrixType> sqrt(Tensor<MatrixType> t) {
  using value_type = typename MatrixType::value_type;
  if constexpr (std::is_same_v<value_type, double>) {
    return t.map(static_cast<double (*)(double)>(&std::sqrt));
  } else {
    return t.map(static_cast<complex (*)(const complex &)>(&std::sqrt));
  }
}
template <typename MatrixType>
inline Tensor<MatrixType> conj(Tensor<MatrixType> t) {
  using value_type = typename MatrixType::value_type;
  if constexpr (std::is_same_v<value_type, double>) {
    return t;
  } else {
    return t.map(static_cast<complex (*)(const complex &)>(&std::conj));
  }
}
//! \endcond

//! Output elements of tensor in numpy style
/*!
  \param[out] out Output stream.
  \param[in] t Tensor to be output.
*/
template <typename MatrixType>
std::ostream &operator<<(std::ostream &out, const Tensor<MatrixType> &t) {
  std::size_t dim = t.ndim();
  if (t.get_comm_size() == 1) {
    std::size_t size = t.local_size();
    const internal::UShape &shape = t.internal_shape();
    std::vector<std::size_t> accum(dim + 1, 1);
    for (size_t d = dim; d != 0; --d) accum[d - 1] = accum[d] * shape[d - 1];

    Index idx;
    idx.resize(dim);
    for (size_t i = 0; i < size; ++i) {
      for (size_t d = 0; d < dim; ++d) {
        idx[d] = static_cast<std::ptrdiff_t>((i % accum[d]) / accum[d + 1]);
      }
      if (idx[dim - 1] == 0) {
        size_t count = 0;
        for (size_t d = dim; d != 0 && idx[d - 1] == 0; --d) ++count;
        for (size_t i = 0; i < dim - count; ++i) out << ' ';
        for (size_t i = 0; i < count; ++i) out << '[';
      }

      using value_type = typename MatrixType::value_type;
      value_type val;
      t.get_value(idx, val);
      out << ' ' << val << ' ';

      if (static_cast<size_t>(idx[dim - 1]) == shape[dim - 1] - 1) {
        size_t count = 0;
        for (size_t d = dim; d != 0 && static_cast<size_t>(idx[d - 1]) == shape[d - 1] - 1; --d) ++count;
        for (size_t i = 0; i < count; ++i) out << ']';
        if (count < dim) {
          for (size_t i = 0; i < count; ++i) out << '\n';
        } else {
          out << '\n';
        }
      }
    }
  } else {
    if (t.get_comm_rank() == 0) {
      for (size_t d = 0; d < dim; ++d) out << '[';
      out << " distributed tensor ... ";
      for (size_t d = 0; d < dim; ++d) out << ']';
      out << '\n';
    }
  }
  return out;
}

/* ---------- creation helpers ---------- */

//! Tensor of zeros with the shape, upper rank and options of \c t.
/*!
  \tparam D Value type of the result; \c void (default) keeps that of \c t.
  \note The internal axes permutation of \c t is not inherited.
*/
template <typename D, typename MatrixType>
internal::like_t<D, MatrixType> zeros_like(const Tensor<MatrixType> &t) {
  return full_like<D>(t, 0);
}

//! Tensor of zeros of shape \c shape with the options of \c t.
/*! Upper rank is set to <tt>shape.size()/2</tt>. */
template <typename D, typename MatrixType>
internal::like_t<D, MatrixType> zeros_like(const Tensor<MatrixType> &t,
                                           const Shape &shape) {
  return full_like<D>(t, 0, shape);
}

//! Tensor of ones with the shape, upper rank and options of \c t.
template <typename D, typename MatrixType>
internal::like_t<D, MatrixType> ones_like(const Tensor<MatrixType> &t) {
  return full_like<D>(t, 1);
}

//! Tensor of ones of shape \c shape with the options of \c t.
/*! Upper rank is set to <tt>shape.size()/2</tt>. */
template <typename D, typename MatrixType>
internal::like_t<D, MatrixType> ones_like(const Tensor<MatrixType> &t,
                                          const Shape &shape) {
  return full_like<D>(t, 1, shape);
}

//! Tensor filled with \c value, with the shape, upper rank and options of \c t.
/*!
  \param value Converted implicitly to the value type of the result.
  \note The internal axes permutation of \c t is not inherited.
*/
template <typename D, typename MatrixType, typename V>
internal::like_t<D, MatrixType> full_like(const Tensor<MatrixType> &t,
                                          const V &value) {
  using R = internal::like_t<D, MatrixType>;
  const typename R::value_type v = value;
  R r(t.shape(), UpperRank(t.get_upper_rank()), t.get_matrix_options());
  r = v;
  return r;
}

//! Tensor of shape \c shape filled with \c value, with the options of \c t.
/*! Upper rank is set to <tt>shape.size()/2</tt>. */
template <typename D, typename MatrixType, typename V>
internal::like_t<D, MatrixType> full_like(const Tensor<MatrixType> &t,
                                          const V &value, const Shape &shape) {
  using R = internal::like_t<D, MatrixType>;
  const typename R::value_type v = value;
  R r(shape, t.get_matrix_options());
  r = v;
  return r;
}

//! Rank-1 tensor from a vector whose elements convert implicitly.
/*!
  Usage: <tt>from_vector<DTensor>(std::vector<int>{1, 2, 3})</tt>.
  \attention It is assumed that all processes have the same data.
*/
template <typename TensorType, typename U, typename>
TensorType from_vector(const std::vector<U> &v,
                       const typename TensorType::options_type &opts) {
  const std::vector<typename TensorType::value_type> w(v.begin(), v.end());
  return from_vector<TensorType>(w, opts);
}

//! Rank-1 tensor of length <tt>v.size()</tt> with upper rank 0.
/*!
  Usage: <tt>from_vector<DTensor>({1.0, 2.0, 3.0})</tt>. Use reshape() for
  higher ranks.
  \attention It is assumed that all processes have the same data.
*/
template <typename TensorType>
TensorType from_vector(const std::vector<typename TensorType::value_type> &v,
                       const typename TensorType::options_type &opts) {
  TensorType t(Shape(v.size()), UpperRank(0), opts);
  const size_t n = t.local_size();
  internal::UIndex idx;
  idx.resize(1);
  for (size_t i = 0; i < n; ++i) {
    t.global_index_fast(i, idx);
    t[i] = v[idx[0]];
  }
  return t;
}

}  // namespace mptensor

#endif  // _TENSOR_IMPL_HPP_
