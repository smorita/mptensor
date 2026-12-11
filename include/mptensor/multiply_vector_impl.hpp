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
  \file   multiply_vector_impl.hpp
  \author Satoshi Morita

  \brief  Implementation of Tensor::multiply_vector
*/

#ifndef _MPTENSOR_MULTIPLY_VECTOR_IMPL_HPP_
#define _MPTENSOR_MULTIPLY_VECTOR_IMPL_HPP_

#include <cassert>
#include <cstddef>
#include <vector>

#include "mptensor/index.hpp"
#include "mptensor/tensor.hpp"

namespace mptensor {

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

}  // namespace mptensor

#endif  // _MPTENSOR_MULTIPLY_VECTOR_IMPL_HPP_
