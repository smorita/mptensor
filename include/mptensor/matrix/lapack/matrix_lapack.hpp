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
  \file   matrix_lapack.hpp
  \author Satoshi Morita

  \brief  Header file for mptensor::lapack::Matrix.
*/

#ifndef _MATRIX_LAPACK_HPP_
#define _MATRIX_LAPACK_HPP_

#include <iostream>
#include <vector>
#include <string>

#include "mptensor/complex.hpp"

namespace mptensor {
inline namespace matrix {
namespace lapack {

//! \ingroup LAPACK
//! \{

//! Matrix-level settings of a LAPACK matrix.
/*!
  A LAPACK matrix is not distributed, so there is nothing to set. The class
  exists so that generic code can be written for both backends.
  Construct it with the default constructor or with_comm(); there is
  deliberately no constructor from a communicator or an integer.
*/
class MatrixOptions {
 public:
  using comm_type = int;  //!< Dummy communicator type.

  MatrixOptions() {}  // user-provided, so that this is not an aggregate
  //! Accepts and ignores \c comm, as the LAPACK backend has no communicator.
  static MatrixOptions with_comm(const comm_type& /* comm */) {
    return MatrixOptions();
  }
  //! Always 0.
  const comm_type& comm() const {
    static const comm_type dummy = 0;
    return dummy;
  }
};

template <typename C>
class Matrix {
 public:
  using value_type = C;
  using comm_type  = int;
  using options_type = MatrixOptions;

  template <typename D>
  using rebind = Matrix<D>;

  constexpr static size_t matrix_type_tag = MATRIX_TYPE_TAG_LAPACK;
  constexpr static char* matrix_type_name = (char*)"LAPACK";

  Matrix();
  explicit Matrix(const options_type& opts);

  void init(size_t n_row, size_t n_col);

  const options_type& get_options() const;
  const comm_type& get_comm() const;
  int get_comm_size() const;
  int get_comm_rank() const;

  void print_info(std::ostream&) const;

  const C& operator[](size_t i) const;
  C& operator[](size_t i);
  const C* head() const;
  C* head();

  size_t local_size() const;
  void global_index(size_t i, size_t& g_row, size_t& g_col) const;
  bool local_index(size_t g_row, size_t g_col, size_t& i) const;
  void local_position(size_t g_row, size_t g_col, int& comm_rank,
                      size_t& lindex) const;

  size_t local_row_size() const;
  size_t local_col_size() const;
  size_t local_row_index(size_t lindex) const;
  size_t local_col_index(size_t lindex) const;
  size_t global_row_index(size_t lindex_row) const;
  size_t global_col_index(size_t lindex_col) const;

  Matrix& operator+=(const Matrix& rhs);
  Matrix& operator-=(const Matrix& rhs);
  Matrix& operator*=(C rhs);
  Matrix& operator/=(C rhs);

  template <typename UnaryOperation>
  Matrix& map(UnaryOperation op);

  std::vector<C> flatten();

  void barrier() const;
  C allreduce_sum(C value) const;
  template <typename D>
  void bcast(D* buffer, int count, int root) const;

  void prep_local_to_global() const;
  void prep_global_to_local() const;

  int n_row() const;
  int n_col() const;

  void save_index(const std::string &filename) const;

 private:
  options_type opts_;  //!< Options given to the constructor.
  std::vector<C> V;  //!< Local strage.
  int comm_;         //!< Dummy variable. It is always 0.
  int n_row_;        //!< The number of rows.
  int n_col_;        //!< The number of columns.
};

//! \name Matrix operations
//! \{
template <typename C>
void replace_matrix_data(const Matrix<C>& M, const std::vector<int>& dest_rank,
                         const std::vector<size_t>& local_position,
                         Matrix<C>& M_new);
template <typename C>
void replace_matrix_data(const std::vector<C>& V,
                         const std::vector<int>& dest_rank,
                         const std::vector<size_t>& local_position,
                         Matrix<C>& M_new);
template <typename C>
void sum_matrix_data(const Matrix<C>& M, const std::vector<int>& dest_rank,
                     const std::vector<size_t>& local_position,
                     Matrix<C>& M_new);

template <typename C>
C matrix_trace(const Matrix<C>& a);

template <typename C>
double max_abs(const Matrix<C>& a);
template <typename C>
double min_abs(const Matrix<C>& a);

// The following functions are defined in matrix_lapack.cc.
template <typename C>
void matrix_product(const Matrix<C>& a, const Matrix<C>& b, Matrix<C>& c);

template <typename C>
int matrix_svd(Matrix<C>& a, Matrix<C>& u, std::vector<double>& s,
               Matrix<C>& v);

template <typename C>
int matrix_svd(Matrix<C>& a, std::vector<double>& s);

template <typename C>
int matrix_qr(Matrix<C>& a, Matrix<C>& r);

template <typename C>
int matrix_eigh(Matrix<C>& a, std::vector<double>& s, Matrix<C>& u);

template <typename C>
int matrix_eigh(Matrix<C>& a, std::vector<double>& s);

template <typename C>
int matrix_eigh(Matrix<C>& a, Matrix<C>& b, std::vector<double>& s,
                Matrix<C>& u);

template <typename C>
int matrix_eig(Matrix<C>& a, std::vector<complex>& s, Matrix<complex>& u);

template <typename C>
int matrix_eig(Matrix<C>& a, std::vector<complex>& s);

template <typename C>
int matrix_solve(Matrix<C>& a, Matrix<C>& b);

template <typename C>
double max(const Matrix<C>& a);
template <typename C>
double min(const Matrix<C>& a);
//! \}

//! \}

}  // namespace lapack
}  // inline namespace matrix
}  // namespace mptensor

#include "mptensor/matrix/lapack/matrix_lapack_impl.hpp"

#endif  // _MATRIX_LAPACK_HPP_
