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
  \file   vector_ref.hpp
  \author Satoshi Morita

  \brief  Reference to a vector, for Tensor::multiply_vector
*/

#ifndef _MPTENSOR_VECTOR_REF_HPP_
#define _MPTENSOR_VECTOR_REF_HPP_

#include <functional>
#include <vector>

namespace mptensor {

//! Reference to a vector, for Tensor::multiply_vector with a list of vectors.
/*!
  Converts implicitly from an lvalue <tt>std::vector<T></tt>, so a braced
  list such as <tt>{lambda[0], lambda[1]}</tt> refers to the vectors without
  copying them. A temporary vector does not convert (compile error).
  A list built at run time is a <tt>std::vector<VectorRef<T>></tt>.
  \ingroup Tensor
*/
template <typename T>
using VectorRef = std::reference_wrapper<const std::vector<T>>;

namespace internal {
//! Element type of the multiply_vector overloads that a real tensor never uses.
struct MultiplyVectorUnused {};
}  // namespace internal

}  // namespace mptensor

#endif  // _MPTENSOR_VECTOR_REF_HPP_
