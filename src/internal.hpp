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
  \file   internal.hpp
  \brief  Functions shared by the sources of mptensor (not installed)
*/

#ifndef _MPTENSOR_SRC_INTERNAL_HPP_
#define _MPTENSOR_SRC_INTERNAL_HPP_

namespace mptensor {

#ifndef _NO_MPI
namespace mpi {
namespace internal {
//! Calls MPI_Init unless MPI is already initialized, and remembers that
//! mptensor did so; mpi::finalize() then finalizes MPI.
void ensure_initialized(int argc, char **argv);
}  // namespace internal
}  // namespace mpi
#endif

namespace internal {
//! Registers mptensor::finalize() with std::atexit, once.
void register_exit_handler();
}  // namespace internal

}  // namespace mptensor

#endif  // _MPTENSOR_SRC_INTERNAL_HPP_
