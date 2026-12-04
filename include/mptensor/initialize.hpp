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
  \file   initialize.hpp
  \brief  Initialization and finalization of mptensor
*/

#ifndef _MPTENSOR_INITIALIZE_HPP_
#define _MPTENSOR_INITIALIZE_HPP_

namespace mptensor {

//! Initializes mptensor. Call it first, on every process.
/*!
  Initializes MPI unless the program has already done so, sets
  mpi::rank, mpi::size and mpi::is_root, and initializes BLACS on every
  process. Calling it more than once is harmless.

  mptensor also works without this call as long as every process takes part
  in creating the first distributed tensor (e.g. when only MPI_COMM_WORLD is
  used): BLACS is then initialized by that tensor. Calling initialize() first
  avoids this requirement.

  MPI is finalized by mptensor (at exit, or by finalize()) only if mptensor
  initialized it. A program that calls MPI_Init itself calls MPI_Finalize
  itself.

  Without MPI (\c _NO_MPI) this only sets mpi::rank, mpi::size and
  mpi::is_root.

  \param argc Number of command-line arguments, passed to MPI_Init
  \param argv Command-line arguments, passed to MPI_Init
*/
void initialize(int argc, char **argv);

//! Finalizes mptensor.
/*!
  Exits BLACS, keeping MPI alive, and then finalizes MPI if mptensor
  initialized it. The same steps run automatically at exit (BLACS and MPI
  each register their own exit handler when mptensor initializes them), so
  calling it is optional. Calling it more than once is
  harmless. mptensor must not be used after this call: creating a distributed
  tensor afterwards throws std::logic_error.
*/
void finalize();

}  // namespace mptensor

#endif  // _MPTENSOR_INITIALIZE_HPP_
