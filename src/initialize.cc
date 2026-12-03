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
  \file   initialize.cc
  \brief  Initialization and finalization of mptensor
*/

#include "mptensor/initialize.hpp"

#include <cstdlib>

#include "internal.hpp"
#include "mptensor/mpi/mpi.hpp"
#ifndef _NO_MPI
#include "mptensor/matrix/scalapack/blacsgrid.hpp"
#endif

namespace mptensor {

void initialize(int argc, char **argv) {
  internal::register_exit_handler();
  mpi::initialize(argc, argv);
#ifndef _NO_MPI
  scalapack::BlacsGrid::init();
#endif
}

void finalize() {
#ifndef _NO_MPI
  scalapack::BlacsGrid::exit();
#endif
  mpi::finalize();
}

namespace internal {
namespace {
bool exit_handler_registered = false;
}  // namespace

void register_exit_handler() {
  if (exit_handler_registered) return;
  std::atexit(mptensor::finalize);
  exit_handler_registered = true;
}
}  // namespace internal

}  // namespace mptensor
