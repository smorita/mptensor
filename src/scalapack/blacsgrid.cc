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
  \file   blacsgrid.cc
  \author Satoshi Morita
  \date   Dec 12 2014

  \brief  BlacsGrid class
*/

#ifndef _NO_MPI

#include <mpi.h>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "mptensor/matrix/scalapack/blacsgrid.hpp"

#include "../internal.hpp"

/* BLACS */
extern "C" {
void Cblacs_pinfo(int *mypnum, int *nprocs);
void Cblacs_exit(int NotDone);
int Cblacs_pnum(int ictxt, int prow, int pcol);
int Cblacs_gridinit(int *ictxt, char *order, int nprow, int npcol);
void Cblacs_gridexit(int ictxt);
int Cblacs_gridinfo(int ictxt, int *nprow, int *npcol, int *myprow,
                    int *mypcol);
int Csys2blacs_handle(MPI_Comm comm);
MPI_Comm Cblacs2sys_handle(int ictxt);
}

namespace mptensor {
namespace scalapack {

bool BlacsGrid::is_initialized = false;

namespace {
//! MPI attribute key under which the BLACS context of a communicator is cached.
/*!
  Csys2blacs_handle() returns a system handle, not a BLACS context, so the
  context of a communicator cannot be looked up from it. Each communicator
  instead carries the context created for it as an attribute. The attribute
  disappears when the communicator is freed, so a reused handle value never
  maps to a stale grid.
*/
int context_keyval = MPI_KEYVAL_INVALID;

//! True once grids must no longer be released through BLACS: set when
//! MPI_Finalize starts (see finalize_keyval) and by BlacsGrid::exit().
bool blacs_exited = false;

//! MPI attribute key on MPI_COMM_SELF whose deletion marks the start of
//! MPI_Finalize. MPI deletes the attributes of MPI_COMM_SELF first in
//! MPI_Finalize, before those of other communicators such as MPI_COMM_WORLD.
int finalize_keyval = MPI_KEYVAL_INVALID;

int mark_finalizing(MPI_Comm, int, void *, void *) {
  blacs_exited = true;
  return MPI_SUCCESS;
}

void *encode_context(int ictxt) {
  return reinterpret_cast<void *>(static_cast<std::intptr_t>(ictxt));
}
int decode_context(void *value) {
  return static_cast<int>(reinterpret_cast<std::intptr_t>(value));
}

//! Releases the BLACS grid when its communicator is freed.
/*!
  Nothing is released
  - inside MPI_Finalize, which also deletes the attributes of communicators
    that are still alive (e.g. MPI_COMM_WORLD): BLACS is not called while MPI
    shuts down, and the process is about to end anyway;
  - if the grid no longer exists, e.g. because the program has already
    called Cblacs_exit().
*/
int delete_context(MPI_Comm, int, void *value, void *) {
  if (blacs_exited) return MPI_SUCCESS;
  const int ictxt = decode_context(value);
  int nprow = -1, npcol = -1, myprow = -1, mypcol = -1;
  Cblacs_gridinfo(ictxt, &nprow, &npcol, &myprow, &mypcol);
  if (nprow > 0) Cblacs_gridexit(ictxt);
  return MPI_SUCCESS;
}

//! The cached BLACS context of \c comm, or -1 if there is none.
int cached_context(const MPI_Comm &comm) {
  void *value = nullptr;
  int found = 0;
  MPI_Comm_get_attr(comm, context_keyval, &value, &found);
  return found ? decode_context(value) : -1;
}
}  // namespace

BlacsGrid::BlacsGrid(const MPI_Comm &comm) {
  if (!is_initialized) BlacsGrid::init();
  // After Cblacs_exit the cached contexts no longer exist; using one would
  // pass an invalid grid to ScaLAPACK.
  if (blacs_exited) {
    throw std::logic_error(
        "mptensor is used after mptensor::finalize() or MPI_Finalize()");
  }
  int mpisize;
  int dims[2] = {0, 0};
  MPI_Comm_size(comm, &mpisize);
  MPI_Dims_create(mpisize, 2, dims);
  init_grid(comm, dims[0], dims[1]);
}

void BlacsGrid::init_grid(const MPI_Comm &newComm, int nr, int nc) {
  comm = newComm;
  ictxt = cached_context(comm);
  if (ictxt < 0) {
    // First grid on this communicator. All its processes get here together,
    // since tensors are created collectively, so the collective
    // Cblacs_gridinit is called consistently.
    ictxt = Csys2blacs_handle(comm);
    char order = 'R';
    Cblacs_gridinit(&ictxt, &order, nr, nc);
    MPI_Comm_set_attr(comm, context_keyval, encode_context(ictxt));
  }
  Cblacs_gridinfo(ictxt, &nprow, &npcol, &myprow, &mypcol);
  assert(nprow == nr && npcol == nc);

  // comm=Cblacs2sys_handle(ictxt);
  MPI_Comm_size(comm, &mpisize);
  MPI_Comm_rank(comm, &myrank);
  mypnum = Cblacs_pnum(ictxt, myprow, mypcol);

  if ((myrank != mypnum) || (myrank != myprow * npcol + mypcol)) {
    /* If a process BLACS grid is row-major ordering,
       the program does not enter here. */
    std::cerr << "grid_init: myrank= " << myrank << " myprow= " << mypnum
              << "\t"
              << "(prow, pcol) = (" << myprow << "," << mypcol << ")\n";
    assert(myrank == mypnum);
    assert(myrank == myprow * npcol + mypcol);
  }

  // pnum2mpirank.resize(mpisize);
  // mpirank2pnum.resize(mpisize);
  // MPI_Allgather(&mypnum,1,MPI_INT,mpirank2pnum.data(),1,MPI_INT,comm);
  // for(int i=0;i<mpisize;++i) {
  //   pnum2mpirank[ mpirank2pnum[i] ] = i;
  // }
}

void BlacsGrid::init() {
  // A second call would create new keyvals and lose the cached contexts.
  if (is_initialized) return;
  mpi::internal::ensure_initialized(0, nullptr);

  MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, delete_context,
                         &context_keyval, nullptr);
  MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, mark_finalizing,
                         &finalize_keyval, nullptr);
  MPI_Comm_set_attr(MPI_COMM_SELF, finalize_keyval, nullptr);

  int mypnum, nprocs;
  Cblacs_pinfo(&mypnum, &nprocs);
  // No grid is created here, not even for MPI_COMM_WORLD: the first matrix
  // may live on a communicator that excludes some ranks, and creating a grid
  // is collective. init_grid() creates each grid on first use.
  // Runs before mpi::finalize, which was registered when MPI was started.
  std::atexit(BlacsGrid::exit);

  is_initialized = true;

  return;
}

//! Exits BLACS, keeping MPI alive. MPI is finalized by mpi::finalize().
void BlacsGrid::exit() {
  if (!is_initialized || blacs_exited) return;
  int mpi_finalized;
  MPI_Finalized(&mpi_finalized);
  if (!mpi_finalized) {
    Cblacs_exit(1);
    blacs_exited = true;
  }
}

void BlacsGrid::show() const {
  std::cout << "BlacsGrid: rank= " << myrank << " ictxt= " << ictxt
            << " nprow= " << nprow << " npcol= " << npcol
            << " myprow= " << myprow << " mypcol= " << mypcol << std::endl;
}

}  // namespace scalapack
}  // namespace mptensor

#endif  // _NO_MPI
