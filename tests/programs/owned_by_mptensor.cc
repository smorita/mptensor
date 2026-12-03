// mptensor initializes MPI, so mptensor finalizes it at exit. Grids on
// MPI_COMM_WORLD and on a sub-communicator that is never freed (issue #14).
#include <cstdio>

#include <mpi.h>
#include <mptensor/mptensor.hpp>

#include "exit_check.hpp"

using namespace mptensor;
using TensorD = Tensor<scalapack::Matrix<double>>;

namespace {
void use(const TensorD::options_type& opts) {
  TensorD A(Shape(6, 6), opts);
  A = 1.0;
  const TensorD C = tensordot(A, A, Axes(1), Axes(0));
}
}  // namespace

int main(int argc, char** argv) {
  expect_mpi_finalized_at_exit(true);
  mptensor::initialize(argc, argv);
  MPI_Comm sub;
  MPI_Comm_split(MPI_COMM_WORLD, mpi::rank % 2, mpi::rank, &sub);
  use(TensorD::options_type());
  use(TensorD::options_type::with_comm(sub));
  if (mpi::is_root) std::printf("done\n");
  // Neither MPI_Comm_free(&sub) nor MPI_Finalize() is called here.
  return 0;
}
