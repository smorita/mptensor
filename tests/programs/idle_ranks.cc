// After mptensor::initialize, only ranks 0 and 1 create tensors. The other
// ranks never touch BLACS grids and must still exit cleanly.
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
  MPI_Comm part;
  MPI_Comm_split(MPI_COMM_WORLD, mpi::rank < 2 ? 0 : MPI_UNDEFINED, mpi::rank,
                 &part);
  if (part != MPI_COMM_NULL) {
    use(TensorD::options_type::with_comm(part));
    MPI_Comm_free(&part);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  if (mpi::is_root) std::printf("done\n");
  return 0;
}
