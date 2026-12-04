// The program owns MPI, ends mptensor explicitly, and only then frees a
// communicator that has a cached BLACS grid and destroys the tensors on it.
// Freeing the communicator must not call BLACS after Cblacs_exit.
#include <cstdio>

#include <mpi.h>
#include <mptensor/mptensor.hpp>

#include "exit_check.hpp"

using namespace mptensor;
using TensorD = Tensor<scalapack::Matrix<double>>;

int main(int argc, char** argv) {
  expect_mpi_finalized_at_exit(true);
  MPI_Init(&argc, &argv);
  mptensor::initialize(argc, argv);
  MPI_Comm sub;
  MPI_Comm_split(MPI_COMM_WORLD, mpi::rank % 2, mpi::rank, &sub);
  {
    TensorD A(Shape(6, 6), TensorD::options_type::with_comm(sub));
    A = 1.0;
    const TensorD C = tensordot(A, A, Axes(1), Axes(0));
    mptensor::finalize();
    MPI_Comm_free(&sub);
  }
  if (mpi::is_root) std::printf("done\n");
  MPI_Finalize();
  return 0;
}
