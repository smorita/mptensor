// Initializing mptensor's BLACS state a second time, after a grid has been
// cached for a communicator, must keep that cache: tensors created before and
// after the second call share one grid.
#include <cstdio>

#include <mpi.h>
#include <mptensor/mptensor.hpp>

using namespace mptensor;
using TensorD = Tensor<scalapack::Matrix<double>>;

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm sub;
  MPI_Comm_split(MPI_COMM_WORLD, rank % 2, rank, &sub);
  {
    TensorD A(Shape(6, 6), TensorD::options_type::with_comm(sub));
    A = 1.0;
    scalapack::BlacsGrid::init();
    TensorD B(Shape(6, 6), TensorD::options_type::with_comm(sub));
    B = 2.0;
    const TensorD C = tensordot(A, B, Axes(1), Axes(0));
  }
  MPI_Comm_free(&sub);
  if (rank == 0) std::printf("done\n");
  MPI_Finalize();
  return 0;
}
