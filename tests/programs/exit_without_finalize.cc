// Leaves MPI_Finalize to mptensor's atexit handler (BlacsGrid::exit), as
// tests/legacy and many applications do. The program must exit cleanly after
// using BLACS grids on MPI_COMM_WORLD and on a sub-communicator that is never
// freed (issue #14).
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
    TensorD A(Shape(6, 6));
    TensorD B(Shape(6, 6), TensorD::options_type::with_comm(sub));
    A = 1.0;
    B = 2.0;
    const TensorD C = tensordot(A, A, Axes(1), Axes(0));
    const TensorD D = tensordot(B, B, Axes(1), Axes(0));
    if (rank == 0) std::printf("done\n");
  }
  // Neither MPI_Comm_free(&sub) nor MPI_Finalize() is called here.
  return 0;
}
