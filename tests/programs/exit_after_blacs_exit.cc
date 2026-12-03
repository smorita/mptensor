// Calls Cblacs_exit itself before MPI_Finalize, as codes that also use
// ScaLAPACK directly often do. mptensor must not touch BLACS after that
// (issue #14).
#include <cstdio>

#include <mpi.h>
#include <mptensor/mptensor.hpp>

extern "C" void Cblacs_exit(int NotDone);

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
  Cblacs_exit(1);
  MPI_Comm_free(&sub);  // after Cblacs_exit: its grid is already gone
  MPI_Finalize();
  return 0;
}
