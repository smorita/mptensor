// The first tensor of the program lives on a communicator that does not
// include every rank of MPI_COMM_WORLD. Initializing mptensor's BLACS state
// must not require the other ranks to take part (issue #14).
#include <cstdio>

#include <mpi.h>
#include <mptensor/mptensor.hpp>

using namespace mptensor;
using TensorD = Tensor<scalapack::Matrix<double>>;

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm part;
  MPI_Comm_split(MPI_COMM_WORLD, rank < 2 ? 0 : MPI_UNDEFINED, rank, &part);
  if (part != MPI_COMM_NULL) {
    {
      TensorD A(Shape(4, 4), TensorD::options_type::with_comm(part));
      A = 1.0;
      const TensorD C = tensordot(A, A, Axes(1), Axes(0));
    }
    MPI_Comm_free(&part);
  }
  MPI_Barrier(MPI_COMM_WORLD);
  {
    TensorD W(Shape(4, 4));  // MPI_COMM_WORLD afterwards
    W = 1.0;
    const TensorD C = tensordot(W, W, Axes(1), Axes(0));
  }
  if (rank == 0) std::printf("done\n");
  MPI_Finalize();
  return 0;
}
