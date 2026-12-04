// Creating a tensor after mptensor::finalize() must throw std::logic_error,
// in release builds too, rather than use a BLACS context that no longer
// exists. The program owns MPI, so MPI itself is still alive here.
#include <cstdio>
#include <stdexcept>

#include <mpi.h>
#include <mptensor/mptensor.hpp>

#include "exit_check.hpp"

using namespace mptensor;
using TensorD = Tensor<scalapack::Matrix<double>>;

int main(int argc, char** argv) {
  expect_mpi_finalized_at_exit(true);
  MPI_Init(&argc, &argv);
  mptensor::initialize(argc, argv);
  {
    TensorD A(Shape(4, 4));
    A = 1.0;
  }
  mptensor::finalize();

  bool thrown = false;
  try {
    TensorD B(Shape(4, 4));
  } catch (const std::logic_error&) {
    thrown = true;
  }
  if (!thrown) std::fprintf(stderr, "no std::logic_error after finalize()\n");
  if (thrown && mpi::is_root) std::printf("done\n");
  MPI_Finalize();
  return thrown ? 0 : 1;
}
