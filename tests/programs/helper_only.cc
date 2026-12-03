// Only the MPI helper is called; BLACS is initialized lazily by the first
// tensor, and mptensor still finalizes the MPI it started.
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
  mpi::initialize(argc, argv);
  use(TensorD::options_type());
  if (mpi::is_root) std::printf("done\n");
  return 0;
}
