// mptensor::initialize can be called again after the test main has called it,
// with or without MPI.
#include <gtest/gtest.h>

#include <mptensor/mptensor.hpp>

namespace mptensor_test {
namespace {

using namespace mptensor;

TEST(Initialize, IsIdempotent) {
  mptensor::initialize(0, nullptr);
  mptensor::initialize(0, nullptr);

  int world_size = 1;
#ifndef _NO_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
#endif
  EXPECT_EQ(mpi::size, world_size);
  EXPECT_GE(mpi::rank, 0);
  EXPECT_LT(mpi::rank, world_size);

  DTensor A(Shape(4, 4));
  A = 1.0;
  EXPECT_EQ(A.get_comm_size(), world_size);
}

}  // namespace
}  // namespace mptensor_test
