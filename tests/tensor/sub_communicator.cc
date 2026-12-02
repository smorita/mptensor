// Tensors on a sub-communicator of MPI_COMM_WORLD (MPI builds only).
#ifndef _NO_MPI

#include <gtest/gtest.h>
#include <mpi.h>

#include "tensor_types.hpp"

namespace mptensor_test {
namespace {

//! Splits MPI_COMM_WORLD into even and odd ranks.
/*!
  These tests run in their own executable (test_sub_communicator), and the
  communicator is created once for the suite. BlacsGrid looks up a BLACS
  context by the system handle of the communicator; after other ScaLAPACK
  calls or a freed communicator, that lookup can differ between ranks and
  grid creation on a sub-communicator hangs. This is a limitation of
  BlacsGrid, independent of the constructors tested here.
*/
class SubCommunicator : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_split(MPI_COMM_WORLD, rank % 2, rank, &sub);
    MPI_Comm_size(sub, &sub_size);
  }
  static void TearDownTestSuite() { MPI_Comm_free(&sub); }

  static MPI_Comm sub;
  static int sub_size;
  const TensorD::options_type opts = TensorD::options_type::with_comm(sub);
};
MPI_Comm SubCommunicator::sub = MPI_COMM_NULL;
int SubCommunicator::sub_size = 0;

TEST_F(SubCommunicator, ReportsTheCommunicator) {
  const TensorD A(Shape(4, 4), opts);
  int cmp = MPI_UNEQUAL;
  MPI_Comm_compare(A.get_comm(), sub, &cmp);
  EXPECT_EQ(cmp, MPI_IDENT);
  EXPECT_EQ(A.get_matrix_options().comm(), sub);
  EXPECT_EQ(A.get_comm_size(), sub_size);
}

TEST_F(SubCommunicator, OperationsKeepOptions) {
  TensorD A(Shape(4, 4), opts);
  for (size_t i = 0; i < A.local_size(); ++i) A[i] = 1.0 + static_cast<double>(i);
  EXPECT_EQ(transpose(A, Axes(1, 0)).get_matrix_options().comm(), sub);
  EXPECT_EQ(reshape(A, Shape(16)).get_matrix_options().comm(), sub);
  EXPECT_EQ(slice(A, 0, 1, 3).get_matrix_options().comm(), sub);
  // Operations that call ScaLAPACK (tensordot, svd, ...) are not tested here:
  // on a sub-communicator they abort in pdgemm with a BLACS context mismatch
  // (-1902), which already happens before this change (BlacsGrid::init_grid).
}

TEST_F(SubCommunicator, CopyKeepsOptions) {
  const TensorD A(Shape(4, 4), opts);
  const TensorD B = A;
  TensorD C;
  C = A;
  EXPECT_EQ(B.get_matrix_options().comm(), sub);
  EXPECT_EQ(C.get_matrix_options().comm(), sub);
}

TEST_F(SubCommunicator, ZerosLikeKeepsSubCommunicator) {
  const TensorD A(Shape(4, 4), opts);
  EXPECT_EQ(zeros_like(A).get_matrix_options().comm(), sub);
  EXPECT_EQ(full_like(A, 1.0, Shape(3)).get_matrix_options().comm(), sub);
}

}  // namespace
}  // namespace mptensor_test

#endif  // _NO_MPI
