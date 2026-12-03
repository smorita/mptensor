// Tensors on a sub-communicator of MPI_COMM_WORLD (MPI builds only).
//
// This file is linked into test_tensor after the eigensolver tests, so these
// tests also run after other ScaLAPACK calls have created BLACS grids
// (issue #14).
#ifndef _NO_MPI

#include <cmath>
#include <vector>

#include <gtest/gtest.h>
#include <mpi.h>

#include "tensor_types.hpp"
#include "test_functions.hpp"

namespace mptensor_test {
namespace {

using LocalD = Tensor<lapack::Matrix<double>>;

//! Splits MPI_COMM_WORLD into even and odd ranks; a new communicator per test.
class SubCommunicator : public ::testing::Test {
 protected:
  void SetUp() override {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_split(MPI_COMM_WORLD, rank % 2, rank, &sub);
    MPI_Comm_size(sub, &sub_size);
    opts = TensorD::options_type::with_comm(sub);
  }
  // Every tensor of a test is destroyed before TearDown runs.
  void TearDown() override { MPI_Comm_free(&sub); }

  //! A 6x6 tensor on the sub-communicator filled with func2_1.
  TensorD make_matrix() const {
    TensorD A(Shape(6, 6), opts);
    fill_tensor(A, func2_1<double>);
    return A;
  }

  MPI_Comm sub = MPI_COMM_NULL;
  int sub_size = 0;
  TensorD::options_type opts;
};

//! Maximum over ranks of |a - b| for two local tensors of the same shape.
double max_diff(const LocalD& a, const LocalD& b) {
  double d = 0.0;
  for (size_t i = 0; i < a.local_size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
  return max_over_ranks(d, MPI_COMM_WORLD);
}

TEST_F(SubCommunicator, ReportsTheCommunicator) {
  const TensorD A(Shape(4, 4), opts);
  int cmp = MPI_UNEQUAL;
  MPI_Comm_compare(A.get_comm(), sub, &cmp);
  EXPECT_EQ(cmp, MPI_IDENT);
  EXPECT_EQ(A.get_matrix_options().comm(), sub);
  EXPECT_EQ(A.get_comm_size(), sub_size);
}

TEST_F(SubCommunicator, OperationsKeepOptions) {
  const TensorD A = make_matrix();
  EXPECT_EQ(transpose(A, Axes(1, 0)).get_matrix_options().comm(), sub);
  EXPECT_EQ(reshape(A, Shape(36)).get_matrix_options().comm(), sub);
  EXPECT_EQ(slice(A, 0, 1, 3).get_matrix_options().comm(), sub);
  EXPECT_EQ(tensordot(A, A, Axes(1), Axes(0)).get_matrix_options().comm(), sub);
  TensorD u, vt;
  std::vector<double> s;
  svd(A, u, s, vt);
  EXPECT_EQ(u.get_matrix_options().comm(), sub);
  EXPECT_EQ(vt.get_matrix_options().comm(), sub);
}

TEST_F(SubCommunicator, TensordotMatchesLocal) {
  TensorD A = make_matrix();
  TensorD C = tensordot(A, A, Axes(1), Axes(0));
  LocalD a = A.gather();
  const LocalD c = tensordot(a, a, Axes(1), Axes(0));
  EXPECT_LT(max_diff(C.gather(), c), kEps);
}

TEST_F(SubCommunicator, SvdMatchesLocal) {
  const TensorD A = make_matrix();
  std::vector<double> s, s_local;
  svd(A, s);
  TensorD B = A;
  svd(B.gather(), s_local);
  ASSERT_EQ(s.size(), s_local.size());
  for (size_t i = 0; i < s.size(); ++i) EXPECT_NEAR(s[i], s_local[i], kEps);
}

TEST_F(SubCommunicator, EighMatchesLocal) {
  TensorD A = make_matrix();
  A = A + transpose(A, Axes(1, 0));
  std::vector<double> w, w_local;
  TensorD v;
  eigh(A, w, v);
  eigh(A.gather(), w_local);
  ASSERT_EQ(w.size(), w_local.size());
  for (size_t i = 0; i < w.size(); ++i) EXPECT_NEAR(w[i], w_local[i], 1e-8);
}

TEST_F(SubCommunicator, RecreatedCommunicatorsWork) {
  // Freeing and re-creating a communicator lets MPI reuse its handle value.
  for (int k = 0; k < 3; ++k) {
    MPI_Comm c;
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_split(MPI_COMM_WORLD, (rank + k) % 2, rank, &c);
    {
      TensorD A(Shape(6, 6), TensorD::options_type::with_comm(c));
      fill_tensor(A, func2_1<double>);
      TensorD C = tensordot(A, A, Axes(1), Axes(0));
      LocalD a = A.gather();
      EXPECT_LT(max_diff(C.gather(), tensordot(a, a, Axes(1), Axes(0))), kEps);
    }
    MPI_Comm_free(&c);
  }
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
