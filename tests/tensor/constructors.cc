#include <stdexcept>

#include <gtest/gtest.h>

#include "tensor_types.hpp"
#include "test_functions.hpp"

namespace mptensor_test {
namespace {

template <typename TensorType>
class NewConstructors : public ::testing::Test {
 protected:
  using O = typename TensorType::options_type;
  const O opts = O::with_comm(mpi::comm_world());
};
TYPED_TEST_SUITE(NewConstructors, TensorTypes, TensorTypeNames);

TYPED_TEST(NewConstructors, ShapeOnly) {
  const TypeParam A(Shape(2, 3));
  EXPECT_EQ(A.shape(), Shape(2, 3));
  EXPECT_EQ(A.get_upper_rank(), 1u);
  EXPECT_EQ(A.get_comm(), mpi::comm_world());
}

TYPED_TEST(NewConstructors, ShapeUpperRank) {
  const TypeParam A(Shape(2, 3, 4), UpperRank(2));
  EXPECT_EQ(A.shape(), Shape(2, 3, 4));
  EXPECT_EQ(A.get_upper_rank(), 2u);
}

TYPED_TEST(NewConstructors, ShapeOptions) {
  const TypeParam A(Shape(2, 3), this->opts);
  EXPECT_EQ(A.shape(), Shape(2, 3));
  EXPECT_EQ(A.get_upper_rank(), 1u);
  EXPECT_EQ(A.get_matrix_options().comm(), this->opts.comm());
}

TYPED_TEST(NewConstructors, ShapeUpperRankOptions) {
  const TypeParam A(Shape(2, 3, 4), UpperRank(2), this->opts);
  EXPECT_EQ(A.shape(), Shape(2, 3, 4));
  EXPECT_EQ(A.get_upper_rank(), 2u);
  EXPECT_EQ(A.get_matrix_options().comm(), this->opts.comm());
}

TYPED_TEST(NewConstructors, OptionsOnly) {
  const TypeParam A(this->opts);
  EXPECT_EQ(A.rank(), 0u);
  EXPECT_EQ(A.get_matrix_options().comm(), this->opts.comm());
}

TYPED_TEST(NewConstructors, DistributeLocalTensor) {
  using T = typename TypeParam::value_type;
  Tensor<lapack::Matrix<T>> t(Shape(3, 4), UpperRank(1));
  fill_tensor(t, func2_1<T>);
  const TypeParam A(t, this->opts);
  EXPECT_EQ(A.shape(), t.shape());
  EXPECT_EQ(A.get_upper_rank(), t.get_upper_rank());
  const Shape shape = t.shape();
  const double error =
      max_error(A, [&](const Index& idx) { return func2_1<T>(idx, shape); });
  EXPECT_LT(error, kEps);
}

// UpperRank larger than the rank is rejected at run time.
TYPED_TEST(NewConstructors, UpperRankLargerThanRankThrows) {
  EXPECT_THROW(TypeParam(Shape(2, 3), UpperRank(3)), std::invalid_argument);
  EXPECT_THROW(TypeParam(Shape(2, 3), UpperRank(3), this->opts),
               std::invalid_argument);
  EXPECT_NO_THROW(TypeParam(Shape(2, 3), UpperRank(2)));
}

}  // namespace
}  // namespace mptensor_test
