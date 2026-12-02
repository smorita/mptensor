// The deprecated comm-first constructors still work and match the new forms.
#include <vector>

#include <gtest/gtest.h>

#include "tensor_types.hpp"

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif

namespace mptensor_test {
namespace {

template <typename TensorType>
class DeprecatedConstructors : public ::testing::Test {};
TYPED_TEST_SUITE(DeprecatedConstructors, TensorTypes, TensorTypeNames);

TYPED_TEST(DeprecatedConstructors, MatchNewForms) {
  using O = typename TypeParam::options_type;
  using V = typename TypeParam::value_type;
  const auto comm = mpi::comm_world();

  const TypeParam a(comm, Shape(2, 3, 4), 2);
  const TypeParam b(Shape(2, 3, 4), UpperRank(2), O::with_comm(comm));
  EXPECT_EQ(a.shape(), b.shape());
  EXPECT_EQ(a.get_upper_rank(), b.get_upper_rank());
  EXPECT_EQ(a.get_comm(), b.get_comm());
  EXPECT_EQ(a.local_size(), b.local_size());

  const TypeParam c(comm, Shape(2, 3));
  EXPECT_EQ(c.shape(), Shape(2, 3));
  EXPECT_EQ(c.get_upper_rank(), 1u);

  TypeParam v(comm, std::vector<V>{V(1), V(2)});
  EXPECT_EQ(v.shape(), Shape(2));
  EXPECT_EQ(v.get_upper_rank(), 0u);
  EXPECT_EQ(v.flatten(), (std::vector<V>{V(1), V(2)}));

  Tensor<lapack::Matrix<V>> t(Shape(2, 2));
  t = V(3);
  TypeParam d(comm, t);
  EXPECT_EQ(d.shape(), Shape(2, 2));
  EXPECT_EQ(d.flatten(), std::vector<V>(4, V(3)));
}

}  // namespace
}  // namespace mptensor_test

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
