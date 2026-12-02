#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "detect.hpp"
#include "tensor_types.hpp"

namespace mptensor_test {
namespace {

//! True on every rank iff every local element equals \c v.
template <typename TensorType, typename V>
bool all_equal(const TensorType& t, const V& v) {
  for (std::size_t i = 0; i < t.local_size(); ++i) {
    if (t[i] != typename TensorType::value_type(v)) return false;
  }
  return true;
}

template <typename TensorType>
class CreationHelpers : public ::testing::Test {};
TYPED_TEST_SUITE(CreationHelpers, TensorTypes, TensorTypeNames);

TYPED_TEST(CreationHelpers, ZerosLikeInheritsEverything) {
  TypeParam A(Shape(2, 3, 4), UpperRank(2));
  A = 5.0;
  const auto Z = zeros_like(A);
  static_assert(std::is_same_v<std::decay_t<decltype(Z)>, TypeParam>);
  EXPECT_EQ(Z.shape(), Shape(2, 3, 4));
  EXPECT_EQ(Z.get_upper_rank(), 2u);
  EXPECT_EQ(Z.get_matrix_options().comm(), A.get_matrix_options().comm());
  EXPECT_TRUE(all_equal(Z, 0.0));
}

TYPED_TEST(CreationHelpers, OnesLikeWithShape) {
  const TypeParam A(Shape(2, 3, 4), UpperRank(1));
  const auto O = ones_like(A, Shape(5, 6, 7, 8));
  EXPECT_EQ(O.shape(), Shape(5, 6, 7, 8));
  EXPECT_EQ(O.get_upper_rank(), 2u);
  EXPECT_TRUE(all_equal(O, 1.0));
  const auto P = ones_like(A);
  EXPECT_EQ(P.get_upper_rank(), 1u);
  EXPECT_TRUE(all_equal(P, 1.0));
}

TYPED_TEST(CreationHelpers, BracedShapeArgument) {
  const TypeParam A(Shape(4));
  const auto Z = zeros_like(A, {2, 3});
  EXPECT_EQ(Z.shape(), Shape(2, 3));
  const auto W = zeros_like<complex>(A, {2, 3});
  static_assert(std::is_same_v<std::decay_t<decltype(W)>, TensorC>);
  EXPECT_EQ(W.shape(), Shape(2, 3));
}

TYPED_TEST(CreationHelpers, FullLikeValue) {
  const TypeParam A(Shape(2, 3));
  const auto F = full_like(A, 2.5);
  EXPECT_EQ(F.shape(), Shape(2, 3));
  EXPECT_TRUE(all_equal(F, 2.5));
  const auto G = full_like(A, 7, Shape(3));
  EXPECT_EQ(G.shape(), Shape(3));
  EXPECT_EQ(G.get_upper_rank(), 0u);
  EXPECT_TRUE(all_equal(G, 7.0));
}

TYPED_TEST(CreationHelpers, ZerosLikeOfTransposedTensor) {
  const TypeParam A(Shape(2, 3, 4), UpperRank(1));
  const TypeParam T = transpose(A, Axes(2, 0, 1));
  const auto Z = zeros_like(T);
  EXPECT_EQ(Z.shape(), Shape(4, 2, 3));
  EXPECT_EQ(Z.get_upper_rank(), T.get_upper_rank());
  EXPECT_EQ(Z.get_axes_map(), internal::identity_axes(3));
}

TEST(CreationHelpersValueType, FullLikeChangesValueType) {
  const TensorD A(Shape(2, 2));
  const auto Z = full_like<complex>(A, 1.0);
  static_assert(std::is_same_v<std::decay_t<decltype(Z)>, TensorC>);
  EXPECT_TRUE(all_equal(Z, complex(1.0, 0.0)));
  const auto D = zeros_like<double>(A);
  static_assert(std::is_same_v<std::decay_t<decltype(D)>, TensorD>);
}

TEST(FromVector, Conversions) {
  const auto a = from_vector<TensorD>(std::vector<int>{1, 2, 3});
  const auto b = from_vector<TensorD>({1.0, 2.0, 3.0});
  const auto c = from_vector<TensorC>(std::vector<double>{1.0, 2.0});
  EXPECT_EQ(a.shape(), Shape(3));
  EXPECT_EQ(a.get_upper_rank(), 0u);
  EXPECT_EQ(TensorD(a).flatten(), (std::vector<double>{1.0, 2.0, 3.0}));
  EXPECT_EQ(TensorD(b).flatten(), (std::vector<double>{1.0, 2.0, 3.0}));
  EXPECT_EQ(c.shape(), Shape(2));
  EXPECT_EQ(TensorC(c).flatten(), (std::vector<complex>{1.0, 2.0}));
}

TEST(FromVector, UsesGivenOptions) {
  const auto opts = TensorD::options_type::with_comm(mpi::comm_world());
  const auto a = from_vector<TensorD>(std::vector<double>{1.0}, opts);
  EXPECT_EQ(a.get_matrix_options().comm(), opts.comm());
}

MPTENSOR_TEST_COMPILES(FromComplexVector, from_vector<T>(std::vector<complex>{}))

TEST(FromVector, NarrowingTypeDoesNotCompile) {
  static_assert(!FromComplexVector<TensorD>::value);
  static_assert(FromComplexVector<TensorC>::value);
}

}  // namespace
}  // namespace mptensor_test
