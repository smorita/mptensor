// Overload resolution of Tensor constructors (spec section 7).
#include <cstddef>
#include <stdexcept>
#include <type_traits>

#include <gtest/gtest.h>

#include "detect.hpp"
#include "tensor_types.hpp"

namespace mptensor_test {
namespace {

using LocalD = Tensor<lapack::Matrix<double>>;
using LocalC = Tensor<lapack::Matrix<complex>>;
using AllTensorTypes = ::testing::Types<TensorD, TensorC, LocalD, LocalC>;

MPTENSOR_TEST_COMPILES(FromComm, T(std::declval<typename T::comm_type>()))
MPTENSOR_TEST_COMPILES(FromDoubleBraces, T({2.5, 2}))
MPTENSOR_TEST_COMPILES(Contract02, contract(std::declval<const T&>(), 0, 2))
MPTENSOR_TEST_COMPILES(Tensordot10, tensordot(std::declval<const T&>(),
                                              std::declval<const T&>(), 1, 0))

template <typename TensorType>
class Overloads : public ::testing::Test {};
TYPED_TEST_SUITE(Overloads, AllTensorTypes);

TYPED_TEST(Overloads, StaticRules) {
  using T = TypeParam;
  static_assert(!FromComm<T>::value);
  static_assert(!FromDoubleBraces<T>::value);
  static_assert(Contract02<T>::value);
  static_assert(Tensordot10<T>::value);
  static_assert(!std::is_convertible_v<Shape, T>);
  static_assert(!std::is_convertible_v<typename T::options_type, T>);
  static_assert(std::is_constructible_v<T, typename T::comm_type, Shape>);  // deprecated
  // upper_rank only through UpperRank: Tensor(shape, comm) and
  // Tensor(shape, 1) do not compile on any platform.
  static_assert(std::is_constructible_v<T, Shape, UpperRank>);
  static_assert(!std::is_constructible_v<T, Shape, std::size_t>);
  static_assert(!std::is_constructible_v<T, Shape, int>);
  static_assert(!std::is_constructible_v<T, Shape, typename T::comm_type>);
  static_assert(!std::is_constructible_v<T, Shape, int, typename T::options_type>);
  static_assert(!std::is_convertible_v<int, UpperRank>);
}

TEST(UpperRankType, NegativeValueThrows) {
  EXPECT_EQ(UpperRank(2).value(), 2u);
  EXPECT_EQ(UpperRank(std::size_t(3)).value(), 3u);
  EXPECT_THROW(UpperRank(-1), std::out_of_range);
}

TYPED_TEST(Overloads, BracedShapes) {
  const std::size_t N = 2, M = 3, ur = 1;
  using O = typename TypeParam::options_type;
  const O opts;
  const TypeParam a({3});
  EXPECT_EQ(a.shape(), Shape(3));
  EXPECT_EQ(a.get_upper_rank(), 0u);
  EXPECT_EQ(a.get_comm(), O().comm());  // not a communicator equal to 3
  const TypeParam b({2, 3});
  EXPECT_EQ(b.shape(), Shape(2, 3));
  EXPECT_EQ(b.get_upper_rank(), 1u);
  const TypeParam c({4}, UpperRank(1));
  EXPECT_EQ(c.shape(), Shape(4));
  EXPECT_EQ(c.get_upper_rank(), 1u);
  const TypeParam d({N}, UpperRank(ur));
  EXPECT_EQ(d.shape(), Shape(2));
  EXPECT_EQ(d.get_upper_rank(), 1u);
  const TypeParam e({N, M}, UpperRank(1));
  EXPECT_EQ(e.shape(), Shape(2, 3));
  EXPECT_EQ(e.get_upper_rank(), 1u);
  const TypeParam f({N, M}, opts);
  EXPECT_EQ(f.shape(), Shape(2, 3));
  EXPECT_EQ(f.get_upper_rank(), 1u);
  const TypeParam g({N, M}, UpperRank(1), opts);
  EXPECT_EQ(g.shape(), Shape(2, 3));
  EXPECT_EQ(g.get_upper_rank(), 1u);
  const TypeParam h(opts);
  EXPECT_EQ(h.rank(), 0u);
}

}  // namespace
}  // namespace mptensor_test
