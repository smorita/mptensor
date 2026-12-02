#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "detect.hpp"
#include "tensor_types.hpp"

namespace mptensor_test {
namespace {

MPTENSOR_TEST_COMPILES(ReshapeWithInt, reshape(std::declval<const T&>(), 6))

TEST(ShapeType, NotImplicitFromOneInteger) {
  static_assert(!std::is_same_v<Shape, Index>);
  static_assert(!std::is_convertible_v<int, Shape>);
  static_assert(std::is_constructible_v<Shape, int>);
  static_assert(std::is_convertible_v<int, Axes>);
  static_assert(std::is_convertible_v<Index, Shape>);
  static_assert(!ReshapeWithInt<TensorD>::value);
  EXPECT_EQ(Shape(6), Index(6));
}

TEST(ShapeType, BracesAndVariadic) {
  const std::size_t n = 2;
  const int m = 3;
  const Shape a = {n, m};
  EXPECT_EQ(a, Shape(2, 3));
  EXPECT_EQ(Shape{4}, Index(4));
}

TEST(ShapeType, ArithmeticAndContainers) {
  const TensorD A(Shape(2, 3)), B(Shape(4));
  const Shape s = A.shape() + B.shape();
  EXPECT_EQ(s, Shape(2, 3, 4));
  std::vector<Shape> v;
  v.push_back(Shape(1, 2));
  v.push_back(A.shape());
  EXPECT_EQ(v[1], Shape(2, 3));
  static_assert(std::is_same_v<decltype(A.shape()), Shape>);
}

TEST(ShapeType, NegativeSizeStillThrows) {
  EXPECT_THROW(to_internal_shape(Shape(2, -1)), std::invalid_argument);
}

}  // namespace
}  // namespace mptensor_test
