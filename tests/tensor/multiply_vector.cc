// Tests for Tensor::multiply_vector with a list of vectors and a list of axes
// (issue #19).
//
// Checked by hand, not here, because they must fail to compile:
//   - a temporary in the list: T.multiply_vector({std::vector<double>(n)}, Axes(0));
//   - mixed element types:     Tc.multiply_vector({d, z}, Axes(0, 1));
//   - a bare empty list:       T.multiply_vector({}, Axes());  (ambiguous)

#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "tensor_types.hpp"
#include "test_functions.hpp"

namespace mptensor_test {
namespace {

// Rank-5 shape, small enough to keep the tests fast.
Shape rank5_shape() { return Shape(4, 5, 6, 3, 7); }
constexpr std::size_t kVecLen = 8;  // longer than every dimension above

template <typename T>
T elem5(const Index& idx, const Shape& shape) {
  double x = 1.0;
  for (std::size_t k = 0; k < 5; ++k) x += (k + 1) * double(idx[k]) / double(shape[k]);
  if constexpr (std::is_same_v<T, double>) {
    return 1.0 / x;
  } else {
    return complex(1.0 / x, 0.5 * x);
  }
}

template <typename TensorType>
TensorType make_rank5() {
  using T = typename TensorType::value_type;
  TensorType A(rank5_shape());
  fill_tensor(A, elem5<T>);
  return A;
}

// v_k[i] = 1 + 0.25 * (k + 1) * i
template <typename T>
std::vector<std::vector<T>> make_vectors(std::size_t n) {
  std::vector<std::vector<T>> v(n, std::vector<T>(kVecLen));
  for (std::size_t k = 0; k < n; ++k)
    for (std::size_t i = 0; i < kVecLen; ++i) v[k][i] = T(1.0 + 0.25 * (k + 1) * i);
  return v;
}

template <typename TensorType>
double max_diff(const TensorType& x, const TensorType& y) {
  return max_abs(x - y);
}

template <typename TensorType>
class MultiplyVectorList : public ::testing::Test {};
TYPED_TEST_SUITE(MultiplyVectorList, TensorTypes, TensorTypeNames);

TYPED_TEST(MultiplyVectorList, MatchesFixedOverloads) {
  const TypeParam A = make_rank5<TypeParam>();
  const auto v = make_vectors<double>(4);

  TypeParam X = A, Y = A;
  X.multiply_vector({v[0]}, Axes(4));
  Y.multiply_vector(v[0], 4);
  EXPECT_EQ(max_diff(X, Y), 0.0);

  X = A, Y = A;
  X.multiply_vector({v[0], v[1]}, Axes(4, 0));
  Y.multiply_vector(v[0], 4, v[1], 0);
  EXPECT_EQ(max_diff(X, Y), 0.0);

  X = A, Y = A;
  X.multiply_vector({v[0], v[1], v[2]}, Axes(4, 0, 2));
  Y.multiply_vector(v[0], 4, v[1], 0, v[2], 2);
  EXPECT_EQ(max_diff(X, Y), 0.0);

  X = A, Y = A;
  X.multiply_vector({v[0], v[1], v[2], v[3]}, Axes(4, 0, 2, 1));
  Y.multiply_vector(v[0], 4, v[1], 0, v[2], 2, v[3], 1);
  EXPECT_EQ(max_diff(X, Y), 0.0);
}

TYPED_TEST(MultiplyVectorList, FiveVectors) {
  const TypeParam A = make_rank5<TypeParam>();
  const auto v = make_vectors<double>(5);
  TypeParam X = A, Y = A;
  X.multiply_vector({v[0], v[1], v[2], v[3], v[4]}, Axes(0, 1, 2, 3, 4));
  for (std::size_t k = 0; k < 5; ++k) Y.multiply_vector(v[k], static_cast<std::ptrdiff_t>(k));
  EXPECT_LT(max_diff(X, Y), kEps);
  EXPECT_GT(max_diff(X, A), 0.1);  // something was multiplied
}

TYPED_TEST(MultiplyVectorList, NegativeAxes) {
  const TypeParam A = make_rank5<TypeParam>();
  const auto v = make_vectors<double>(2);
  TypeParam X = A, Y = A;
  X.multiply_vector({v[0], v[1]}, Axes(-5, -1));
  Y.multiply_vector({v[0], v[1]}, Axes(0, 4));
  EXPECT_EQ(max_diff(X, Y), 0.0);
}

// The local_gauge pattern: lambda on every leg, lambda_inv on leg `connect`.
TYPED_TEST(MultiplyVectorList, RuntimeList) {
  const TypeParam A = make_rank5<TypeParam>();
  const auto lam = make_vectors<double>(4);
  std::vector<double> lam_inv(kVecLen);
  for (std::size_t i = 0; i < kVecLen; ++i) lam_inv[i] = 1.0 / (2.0 + i);

  for (std::size_t connect = 0; connect < 4; ++connect) {
    std::vector<VectorRef<double>> r(lam.begin(), lam.end());
    r[connect] = std::cref(lam_inv);
    TypeParam X = A, Y = A;
    X.multiply_vector(r, Axes(0, 1, 2, 3));
    Y.multiply_vector(connect == 0 ? lam_inv : lam[0], 0,
                      connect == 1 ? lam_inv : lam[1], 1,
                      connect == 2 ? lam_inv : lam[2], 2,
                      connect == 3 ? lam_inv : lam[3], 3);
    EXPECT_EQ(max_diff(X, Y), 0.0) << "connect = " << connect;
  }
}

TYPED_TEST(MultiplyVectorList, ValueTypeVectors) {
  using T = typename TypeParam::value_type;
  const TypeParam A = make_rank5<TypeParam>();
  auto v = make_vectors<T>(2);
  if constexpr (!std::is_same_v<T, double>) {
    for (auto& x : v[1]) x *= T(0.5, 0.25);  // a genuinely complex factor
  }
  TypeParam X = A, Y = A;
  X.multiply_vector({v[0], v[1]}, Axes(1, 3));
  Y.multiply_vector(v[0], 1, v[1], 3);
  EXPECT_EQ(max_diff(X, Y), 0.0);

  std::vector<VectorRef<T>> r(v.begin(), v.end());
  TypeParam Z = A;
  Z.multiply_vector(r, Axes(1, 3));
  EXPECT_EQ(max_diff(Z, Y), 0.0);
}

TYPED_TEST(MultiplyVectorList, RepeatedAxis) {
  const TypeParam A = make_rank5<TypeParam>();
  const auto v = make_vectors<double>(2);
  std::vector<double> vw(kVecLen);
  for (std::size_t i = 0; i < kVecLen; ++i) vw[i] = v[0][i] * v[1][i];
  TypeParam X = A, Y = A;
  X.multiply_vector({v[0], v[1]}, Axes(2, 2));
  Y.multiply_vector(vw, 2);
  EXPECT_LT(max_diff(X, Y), kEps);
}

TYPED_TEST(MultiplyVectorList, EmptyList) {
  const TypeParam A = make_rank5<TypeParam>();
  TypeParam X = A;
  const std::vector<VectorRef<double>> none;
  X.multiply_vector(none, Axes());
  EXPECT_EQ(max_diff(X, A), 0.0);
}

TYPED_TEST(MultiplyVectorList, Errors) {
  const TypeParam A = make_rank5<TypeParam>();
  const auto v = make_vectors<double>(2);
  const std::vector<double> too_short(3, 2.0);  // axis 1 has dimension 5
  TypeParam X = A;

  EXPECT_THROW(X.multiply_vector({v[0], v[1]}, Axes(0)), std::invalid_argument);
  EXPECT_THROW(X.multiply_vector({v[0], too_short}, Axes(0, 1)), std::invalid_argument);
  EXPECT_THROW(X.multiply_vector({v[0]}, Axes(5)), std::out_of_range);
  EXPECT_THROW(X.multiply_vector({v[0]}, Axes(-6)), std::out_of_range);

  EXPECT_EQ(X.shape(), A.shape());
  EXPECT_EQ(max_diff(X, A), 0.0);
}

// The new declarations must not change which overload existing calls pick.
TYPED_TEST(MultiplyVectorList, OldOverloadsUnchanged) {
  using T = typename TypeParam::value_type;
  const TypeParam A = make_rank5<TypeParam>();
  const auto v = make_vectors<double>(2);

  TypeParam X = A;
  X.multiply_vector(v[0], 2);
  TypeParam E1(rank5_shape());
  fill_tensor(E1, [&](const Index& idx, const Shape& s) {
    return elem5<T>(idx, s) * v[0][idx[2]];
  });
  EXPECT_LT(max_diff(X, E1), kEps);

  TypeParam Y = A;
  Y.multiply_vector(v[0], 1, v[1], 0);
  TypeParam E2(rank5_shape());
  fill_tensor(E2, [&](const Index& idx, const Shape& s) {
    return elem5<T>(idx, s) * v[0][idx[1]] * v[1][idx[0]];
  });
  EXPECT_LT(max_diff(Y, E2), kEps);
}

}  // namespace
}  // namespace mptensor_test
