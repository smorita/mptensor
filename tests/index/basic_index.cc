#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <mptensor/index.hpp>

#include "detect.hpp"

namespace {

using SIndex = mptensor::BasicIndex<std::ptrdiff_t>;
using UIndex = mptensor::BasicIndex<std::size_t>;

TEST(BasicIndex, VariadicAcceptsMixedIntegerTypes) {
  const int a = 1;
  const long b = -2;
  const std::size_t c = 3;
  const std::ptrdiff_t d = -4;
  const SIndex idx(a, b, c, d);
  ASSERT_EQ(idx.size(), 4u);
  EXPECT_EQ(idx[0], 1);
  EXPECT_EQ(idx[1], -2);
  EXPECT_EQ(idx[2], 3);
  EXPECT_EQ(idx[3], -4);
}

TEST(BasicIndex, ParenthesesAndBracesAgree) {
  EXPECT_EQ(SIndex(0, 1, -1), (SIndex{0, 1, -1}));
  EXPECT_EQ(UIndex(0, 1, 2), (UIndex{0, 1, 2}));
}

TEST(BasicIndex, SingleArgumentIsLengthOne) {
  const SIndex a(3);
  const SIndex b{3};
  ASSERT_EQ(a.size(), 1u);
  EXPECT_EQ(a[0], 3);
  EXPECT_EQ(a, b);
}

// Index/Axes only: Shape is explicit from one integer (ShapeType.NotImplicitFromOneInteger).
TEST(BasicIndex, ImplicitConversionFromInteger) {
  const SIndex a = 2;
  ASSERT_EQ(a.size(), 1u);
  EXPECT_EQ(a[0], 2);
}

TEST(BasicIndex, MoreThanSixteenArguments) {
  const SIndex idx(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                   17);
  ASSERT_EQ(idx.size(), 18u);
  EXPECT_EQ(idx[17], 17);
}

TEST(BasicIndex, NegativeValueIntoUnsignedThrows) {
  EXPECT_THROW(UIndex(0, -1), std::out_of_range);
}

TEST(BasicIndex, HugeUnsignedValueIntoSignedThrows) {
  const std::size_t huge = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW((void)SIndex(huge), std::out_of_range);
  EXPECT_THROW(SIndex(0, huge), std::out_of_range);
}

TEST(BasicIndex, FromVector) {
  const std::vector<std::ptrdiff_t> v{5, -6};
  const SIndex idx(v);
  ASSERT_EQ(idx.size(), 2u);
  EXPECT_EQ(idx[1], -6);
}

enum UnscopedAxis { kAxis0, kAxis1, kAxis2 };

// Index/Axes only: Shape is explicit from one integer (ShapeType.NotImplicitFromOneInteger).
TEST(BasicIndex, AcceptsUnscopedEnums) {
  const SIndex idx(kAxis2, kAxis0);
  EXPECT_EQ(idx, SIndex(2, 0));
  const SIndex single = kAxis1;
  EXPECT_EQ(single, SIndex(1));
}

TEST(BasicIndex, FromVectorOfAnotherIntegerType) {
  const std::vector<std::size_t> v{1, 2};
  const SIndex idx(v);
  EXPECT_EQ(idx, SIndex(1, 2));
  const SIndex implicit = v;
  EXPECT_EQ(implicit, SIndex(1, 2));
  EXPECT_THROW(UIndex(std::vector<int>{0, -1}), std::out_of_range);
}

TEST(BasicIndex, PushResizeAssign) {
  UIndex idx;
  idx.push(4);
  idx.push(7);
  EXPECT_EQ(idx, UIndex(4, 7));
  idx.resize(3);
  EXPECT_EQ(idx, UIndex(4, 7, 0));
  const std::size_t raw[] = {9, 8};
  idx.assign(2, raw);
  EXPECT_EQ(idx, UIndex(9, 8));
}

TEST(BasicIndex, SortInverseConcatenate) {
  UIndex p(2, 0, 1);
  EXPECT_EQ(p.inverse_permutation(), UIndex(1, 2, 0));
  p.sort();
  EXPECT_EQ(p, UIndex(0, 1, 2));
  EXPECT_EQ(UIndex(0, 1) + UIndex(2, 3), UIndex(0, 1, 2, 3));
  SIndex s(-1, 0);
  s += SIndex(5);
  EXPECT_EQ(s, SIndex(-1, 0, 5));
}

TEST(BasicIndex, StreamFormat) {
  std::ostringstream os;
  os << SIndex(0, -1, 2) << " " << UIndex();
  EXPECT_EQ(os.str(), "[0, -1, 2] []");
}

TEST(BasicIndex, Range) {
  EXPECT_EQ(mptensor::range(3), mptensor::Index(0, 1, 2));
  EXPECT_EQ(mptensor::range(2, 4), mptensor::Index(2, 3));
  EXPECT_EQ(mptensor::range(2, 2).size(), 0u);
  EXPECT_EQ(mptensor::range(-2, 1), mptensor::Index(-2, -1, 0));
  EXPECT_EQ(mptensor::range(3, 2).size(), 0u);  // empty, as in python
  EXPECT_EQ(mptensor::range(-1).size(), 0u);
}

TEST(BasicIndex, RangeWithPositiveStep) {
  EXPECT_EQ(mptensor::range(0, 10, 3), mptensor::Index(0, 3, 6, 9));
  EXPECT_EQ(mptensor::range(1, 2, 5), mptensor::Index(1));
  EXPECT_EQ(mptensor::range(-4, 0, 2), mptensor::Index(-4, -2));
}

TEST(BasicIndex, RangeWithNegativeStep) {
  EXPECT_EQ(mptensor::range(3, -1, -1), mptensor::Index(3, 2, 1, 0));
  EXPECT_EQ(mptensor::range(-1, -5, -1), mptensor::Index(-1, -2, -3, -4));
  EXPECT_EQ(mptensor::range(5, 0, -2), mptensor::Index(5, 3, 1));
}

TEST(BasicIndex, RangeEmpty) {
  EXPECT_EQ(mptensor::range(0, 5, -1).size(), 0u);
  EXPECT_EQ(mptensor::range(5, 0, 1).size(), 0u);
  EXPECT_EQ(mptensor::range(2, 2, 3).size(), 0u);
}

TEST(BasicIndex, RangeZeroStepThrows) {
  EXPECT_THROW(mptensor::range(0, 3, 0), std::invalid_argument);
}

TEST(BasicIndex, InversePermutationRejectsNonPermutations) {
  EXPECT_THROW(UIndex(0, 3).inverse_permutation(), std::out_of_range);
  EXPECT_THROW(SIndex(-1, 0).inverse_permutation(), std::out_of_range);
  EXPECT_THROW(UIndex(0, 0).inverse_permutation(), std::invalid_argument);
  EXPECT_EQ(SIndex(1, 2, 0).inverse_permutation(), SIndex(2, 0, 1));
}

// inverse() is deprecated but must keep working until it is removed.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
TEST(BasicIndex, DeprecatedInverseMatchesInversePermutation) {
  const SIndex p(2, 0, 1);
  EXPECT_EQ(p.inverse(), p.inverse_permutation());
}
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

TEST(IndexValue, BracedListAcceptsMixedIntegerTypes) {
  const std::size_t n = 2;
  const int m = 3;
  const std::ptrdiff_t k = -1;
  const SIndex a{n, m, k};
  EXPECT_EQ(a, SIndex(2, 3, -1));
  const UIndex u{n, m};
  EXPECT_EQ(u, UIndex(2, 3));
}

TEST(IndexValue, BracedListAcceptsUnscopedEnums) {
  enum { kTwo = 2 };
  EXPECT_EQ((SIndex{kTwo, 0}), SIndex(2, 0));
}

TEST(IndexValue, OutOfRangeThrows) {
  const std::size_t huge = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW((SIndex{huge}), std::out_of_range);
  const int negative = -1;
  EXPECT_THROW((UIndex{negative}), std::out_of_range);
}

MPTENSOR_TEST_COMPILES(BracesWithDouble, T{2.5, 2})

TEST(IndexValue, FloatingPointDoesNotCompile) {
  static_assert(!BracesWithDouble<SIndex>::value);
  static_assert(BracesWithDouble<std::vector<double>>::value);  // the idiom works
}

}  // namespace
