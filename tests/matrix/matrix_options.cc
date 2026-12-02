#include <cstddef>
#include <type_traits>

#include <gtest/gtest.h>
#include <mptensor/mptensor.hpp>

namespace {

using namespace mptensor;

template <typename M>
void check_options_type() {
  using O = typename M::options_type;
  static_assert(!std::is_aggregate_v<O>);
  static_assert(!std::is_constructible_v<O, int>);
  static_assert(!std::is_constructible_v<O, typename M::comm_type>);
  static_assert(
      std::is_same_v<O, typename M::template rebind<complex>::options_type>);
  static_assert(!std::is_constructible_v<M, typename M::comm_type>);
  static_assert(!std::is_constructible_v<M, std::size_t, std::size_t>);
  static_assert(std::is_constructible_v<M, const O&>);
  static_assert(!std::is_convertible_v<O, M>);  // Matrix(options) is explicit
}

TEST(MatrixOptions, LapackTypeRules) {
  check_options_type<lapack::Matrix<double>>();
}

TEST(MatrixOptions, LapackIgnoresCommunicator) {
  using O = lapack::Matrix<double>::options_type;
  EXPECT_EQ(O::with_comm(5).comm(), 0);
  const lapack::Matrix<double> m(O::with_comm(5));
  EXPECT_EQ(m.get_comm(), 0);
  EXPECT_EQ(m.get_options().comm(), 0);
}

#ifndef _NO_MPI
TEST(MatrixOptions, ScalapackTypeRules) {
  check_options_type<scalapack::Matrix<double>>();
}

TEST(MatrixOptions, ScalapackDefaultIsWorld) {
  using O = scalapack::Matrix<double>::options_type;
  EXPECT_EQ(O().comm(), MPI_COMM_WORLD);
  EXPECT_EQ(scalapack::Matrix<double>().get_comm(), MPI_COMM_WORLD);
  const scalapack::Matrix<double> m(O::with_comm(MPI_COMM_WORLD));
  EXPECT_EQ(m.get_options().comm(), MPI_COMM_WORLD);
  EXPECT_EQ(m.get_comm(), MPI_COMM_WORLD);
}
#endif

}  // namespace
