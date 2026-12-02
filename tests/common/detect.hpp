#ifndef MPTENSOR_TEST_DETECT_HPP_
#define MPTENSOR_TEST_DETECT_HPP_

#include <type_traits>
#include <utility>

//! MPTENSOR_TEST_COMPILES(name, expr...): defines a trait name<T> that is true
//! iff the expression is well-formed. It may use \c T and \c std::declval.
#define MPTENSOR_TEST_COMPILES(name, ...)                                  \
  template <typename T, typename = void>                                    \
  struct name : std::false_type {};                                         \
  template <typename T>                                                     \
  struct name<T, std::void_t<decltype(__VA_ARGS__)>> : std::true_type {};

#endif  // MPTENSOR_TEST_DETECT_HPP_
