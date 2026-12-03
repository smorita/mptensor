// Checks, after every exit handler of mptensor has run, whether MPI has been
// finalized. Call expect_mpi_finalized_at_exit() before anything registers an
// atexit handler: handlers run in reverse order, so this check runs last.
#ifndef MPTENSOR_TESTS_PROGRAMS_EXIT_CHECK_HPP_
#define MPTENSOR_TESTS_PROGRAMS_EXIT_CHECK_HPP_

#include <cstdio>
#include <cstdlib>

#include <mpi.h>

namespace exit_check {
inline bool expect_finalized = false;

inline void check() {
  int finalized = 0;
  MPI_Finalized(&finalized);
  if ((finalized != 0) != expect_finalized) {
    std::fprintf(stderr, "exit check failed: MPI_Finalized=%d\n", finalized);
    std::_Exit(1);
  }
  // MPI is the program's own: finalize it so that the launcher is happy.
  if (!finalized) MPI_Finalize();
}
}  // namespace exit_check

//! expect_finalized: whether MPI must already be finalized when the program
//! has returned from main and mptensor's exit handlers have run.
inline void expect_mpi_finalized_at_exit(bool expect_finalized) {
  exit_check::expect_finalized = expect_finalized;
  std::atexit(exit_check::check);
}

#endif  // MPTENSOR_TESTS_PROGRAMS_EXIT_CHECK_HPP_
