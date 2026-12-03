# A program that leaves MPI_Finalize to mptensor's atexit handler must exit
# cleanly (issue #14). MPI builds only.
if(MPTENSOR_ENABLE_MPI)
  add_executable(test_exit_without_finalize exit_without_finalize.cc)
  target_link_libraries(test_exit_without_finalize PRIVATE mptensor)
  foreach(np RANGE 1 4)
    set(test_name exit/exit_without_finalize_mpi000${np})
    add_test(NAME ${test_name}
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
              $<TARGET_FILE:test_exit_without_finalize> ${MPIEXEC_POSTFLAGS})
    # A hang at exit must fail quickly.
    set_tests_properties(${test_name} PROPERTIES TIMEOUT 60)
  endforeach()
endif()
