# Programs must exit cleanly whether they leave MPI_Finalize to mptensor's
# atexit handler or call Cblacs_exit themselves (issue #14). MPI builds only.
if(MPTENSOR_ENABLE_MPI)
  foreach(prog exit_without_finalize exit_after_blacs_exit)
    add_executable(test_${prog} ${prog}.cc)
    target_link_libraries(test_${prog} PRIVATE mptensor)
    foreach(np RANGE 1 4)
      set(test_name exit/${prog}_mpi000${np})
      add_test(NAME ${test_name}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_${prog}> ${MPIEXEC_POSTFLAGS})
      # A hang at exit must fail quickly.
      set_tests_properties(${test_name} PROPERTIES TIMEOUT 60)
    endforeach()
  endforeach()
endif()
