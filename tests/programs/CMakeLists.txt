# Standalone MPI programs (no gtest main) that exercise how mptensor sets up
# and shuts down its BLACS state (issue #14). Each must finish cleanly; a hang
# fails after 60 s. MPI builds only.
if(MPTENSOR_ENABLE_MPI)
  foreach(prog exit_after_blacs_exit partial_first_communicator initialize_twice
               owned_by_mptensor user_owns_mpi explicit_finalize
               user_finalizes_mptensor_mpi helper_only idle_ranks
               comm_free_after_finalize use_after_finalize)
    add_executable(test_${prog} ${prog}.cc)
    target_link_libraries(test_${prog} PRIVATE mptensor)
    foreach(np RANGE 1 4)
      set(test_name programs/${prog}_mpi000${np})
      add_test(NAME ${test_name}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_${prog}> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(${test_name} PROPERTIES TIMEOUT 60)
    endforeach()
  endforeach()
endif()
