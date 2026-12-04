set(testname "test_all")
add_executable(${testname}
  arithmetic.cc
  contract.cc
  eigh.cc
  eigh_general.cc
  eigh_rank2.cc
  kron.cc
  mpi_tool.cc
  qr.cc
  qr_rank2.cc
  reshape.cc
  set_slice.cc
  slice.cc
  svd.cc
  tensor_test.cc
  tensordot.cc
  trace.cc
  transpose.cc
)
target_link_libraries(${testname} mptensor)

if(ENABLE_MPI)
  add_test(NAME legacy/${testname}_mpi0001
    COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${testname}>)
  add_test(NAME legacy/${testname}_mpi0004
    COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:${testname}>)
else()
  add_test(NAME legacy/${testname}_serial COMMAND $<TARGET_FILE:${testname}>)
endif()

add_subdirectory(file_io)
