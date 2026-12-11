add_executable(test_tensor transpose.cc)
target_sources(test_tensor PRIVATE reshape.cc slice.cc set_slice.cc)
target_sources(test_tensor PRIVATE tensordot.cc contract.cc trace.cc kron.cc)
target_sources(test_tensor PRIVATE arithmetic.cc)
target_sources(test_tensor PRIVATE svd.cc qr.cc)
target_sources(test_tensor PRIVATE eigh.cc)
target_sources(test_tensor PRIVATE negative_index.cc)
target_sources(test_tensor PRIVATE multiply_vector.cc)
target_sources(test_tensor PRIVATE mpi_helpers.cc)
target_sources(test_tensor PRIVATE eig.cc)
# After the eigensolver tests: sub-communicator grids are created after other
# ScaLAPACK calls have created BLACS grids (issue #14).
target_sources(test_tensor PRIVATE sub_communicator.cc)
target_sources(test_tensor PRIVATE constructors.cc)
target_sources(test_tensor PRIVATE creation.cc overloads.cc deprecated_constructors.cc)
target_link_libraries(test_tensor PRIVATE mptensor_gtest_main)
target_compile_options(test_tensor PRIVATE -Werror=narrowing)

mptensor_add_test(tensor/test_tensor test_tensor)
