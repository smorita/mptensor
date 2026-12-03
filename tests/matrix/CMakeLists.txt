add_executable(test_matrix matrix_options.cc initialize.cc)
target_link_libraries(test_matrix PRIVATE mptensor_gtest_main)

mptensor_add_test(matrix/test_matrix test_matrix)
