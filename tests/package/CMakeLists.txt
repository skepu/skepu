# A project that uses an unpacked SkePU package (SKEPU_PACKAGE) through CMake: its template program, built with the backends of SKEPU_TEST_BACKENDS.
# The tests run it on the backends of SKEPU_TEST_RUN. Configured by run.cmake.
cmake_minimum_required(VERSION 3.18)
project(skepu_package_consumer LANGUAGES CXX)

if(CUDA IN_LIST SKEPU_TEST_BACKENDS)
	enable_language(CUDA)
	# no CUDA program is run on a host without a GPU
	execute_process(COMMAND nvidia-smi -L RESULT_VARIABLE gpu OUTPUT_QUIET ERROR_QUIET)
	if(NOT gpu EQUAL 0)
		list(REMOVE_ITEM SKEPU_TEST_RUN CUDA)
	endif()
endif()
find_package(SkePU REQUIRED PATHS ${SKEPU_PACKAGE} NO_DEFAULT_PATH)
enable_testing()

function(add_runs program)
	foreach(backend ${ARGN})
		add_test(NAME ${program}_${backend} COMMAND ${launcher} $<TARGET_FILE:${program}> ${backend})
		set_tests_properties(${program}_${backend} PROPERTIES PASS_REGULAR_EXPRESSION "out = Vector\\[8\\]: 2 2 2 2 2 2 2 2")
	endforeach()
endfunction()

set(node ${SKEPU_TEST_BACKENDS})
list(REMOVE_ITEM node MPI)
if(node)
	skepu_add_executable(hello ${node} SKEPUSRC ${SKEPU_PACKAGE}/template/hello.cpp)
	add_runs(hello ${SKEPU_TEST_RUN})
endif()

# MPI is a program of its own, as it excludes CUDA
if(MPI IN_LIST SKEPU_TEST_BACKENDS)
	list(REMOVE_ITEM node CUDA)
	skepu_add_executable(hello_mpi MPI ${node} SKEPUSRC ${SKEPU_PACKAGE}/template/hello.cpp)
	if(SKEPU_TEST_MPI_RUN)
		find_package(MPI REQUIRED)
		set(launcher ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS})
		list(REMOVE_ITEM SKEPU_TEST_RUN CUDA)
		add_runs(hello_mpi ${SKEPU_TEST_RUN})
	endif()
endif()
