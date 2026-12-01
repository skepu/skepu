# Unpacks the package that the test `package` made, and builds and tests the project of this directory against it.
#   -DWORK=directory     where the package is, and where it is unpacked and built
#   -DBACKENDS=a|b       SKEPU_TEST_BACKENDS of the project
#   -DRUN=a|b            SKEPU_TEST_RUN
#   -DMPI_RUN=bool       SKEPU_TEST_MPI_RUN
#   -DOPTIONS=a|b        further options of its configuration, such as the compilers
function(run)
	execute_process(COMMAND ${ARGV} RESULT_VARIABLE status)
	if(NOT status EQUAL 0)
		message(FATAL_ERROR "failed: ${ARGV}")
	endif()
endfunction()

file(REMOVE_RECURSE ${WORK}/unpacked ${WORK}/consumer)
file(MAKE_DIRECTORY ${WORK}/unpacked ${WORK}/consumer)
execute_process(COMMAND ${CMAKE_COMMAND} -E tar xzf ${WORK}/skepu-test.tar.gz WORKING_DIRECTORY ${WORK}/unpacked RESULT_VARIABLE status)
if(NOT status EQUAL 0)
	message(FATAL_ERROR "could not unpack ${WORK}/skepu-test.tar.gz")
endif()

string(REPLACE "|" "\;" backends "${BACKENDS}")
string(REPLACE "|" "\;" runs "${RUN}")
string(REPLACE "|" ";" options "${OPTIONS}")
run(${CMAKE_COMMAND} -S ${CMAKE_CURRENT_LIST_DIR} -B ${WORK}/consumer -DSKEPU_PACKAGE=${WORK}/unpacked/skepu-test
	"-DSKEPU_TEST_BACKENDS=${backends}" "-DSKEPU_TEST_RUN=${runs}" -DSKEPU_TEST_MPI_RUN=${MPI_RUN} ${options})
run(${CMAKE_COMMAND} --build ${WORK}/consumer --parallel 4)
execute_process(COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure WORKING_DIRECTORY ${WORK}/consumer RESULT_VARIABLE status)
if(NOT status EQUAL 0)
	message(FATAL_ERROR "the programs built with the package failed")
endif()
