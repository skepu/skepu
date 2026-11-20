# Runs skepu-tool on a source and checks the program that it makes:
#   -DFORBID=regex   the program must not match it
#   -DREQUIRE=regex  the program must match it
# Arguments: TOOL, SOURCE, OUT (a directory for what it makes), FLAGS (the flags after --, separated by |), OPTIONS (flags of the tool before the source, as -opencl),
# FORBID, REQUIRE.
string(REPLACE "|" ";" _flags "${FLAGS}")
string(REPLACE "|" ";" _options "${OPTIONS}")
file(REMOVE_RECURSE "${OUT}")
file(MAKE_DIRECTORY "${OUT}")

execute_process(
	COMMAND "${TOOL}" ${_options} -silent -name tool_output_test -dir=${OUT} "${SOURCE}" -- ${_flags}
	RESULT_VARIABLE _status
	OUTPUT_VARIABLE _output
	ERROR_VARIABLE _errors)
if(NOT "${_status}" STREQUAL "0")
	message(FATAL_ERROR "skepu-tool was to accept ${SOURCE}, and ended with '${_status}'.\n${_output}\n${_errors}")
endif()

file(READ "${OUT}/tool_output_test.cpp" _program)
if(FORBID AND "${_program}" MATCHES "${FORBID}")
	message(FATAL_ERROR "The program that skepu-tool made from ${SOURCE} has '${FORBID}'.")
endif()
if(REQUIRE AND NOT "${_program}" MATCHES "${REQUIRE}")
	message(FATAL_ERROR "The program that skepu-tool made from ${SOURCE} has no '${REQUIRE}'.")
endif()
