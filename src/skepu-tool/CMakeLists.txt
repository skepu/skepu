set(LLVM_LINK_COMPONENTS Support)

add_clang_executable(skepu-tool
  skepu.cpp
  visitor.cpp
  data_structures.cpp
  code_gen.cpp
  code_gen_cl.cpp
  code_gen_cu.cpp
  code_gen_mtl.cpp
  mapreduce_cl.cpp
  mapreduce_cu.cpp
  map_cl.cpp
  map_cu.cpp
  scan_cl.cpp
  scan_cu.cpp
  reduce_cl.cpp
  reduce_cu.cpp
  mapoverlap_cl.cpp
  mapoverlap_cu.cpp
  mappool_cl.cpp
  mappool_cu.cpp
  mappairs_cl.cpp
  mappairs_cu.cpp
  mappairsreduce_cl.cpp
  mappairsreduce_cu.cpp)

# the hashes of the source files in the traces (the header sha256.hpp of external/hash-library)
target_include_directories(skepu-tool PRIVATE "${SKEPU_HASH_LIB_DIR}")

clang_target_link_libraries(skepu-tool
	PRIVATE
		clangTooling
		clangBasic
		clangAST
		clangASTMatchers)

install(TARGETS skepu-tool
	EXPORT skepu-toolTargets
	RUNTIME
	DESTINATION bin)
install(EXPORT skepu-toolTargets
	DESTINATION lib/cmake/SkePU
	NAMESPACE SkePU::)
