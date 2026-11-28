#pragma once

#include "globals.h"

extern llvm::cl::opt<std::string> ResultName;

using SkeletonInstance = std::string;

void generateUserFunctionStruct(UserFunction &UF, std::string InstanceName, clang::SourceLocation loc);

bool transformSkeletonInvocation(const Skeleton &skeleton, std::string InstanceName, std::vector<UserFunction*> FuncArgs, std::vector<size_t> arity, clang::VarDecl *d, const InlineInstance *inlineInstance = nullptr);

std::string sourceFileHash(const std::string &path); // SHA-256 of a source file (empty if unreadable): the traces have it in header.files
std::string replaceReferencesToOtherUFs(Backend backend, UserFunction &UF, std::function<std::string(UserFunction&)> nameFunc);

// How a GPU kernel finds the slice of a slice argument
enum class SliceChoice
{
	Element,    // a Map: by the leading components of the index, or without one by the element number
	Number,     // a MapReduce to one value: the number of the slice in the whole container
	LocalNumber // a partial reduction: the number of the slice in the part of the container that the kernel has
};

// in the C that the kernel languages share
struct SliceSelection
{
	std::string declaration; // declares the position of the slice
	std::string offset;      // of its first element in the data
};

// `number`: the expression for the element or slice number; `field`: that for a field of the argument's skepu::backend::SliceShape
SliceSelection selectSlice(UserFunction &func, UserFunction::RandomAccessParam const &param, SliceChoice choice, const std::string &number,
	const std::function<std::string(const std::string &)> &field);

// CUDA generators
std::string createMapReduceKernelProgram_CU(SkeletonInstance&, UserFunction &mapFunc, UserFunction &reduceFunc, size_t arity, std::string dir);
std::string createMapKernelProgram_CU(SkeletonInstance&, UserFunction &mapFunc, size_t arity, std::string dir);
std::string createMapPool1DKernelProgram_CU(SkeletonInstance&, UserFunction &poolFunc, std::string dir);
std::string createMapPairsKernelProgram_CU(SkeletonInstance&, UserFunction &mapPairsFunc, std::string dir);
std::string createMapPairsReduceKernelProgram_CU(SkeletonInstance&, UserFunction &mapFunc, UserFunction &reduceFunc, std::string dir);
std::string createScanKernelProgram_CU(SkeletonInstance&, UserFunction &scanFunc, std::string dir);
std::string createReduce1DKernelProgram_CU(SkeletonInstance&, UserFunction &reduceFunc, std::string dir);
std::string createReduce2DKernelProgram_CU(SkeletonInstance&, UserFunction &rowWiseFunc, UserFunction &colWiseFunc, std::string dir);
std::string createMapOverlap1DKernelProgram_CU(SkeletonInstance&, UserFunction &mapOverlapFunc, std::string dir);
std::string createMapOverlap2DKernelProgram_CU(SkeletonInstance&, UserFunction &mapOverlapFunc, std::string dir);
std::string createMapOverlap3DKernelProgram_CU(SkeletonInstance&, UserFunction &mapOverlapFunc, std::string dir);
std::string createMapOverlap4DKernelProgram_CU(SkeletonInstance&, UserFunction &mapOverlapFunc, std::string dir);


// OpenCL generators
std::string createMapReduceKernelProgram_CL(SkeletonInstance&, UserFunction &mapFunc, UserFunction &reduceFunc, std::string dir);
std::string createMapKernelProgram_CL(SkeletonInstance&, UserFunction &mapFunc, std::string dir);
std::string createMapPool1DKernelProgram_CL(SkeletonInstance&, UserFunction &poolFunc, std::string dir);
std::string createMapPairsKernelProgram_CL(SkeletonInstance&, UserFunction &mapPairsFunc, std::string dir);
std::string createMapPairsReduceKernelProgram_CL(SkeletonInstance&, UserFunction &mapPairsFunc, UserFunction &reduceFunc, std::string dir);
std::string createScanKernelProgram_CL(SkeletonInstance&, UserFunction &scanFunc, std::string dir);
std::string createReduce1DKernelProgram_CL(SkeletonInstance&, UserFunction &reduceFunc, std::string dir);
std::string createReduce2DKernelProgram_CL(SkeletonInstance&, UserFunction &rowWiseFunc, UserFunction &colWiseFunc, std::string dir);
std::string createMapOverlap1DKernelProgram_CL(SkeletonInstance&, UserFunction &mapOverlapFunc, std::string dir);
std::string createMapOverlap2DKernelProgram_CL(SkeletonInstance&, UserFunction &mapOverlapFunc, std::string dir);
std::string createMapOverlap3DKernelProgram_CL(SkeletonInstance&, UserFunction &mapOverlapFunc, std::string dir);
std::string createMapOverlap4DKernelProgram_CL(SkeletonInstance&, UserFunction &mapOverlapFunc, std::string dir);
