#pragma once

#include <map>
#include <set>
#include <sstream>

#include "code_gen.h"
#include "data_structures.h"


std::string generateOpenCLVectorProxy(UserFunction::RandomAccessParam const& param);
std::string generateOpenCLMatrixProxy(UserFunction::RandomAccessParam const& param);
std::string generateOpenCLMatrixRowProxy(UserFunction::RandomAccessParam const& param);
std::string generateOpenCLMatrixColProxy(UserFunction::RandomAccessParam const& param);
std::string generateOpenCLSparseMatrixProxy(UserFunction::RandomAccessParam const& param);
std::string generateOpenCLTensor3Proxy(UserFunction::RandomAccessParam const& param);
std::string generateOpenCLTensor4Proxy(UserFunction::RandomAccessParam const& param);

std::string generateOpenCLRegion(size_t dim, UserFunction::RegionParam const& param);
std::string generateOpenCLRandom(bool doublePrecision = false, bool statesInKernel = false);

std::string generateOpenCLMultipleReturn(UserFunction &UF);

//! A generated kernel file with the overrides of skepu::KernelSpecialization in its kernels. The uniform arguments of `func` are values of the program.
std::string specializableKernels_CL(std::string const &file, UserFunction const *func = nullptr);
// A function that is called from several places (or by two of the user functions of a
// skeleton) must be emitted once; "emitted" collects the ones that already were.
std::string generateUserFunctionCode_CL(UserFunction &Func, std::set<UserFunction*> &emitted);
std::string generateUserFunctionCode_CL(UserFunction &Func);
std::string generateUserTypeCode_CL(UserType &Type);
std::string generateUserTypesCode_CL(const UserTypeSet &types);
std::string generateUserConstantMacros_CL();
std::string generateUserConstantObjects_CL(const std::string &addressSpace = "__constant ");
bool userTypeMembers_CL(const clang::RecordDecl *record, std::string &members);
std::string userTypeAttributes_CL(const clang::RecordDecl *record);

extern const std::string KernelPredefinedTypes_CL;

struct IndexCodeGen
{
	std::string sizesTupleParam;
	std::string sizeParams;
	std::string sizeArgs;
	std::string indexInit;
	std::string mapFuncParam;
	std::string templateHeader;
	bool hasIndex = false;
	size_t dim;
	size_t sizeParamCount;
};

IndexCodeGen indexInitHelper_CL(UserFunction &uf);


void proxyCodeGenHelper_CL(std::map<ContainerType, std::unordered_set<UserFunction::RandomAccessParam const*>> containerProxyTypes, std::stringstream &sourceStream);


struct RandomAccessAndScalarsResult
{
	std::map<ContainerType, std::unordered_set<UserFunction::RandomAccessParam const*>> containerProxyTypes;
	std::string proxyInitializer;
	std::string proxyInitializerInner;
};

RandomAccessAndScalarsResult handleRandomAccessAndUniforms_CL(
	UserFunction &func,
	std::stringstream& SSMapFuncArgs,
	std::stringstream& SSHostKernelParamList,
	std::stringstream& SSKernelParamList,
	std::stringstream& SSKernelArgs,
	bool &first,
	SliceChoice slices = SliceChoice::LocalNumber,
	// the OpenCL expressions for the row of a MatRow and the column of a MatCol, where the element is not numbered row by row with skepu_w2 elements each
	std::string const &rowNumber = "",
	std::string const &colNumber = ""
);

void handleRandomParam_CL(
	UserFunction &func,
	std::stringstream& sourceStream,
	std::stringstream& SSMapFuncArgs,
	std::stringstream& SSHostKernelParamList,
	std::stringstream& SSKernelParamList,
	std::stringstream& SSKernelArgs,
	bool &first,
	// null: the work items read their substreams from a buffer; else they compute them, and this gets the declaration that the kernel needs
	std::string *kernelInit = nullptr
);
void handleUserTypesConstantsAndPrecision_CL(std::vector<UserFunction const*> funcs, std::stringstream &sourceStream);

std::string multipleMemberTypeCL(std::string type);

std::string handleOutputs_CL(UserFunction &func, std::stringstream &SSHostKernelParamList, std::stringstream &SSKernelParamList, std::stringstream &SSKernelArgs, bool strided = false, std::string index = "skepu_i");
std::string handleOutputs_reduceOnly_CL(UserFunction &func, std::stringstream &SSHostKernelParamList, std::stringstream &SSKernelParamList, std::stringstream &SSKernelArgs, bool strided = false, std::string index = "skepu_i");