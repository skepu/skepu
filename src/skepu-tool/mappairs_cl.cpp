#include "code_gen.h"
#include "code_gen_cl.h"

using namespace clang;

// ------------------------------
// Kernel templates
// ------------------------------

const char *MapPairsKernelTemplate_CL = R"~~~(
#define skepu_w2 skepu_Hsize
__kernel void {{KERNEL_NAME}}({{KERNEL_PARAMS}} size_t skepu_n, size_t skepu_Vsize, size_t skepu_Hsize, size_t skepu_base, size_t skepu_elem_base, int skepu_in_place)
{
	size_t skepu_i = get_global_id(0);
	size_t skepu_gridSize = get_local_size(0) * get_num_groups(0);
	{{CONTAINER_PROXIES}}
	
	while (skepu_i < skepu_n)
	{
		{{RANDOM_INIT}}
		{{INDEX_INITIALIZER}}
		{{CONTAINER_PROXIE_INNER}}
#if !{{USE_MULTIRETURN}}
		{{SINGLE_OUTPUT_ASSIGN}}
#else
		{{MULTI_TYPE}} skepu_out_temp = {{FUNCTION_NAME_MAPPAIRS}}({{MAPPAIRS_ARGS}});
		{{OUTPUT_ASSIGN}}
#endif
		skepu_i += skepu_gridSize;
	}
}
)~~~";


const std::string Constructor = R"~~~(
class {{KERNEL_CLASS}}
{
public:
	
	// In place mode (adding the result to the old output element) is generated for a single
	// output of an arithmetic type
	static constexpr bool inPlaceSupported = {{IN_PLACE_SUPPORTED}};
	
	static cl_kernel skepu_kernels(size_t deviceID, cl_kernel *newkernel = nullptr)
	{
		static cl_kernel arr[8]; // Hard-coded maximum
		if (newkernel)
		{
			arr[deviceID] = *newkernel;
			return nullptr;
		}
		else return arr[deviceID];
	}
	
	static void initialize()
	{
		static bool initialized = false;
		if (initialized)
			return;
		
		std::string source = skepu::backend::cl_helpers::replaceSizeT(R"###({{OPENCL_KERNEL}})###");
		
		// Builds the code and creates kernel for all devices
		size_t counter = 0;
		for (skepu::backend::Device_CL *device : skepu::backend::Environment<int>::getInstance()->m_devices_CL)
		{
			cl_int err;
			cl_program program = skepu::backend::cl_helpers::buildProgram(device, source);
			cl_kernel kernel = clCreateKernel(program, "{{KERNEL_NAME}}", &err);
			SKEPU_CL_CHECK_ERROR(err, "Error creating mappairs kernel '{{KERNEL_NAME}}'");
			
			skepu_kernels(counter++, &kernel);
		}
		
		initialized = true;
	}
	
	static void map
	(
		size_t skepu_deviceID, size_t skepu_localSize, size_t skepu_globalSize, {{HOST_KERNEL_PARAMS}}
		size_t skepu_n, size_t skepu_Vsize, size_t skepu_Hsize, size_t skepu_base, size_t skepu_elem_base, int skepu_in_place
	)
	{
		const cl_kernel skepu_kernel = skepu::backend::cl_helpers::setKernelArgs(skepu_kernels(skepu_deviceID), {{KERNEL_ARGS}} skepu_n, skepu_Vsize, skepu_Hsize, skepu_base, skepu_elem_base, skepu_in_place);
		cl_int skepu_err = skepu::backend::enqueueNDRangeKernel(skepu::backend::Environment<int>::getInstance()->m_devices_CL.at(skepu_deviceID)->getQueue(), skepu_kernel, 1, NULL, &skepu_globalSize, &skepu_localSize, 0, NULL, NULL);
		SKEPU_CL_CHECK_ERROR(skepu_err, "Error launching MapPairs kernel");
	}
};
)~~~";


std::string createMapPairsKernelProgram_CL(SkeletonInstance &instance, UserFunction &mapPairsFunc, std::string dir)
{
	std::stringstream sourceStream, SSMapPairsFuncArgs, SSKernelParamList, SSHostKernelParamList, SSKernelArgs;
	IndexCodeGen indexInfo = indexInitHelper_CL(mapPairsFunc);
	bool first = !indexInfo.hasIndex;
	SSMapPairsFuncArgs << indexInfo.mapFuncParam;
	std::string multiOutputAssign = handleOutputs_CL(mapPairsFunc, SSHostKernelParamList, SSKernelParamList, SSKernelArgs);
	std::string randomInit;
	handleRandomParam_CL(mapPairsFunc, sourceStream, SSMapPairsFuncArgs, SSHostKernelParamList, SSKernelParamList, SSKernelArgs, first, &randomInit);
	// a stream for each element of the slice
	if (!randomInit.empty())
		randomInit = "size_t skepu_global_prng_id = skepu_i; " + randomInit;
	
	size_t ctr = 0;
	for (UserFunction::Param& param : mapPairsFunc.elwiseParams)
	{
		if (!first) { SSMapPairsFuncArgs << ", "; }
		SSKernelParamList << "__global " << param.typeNameOpenCL() << " *" << param.name << ", ";
		SSHostKernelParamList << "skepu::backend::DeviceMemPointer_CL<" << param.resolvedTypeName << "> *" << param.name << ", ";
		SSKernelArgs << param.name << "->getDeviceDataPointer(), ";
		if (ctr++ < mapPairsFunc.Varity) // vertical containers
			SSMapPairsFuncArgs << param.name << "[(skepu_i + skepu_elem_base) / skepu_Hsize]";
		else // horizontal containers
			SSMapPairsFuncArgs << param.name << "[(skepu_i + skepu_elem_base) % skepu_Hsize]";
		first = false;
	}
	
	auto argsInfo = handleRandomAccessAndUniforms_CL(mapPairsFunc, SSMapPairsFuncArgs, SSHostKernelParamList, SSKernelParamList, SSKernelArgs, first, SliceChoice::LocalNumber,
		"(skepu_base + skepu_i) / skepu_Hsize", "(skepu_base + skepu_i) % skepu_Hsize");
	handleUserTypesConstantsAndPrecision_CL({&mapPairsFunc}, sourceStream);
	proxyCodeGenHelper_CL(argsInfo.containerProxyTypes, sourceStream);
	sourceStream << generateUserFunctionCode_CL(mapPairsFunc) << MapPairsKernelTemplate_CL;
	
	const bool multiReturn = mapPairsFunc.multipleReturnTypes.size() > 0;
	const bool inPlaceSupported = !multiReturn && mapPairsFunc.astDeclNode->getReturnType()->isArithmeticType();
	std::string singleOutputAssign = inPlaceSupported
		? mapPairsFunc.returnTypeNameOpenCL() + " skepu_res = " + mapPairsFunc.uniqueName + "(" + SSMapPairsFuncArgs.str() + ");\n"
			"		skepu_output[skepu_i] = skepu_in_place ? skepu_output[skepu_i] + skepu_res : skepu_res;"
		: "skepu_output[skepu_i] = " + mapPairsFunc.uniqueName + "(" + SSMapPairsFuncArgs.str() + ");";

	std::stringstream SSKernelName;
	SSKernelName << instance << "_" << transformToCXXIdentifier(ResultName) << "_MapPairsKernel_" << mapPairsFunc.uniqueName << "_Varity_" << mapPairsFunc.Varity << "_Harity_" << mapPairsFunc.Harity;
	const std::string kernelName = SSKernelName.str();
	
	std::ofstream FSOutFile {dir + "/" + kernelName + "_cl_source.inl"};
	FSOutFile << specializableKernels_CL(templateString(Constructor,
	{
		{"{{OPENCL_KERNEL}}",           sourceStream.str()},
		{"{{KERNEL_NAME}}",             kernelName},
		{"{{FUNCTION_NAME_MAPPAIRS}}",  mapPairsFunc.uniqueName},
		{"{{KERNEL_PARAMS}}",           SSKernelParamList.str()},
		{"{{HOST_KERNEL_PARAMS}}",      SSHostKernelParamList.str()},
		{"{{MAPPAIRS_ARGS}}",           SSMapPairsFuncArgs.str()},
		{"{{INDEX_INITIALIZER}}",       indexInfo.indexInit},
		{"{{RANDOM_INIT}}",             randomInit},
		{"{{KERNEL_CLASS}}",            "CLWrapperClass_" + kernelName},
		{"{{KERNEL_ARGS}}",             SSKernelArgs.str()},
		{"{{CONTAINER_PROXIES}}",       argsInfo.proxyInitializer},
		{"{{CONTAINER_PROXIE_INNER}}",  argsInfo.proxyInitializerInner},
		{"{{MULTI_TYPE}}",              mapPairsFunc.multiReturnTypeNameGPU()},
		{"{{USE_MULTIRETURN}}",         (mapPairsFunc.multipleReturnTypes.size() > 0) ? "1" : "0"},
		{"{{OUTPUT_ASSIGN}}",           multiOutputAssign},
		{"{{SINGLE_OUTPUT_ASSIGN}}",    singleOutputAssign},
		{"{{IN_PLACE_SUPPORTED}}",      inPlaceSupported ? "true" : "false"}
	}), &mapPairsFunc);
	
	return kernelName;
}