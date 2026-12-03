#include "code_gen.h"
#include "code_gen_cl.h"

using namespace clang;

// ------------------------------
// Kernel templates
// ------------------------------

const char *MapPairsReduceKernelTemplate_CL = R"~~~(
#define skepu_w2 skepu_Hsize
// One accumulator and one part of the shared memory for each output of the user function (one, if it does not return multiple values)
#define SKEPU_REDUCE_STEP(OFFSET) \
	if (skepu_tid < (OFFSET) && skepu_tid + (OFFSET) < skepu_minorSize) \
		for (size_t skepu_k = 0; skepu_k < {{OUTPUT_COUNT}}; ++skepu_k) \
			skepu_sdata[skepu_k * skepu_blockSize + skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_k * skepu_blockSize + skepu_tid], skepu_sdata[skepu_k * skepu_blockSize + skepu_tid + (OFFSET)]); \
	barrier(CLK_LOCAL_MEM_FENCE);
__kernel void {{KERNEL_NAME}}({{KERNEL_PARAMS}} size_t skepu_n, size_t skepu_majorSize, size_t skepu_minorSize, size_t skepu_base, int skepu_transposed, size_t skepu_row_origin, {{START_PARAMS}} int skepu_apply_start, __local {{REDUCE_RESULT_TYPE}}* skepu_sdata)
{
	size_t skepu_blockSize = get_local_size(0);
	size_t skepu_tid = get_local_id(0);
	{{CONTAINER_PROXIES}}
	{{REDUCE_RESULT_TYPE}} skepu_result[{{OUTPUT_COUNT}}];
	
	size_t skepu_thread_major = get_group_id(0);
	size_t skepu_thread_minor = get_local_id(0);
	
	size_t skepu_lookup_V = (skepu_transposed == 0) ? skepu_thread_major : skepu_thread_minor;
	size_t skepu_lookup_H = (skepu_transposed == 0) ? skepu_thread_minor : skepu_thread_major;
	
	if (skepu_thread_minor < skepu_minorSize)
	{
		{{RANDOM_INIT}}
		{{INDEX_INITIALIZER}}
		{{CONTAINER_PROXIE_INNER}}
#if !{{USE_MULTIRETURN}}
		skepu_result[0] = {{FUNCTION_NAME_MAPPAIRS}}({{MAPPAIRS_ARGS}});
#else
		{{MULTI_TYPE}} skepu_out_temp = {{FUNCTION_NAME_MAPPAIRS}}({{MAPPAIRS_ARGS}});
		{{OUTPUT_FIRST}}
#endif
		skepu_thread_minor += skepu_blockSize;
		if (!skepu_transposed)
			skepu_lookup_H += skepu_blockSize;
		else
			skepu_lookup_V += skepu_blockSize;
	}
	
	while (skepu_thread_minor < skepu_minorSize)
	{
		{{RANDOM_INIT}}
		{{INDEX_INITIALIZER}}
		{{CONTAINER_PROXIE_INNER}}
#if !{{USE_MULTIRETURN}}
		{{MAPPAIRS_RESULT_TYPE}} tempMap = {{FUNCTION_NAME_MAPPAIRS}}({{MAPPAIRS_ARGS}});
		skepu_result[0] = {{FUNCTION_NAME_REDUCE}}(skepu_result[0], tempMap);
#else
		{{MULTI_TYPE}} skepu_out_temp = {{FUNCTION_NAME_MAPPAIRS}}({{MAPPAIRS_ARGS}});
		{{OUTPUT_ACCUMULATE}}
#endif
		skepu_thread_minor += skepu_blockSize;
		if (!skepu_transposed)
			skepu_lookup_H += skepu_blockSize;
		else
			skepu_lookup_V += skepu_blockSize;
	}
	
	for (size_t skepu_k = 0; skepu_k < {{OUTPUT_COUNT}}; ++skepu_k)
		skepu_sdata[skepu_k * skepu_blockSize + skepu_tid] = skepu_result[skepu_k];
	
	barrier(CLK_LOCAL_MEM_FENCE);
	
	if (skepu_blockSize >= 1024) { SKEPU_REDUCE_STEP(512) }
	if (skepu_blockSize >=  512) { SKEPU_REDUCE_STEP(256) }
	if (skepu_blockSize >=  256) { SKEPU_REDUCE_STEP(128) }
	if (skepu_blockSize >=  128) { SKEPU_REDUCE_STEP( 64) }
	if (skepu_blockSize >=   64) { SKEPU_REDUCE_STEP( 32) }
	if (skepu_blockSize >=   32) { SKEPU_REDUCE_STEP( 16) }
	if (skepu_blockSize >=   16) { SKEPU_REDUCE_STEP(  8) }
	if (skepu_blockSize >=    8) { SKEPU_REDUCE_STEP(  4) }
	if (skepu_blockSize >=    4) { SKEPU_REDUCE_STEP(  2) }
	if (skepu_blockSize >=    2) { SKEPU_REDUCE_STEP(  1) }
	
	if (skepu_tid == 0)
	{
		{{OUTPUT_STORE}}
	}
}
)~~~";


const std::string Constructor = R"~~~(
class {{KERNEL_CLASS}}
{
public:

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
			cl_kernel kernel_mappairsreduce = clCreateKernel(program, "{{KERNEL_NAME}}", &err);
			SKEPU_CL_CHECK_ERROR(err, "Error creating MapPairsReduce kernel '{{KERNEL_NAME}}'");

			skepu_kernels(counter++, &kernel_mappairsreduce);
		}

		initialized = true;
	}
	
	static void mapPairsReduce
	(
		size_t skepu_deviceID, size_t skepu_localSize, size_t skepu_globalSize, {{HOST_KERNEL_PARAMS}}
		size_t skepu_n, size_t skepu_Vsize, size_t skepu_Hsize, size_t skepu_base, int skepu_transposed, size_t skepu_row_origin,
		{{START_HOST_PARAMS}} int skepu_apply_start,
		size_t skepu_sharedMemSize
	)
	{
		const cl_kernel skepu_kernel = skepu::backend::cl_helpers::setKernelArgs(skepu_kernels(skepu_deviceID), {{KERNEL_ARGS}} skepu_n, skepu_Vsize, skepu_Hsize, skepu_base, skepu_transposed, skepu_row_origin, {{START_ARGS}} skepu_apply_start);
		clSetKernelArg(skepu_kernel, {{KERNEL_ARG_COUNT}} + 7 + {{OUTPUT_COUNT}}, skepu_sharedMemSize, NULL);
		cl_int skepu_err = skepu::backend::enqueueNDRangeKernel(skepu::backend::Environment<int>::getInstance()->m_devices_CL.at(skepu_deviceID)->getQueue(), skepu_kernel, 1, NULL, &skepu_globalSize, &skepu_localSize, 0, NULL, NULL);
		SKEPU_CL_CHECK_ERROR(skepu_err, "Error launching MapPairsReduce kernel");
	}
	
	
};
)~~~";


std::string createMapPairsReduceKernelProgram_CL(SkeletonInstance &instance, UserFunction &mapPairsFunc, UserFunction &reduceFunc, std::string dir)
{
	std::stringstream sourceStream, SSMapPairsFuncArgs, SSKernelParamList, SSHostKernelParamList, SSKernelArgs;
	std::string indexInit = "";
	if (mapPairsFunc.indexed2D)
	{
		indexInit = "index2_t skepu_index = { .row = skepu_lookup_V + skepu_row_origin + ((skepu_transposed == 0) ? skepu_base : 0), .col = skepu_lookup_H + ((skepu_transposed == 0) ? 0 : skepu_base) };";
		SSMapPairsFuncArgs << "skepu_index";
	}
	IndexCodeGen indexInfo = indexInitHelper_CL(mapPairsFunc);
	bool first = !indexInfo.hasIndex;
	// (the outputs of a user function that returns multiple values are reduced one by one with the reduction function)
	handleOutputs_CL(mapPairsFunc, SSHostKernelParamList, SSKernelParamList, SSKernelArgs);
	const size_t outputCount = std::max<size_t>(1, mapPairsFunc.multipleReturnTypes.size());
	std::stringstream SSOutputFirst, SSOutputAccumulate, SSOutputStore;
	for (size_t k = 0; k < mapPairsFunc.multipleReturnTypes.size(); ++k)
	{
		SSOutputFirst << "skepu_result[" << k << "] = skepu_out_temp.e" << k << ";\n";
		SSOutputAccumulate << "skepu_result[" << k << "] = " << reduceFunc.uniqueName << "(skepu_result[" << k << "], skepu_out_temp.e" << k << ");\n";
	}
	// a start value for each result, of the reduction's type or of the type of the result. OpenCL C takes no bool argument.
	std::stringstream SSStartParams, SSStartHostParams, SSStartArgs;
	for (size_t k = 0; k < outputCount; ++k)
	{
		const bool multiple = !mapPairsFunc.multipleReturnTypes.empty();
		const std::string kernelType = multiple ? multipleMemberTypeCL(mapPairsFunc.multipleReturnTypes[k]) : reduceFunc.returnTypeNameOpenCL();
		const std::string hostType = multiple ? mapPairsFunc.multipleReturnTypes[k] : reduceFunc.resolvedReturnTypeName;
		const std::string start = "skepu_start_" + std::to_string(k);
		SSStartParams << (kernelType == "bool" ? "uchar" : kernelType) << " " << start << ", ";
		SSStartHostParams << (kernelType == "bool" ? "cl_uchar" : hostType) << " " << start << ", ";
		SSStartArgs << start << ", ";

		const std::string output = multiple ? "skepu_output_" + std::to_string(k) : "skepu_output";
		const std::string reduced = "skepu_sdata[" + std::to_string(k) + " * skepu_blockSize]";
		SSOutputStore << "if (skepu_apply_start)\n" << output << "[skepu_thread_major] = " << reduceFunc.uniqueName << "(" << start << ", " << reduced << ");\n"
			<< "else\n" << output << "[skepu_thread_major] = " << reduced << ";\n";
	}
	std::string randomInit;
	handleRandomParam_CL(mapPairsFunc, sourceStream, SSMapPairsFuncArgs, SSHostKernelParamList, SSKernelParamList, SSKernelArgs, first, &randomInit);
	// a stream for each element, numbered along the major dimension as the other backends do
	if (!randomInit.empty())
		randomInit = "size_t skepu_global_prng_id = skepu_thread_major * skepu_minorSize + skepu_thread_minor; " + randomInit;
	
	size_t ctr = 0;
	for (UserFunction::Param& param : mapPairsFunc.elwiseParams)
	{
		if (!first) { SSMapPairsFuncArgs << ", "; }
		SSKernelParamList << "__global " << param.typeNameOpenCL() << " *" << param.name << ", ";
		SSHostKernelParamList << "skepu::backend::DeviceMemPointer_CL<" << param.resolvedTypeName << "> *" << param.name << ", ";
		SSKernelArgs << param.name << "->getDeviceDataPointer(), ";
		if (ctr++ < mapPairsFunc.Varity) // vertical containers
			SSMapPairsFuncArgs << param.name << "[skepu_lookup_V]";
		else // horizontal containers
			SSMapPairsFuncArgs << param.name << "[skepu_lookup_H]";
		first = false;
	}
	
	auto argsInfo = handleRandomAccessAndUniforms_CL(mapPairsFunc, SSMapPairsFuncArgs, SSHostKernelParamList, SSKernelParamList, SSKernelArgs, first, SliceChoice::LocalNumber,
		"skepu_lookup_V + skepu_row_origin + ((skepu_transposed == 0) ? skepu_base : 0)", "skepu_lookup_H + ((skepu_transposed == 0) ? 0 : skepu_base)");
	handleUserTypesConstantsAndPrecision_CL({&mapPairsFunc}, sourceStream);
	proxyCodeGenHelper_CL(argsInfo.containerProxyTypes, sourceStream);
	
	if (mapPairsFunc.refersTo(reduceFunc))
		sourceStream << generateUserFunctionCode_CL(mapPairsFunc);
	else if (reduceFunc.refersTo(mapPairsFunc))
		sourceStream << generateUserFunctionCode_CL(reduceFunc);
	else
		sourceStream << generateUserFunctionCode_CL(mapPairsFunc) << generateUserFunctionCode_CL(reduceFunc);
	sourceStream << MapPairsReduceKernelTemplate_CL;
	
	std::stringstream SSKernelName;
	SSKernelName << instance << "_" << transformToCXXIdentifier(ResultName) << "_MapPairsReduceKernel_" << mapPairsFunc.uniqueName << "_Varity_" << mapPairsFunc.Varity << "_Harity_" << mapPairsFunc.Harity;
	const std::string kernelName = SSKernelName.str();
	
	std::stringstream SSKernelArgCount;
	SSKernelArgCount << mapPairsFunc.numKernelArgsCL();
	
	std::ofstream FSOutFile {dir + "/" + kernelName + "_cl_source.inl"};
	FSOutFile << specializableKernels_CL(templateString(Constructor,
	{
		{"{{OPENCL_KERNEL}}",           sourceStream.str()},
		{"{{KERNEL_NAME}}",             kernelName},
		{"{{FUNCTION_NAME_MAPPAIRS}}",  mapPairsFunc.uniqueName},
		{"{{KERNEL_PARAMS}}",           SSKernelParamList.str()},
		{"{{HOST_KERNEL_PARAMS}}",      SSHostKernelParamList.str()},
		{"{{MAPPAIRS_ARGS}}",           SSMapPairsFuncArgs.str()},
		{"{{INDEX_INITIALIZER}}",       indexInit},
		{"{{RANDOM_INIT}}",             randomInit},
		{"{{KERNEL_CLASS}}",            "CLWrapperClass_" + kernelName},
		{"{{KERNEL_ARGS}}",             SSKernelArgs.str()},
		{"{{KERNEL_ARG_COUNT}}",        SSKernelArgCount.str()},
		{"{{CONTAINER_PROXIES}}",       argsInfo.proxyInitializer},
		{"{{CONTAINER_PROXIE_INNER}}",  argsInfo.proxyInitializerInner},
		{"{{MULTI_TYPE}}",              mapPairsFunc.multiReturnTypeNameGPU()},
		{"{{USE_MULTIRETURN}}",         (mapPairsFunc.multipleReturnTypes.size() > 0) ? "1" : "0"},
		{"{{OUTPUT_COUNT}}",            std::to_string(outputCount)},
		{"{{OUTPUT_FIRST}}",            SSOutputFirst.str()},
		{"{{OUTPUT_ACCUMULATE}}",       SSOutputAccumulate.str()},
		{"{{OUTPUT_STORE}}",            SSOutputStore.str()},
		{"{{START_PARAMS}}",            SSStartParams.str()},
		{"{{START_HOST_PARAMS}}",       SSStartHostParams.str()},
		{"{{START_ARGS}}",              SSStartArgs.str()},
		
		{"{{MAPPAIRS_RESULT_TYPE}}",    mapPairsFunc.returnTypeNameOpenCL()},
		{"{{REDUCE_RESULT_TYPE}}",      reduceFunc.returnTypeNameOpenCL()},
		{"{{REDUCE_RESULT_CPU}}",       reduceFunc.resolvedReturnTypeName},
		{"{{FUNCTION_NAME_REDUCE}}",    reduceFunc.uniqueName},
	}), &mapPairsFunc);
	
	return kernelName;
}
