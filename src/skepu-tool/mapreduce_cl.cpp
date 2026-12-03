#include <functional>
#include "code_gen.h"
#include "code_gen_cl.h"

using namespace clang;

// ------------------------------
// Kernel templates
// ------------------------------

const char *MapReduceKernelTemplate_CL = R"~~~(
__kernel void {{KERNEL_NAME}}(
	{{KERNEL_PARAMS}}
	{{SIZE_PARAMS}}
	{{STRIDE_PARAMS}}
	size_t skepu_n,
	size_t skepu_base,
	__local {{REDUCE_RESULT_TYPE}}* skepu_sdata
)
{
	size_t skepu_blockSize = get_local_size(0);
	size_t skepu_tid = get_local_id(0);
	size_t skepu_global_id = get_group_id(0) * skepu_blockSize + skepu_tid;
	size_t skepu_i = get_group_id(0) * skepu_blockSize + skepu_tid;
	size_t skepu_gridSize = skepu_blockSize * get_num_groups(0);
	{{REDUCE_RESULT_TYPE}} skepu_result;
	{{CONTAINER_PROXIES}}
	{{STRIDE_INIT}}

	if (skepu_i < skepu_n)
	{
		{{RANDOM_INIT}}
		{{INDEX_INITIALIZER}}
		{{CONTAINER_PROXIE_INNER}}
		skepu_result = {{FUNCTION_NAME_MAP}}({{MAP_ARGS}});
		skepu_i += skepu_gridSize;
	}

	while (skepu_i < skepu_n)
	{
		{{RANDOM_INIT}}
		{{INDEX_INITIALIZER}}
		{{CONTAINER_PROXIE_INNER}}
		{{MAP_RESULT_TYPE}} tempMap = {{FUNCTION_NAME_MAP}}({{MAP_ARGS}});
		skepu_result = {{FUNCTION_NAME_REDUCE}}(skepu_result, tempMap);
		skepu_i += skepu_gridSize;
	}

	skepu_sdata[skepu_tid] = skepu_result;
	barrier(CLK_LOCAL_MEM_FENCE);
	
	if (skepu_blockSize >= 1024) { if (skepu_tid < 512 && skepu_tid + 512 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid + 512]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=  512) { if (skepu_tid < 256 && skepu_tid + 256 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid + 256]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=  256) { if (skepu_tid < 128 && skepu_tid + 128 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid + 128]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=  128) { if (skepu_tid <  64 && skepu_tid +  64 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +  64]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=   64) { if (skepu_tid <  32 && skepu_tid +  32 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +  32]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=   32) { if (skepu_tid <  16 && skepu_tid +  16 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +  16]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=   16) { if (skepu_tid <   8 && skepu_tid +   8 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +   8]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=    8) { if (skepu_tid <   4 && skepu_tid +   4 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +   4]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=    4) { if (skepu_tid <   2 && skepu_tid +   2 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +   2]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=    2) { if (skepu_tid <   1 && skepu_tid +   1 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +   1]); } barrier(CLK_LOCAL_MEM_FENCE); }

	if (skepu_tid == 0)
	{
		skepu_output[get_group_id(0)] = skepu_sdata[skepu_tid];
	}
}
)~~~";

static const char *ReduceKernelTemplate_CL = R"~~~(
__kernel void {{KERNEL_NAME}}_ReduceOnly(
//	__global {{REDUCE_RESULT_TYPE}}* skepu_input,
//	__global {{REDUCE_RESULT_TYPE}}* skepu_output,
	{{KERNEL_PARAMS_REDUCE_ONLY}}
	size_t skepu_n,
	__local {{REDUCE_RESULT_TYPE}}* skepu_sdata
)
{
	size_t skepu_blockSize = get_local_size(0);
	size_t skepu_tid = get_local_id(0);
	size_t skepu_i = get_group_id(0) * skepu_blockSize + get_local_id(0);
	size_t skepu_gridSize = skepu_blockSize * get_num_groups(0);
	{{REDUCE_RESULT_TYPE}} skepu_result;

	if (skepu_i < skepu_n)
	{
		skepu_result = skepu_output[skepu_i];
		skepu_i += skepu_gridSize;
	}

	while (skepu_i < skepu_n)
	{
		skepu_result = {{FUNCTION_NAME_REDUCE}}(skepu_result, skepu_output[skepu_i]);
		skepu_i += skepu_gridSize;
	}

	skepu_sdata[skepu_tid] = skepu_result;
	barrier(CLK_LOCAL_MEM_FENCE);
	
	if (skepu_blockSize >= 1024) { if (skepu_tid < 512 && skepu_tid + 512 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid + 512]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=  512) { if (skepu_tid < 256 && skepu_tid + 256 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid + 256]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=  256) { if (skepu_tid < 128 && skepu_tid + 128 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid + 128]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=  128) { if (skepu_tid <  64 && skepu_tid +  64 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +  64]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=   64) { if (skepu_tid <  32 && skepu_tid +  32 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +  32]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=   32) { if (skepu_tid <  16 && skepu_tid +  16 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +  16]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=   16) { if (skepu_tid <   8 && skepu_tid +   8 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +   8]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=    8) { if (skepu_tid <   4 && skepu_tid +   4 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +   4]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=    4) { if (skepu_tid <   2 && skepu_tid +   2 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +   2]); } barrier(CLK_LOCAL_MEM_FENCE); }
	if (skepu_blockSize >=    2) { if (skepu_tid <   1 && skepu_tid +   1 < skepu_n) { skepu_sdata[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(skepu_sdata[skepu_tid], skepu_sdata[skepu_tid +   1]); } barrier(CLK_LOCAL_MEM_FENCE); }

	if (skepu_tid == 0)
	{
		skepu_output[get_group_id(0)] = skepu_sdata[skepu_tid];
	}
}
)~~~";


// The reduction over the slices into the elements of the output containers: a work item for each (element, chunk of the slices) adds up its chunk, and a second
// kernel adds up the chunks of each element (and the start value). The slice that a work item has is selected by the number of the slice (skepu_i).
// Each returned value has its own partial results and its own output.
struct PartialSources_CL { std::string kernels, hostFunctions; };

static PartialSources_CL partialSources_CL(UserFunction &mapFunc, UserFunction &reduceFunc)
{
	const bool multi = !mapFunc.multipleReturnTypes.empty();
	std::vector<std::string> clTypes, cpuTypes;
	if (multi)
		for (const std::string &type : mapFunc.multipleReturnTypes)
		{
			clTypes.push_back(multipleMemberTypeCL(type));
			cpuTypes.push_back(type);
		}
	else
	{
		// accumulated in the type of the output, as on the CPU
		clTypes.push_back(mapFunc.returnTypeNameOpenCL());
		cpuTypes.push_back(mapFunc.resolvedReturnTypeName);
	}
	const size_t n = clTypes.size();
	auto each = [&](const std::function<std::string(size_t)> &text, const std::string &separator = "")
	{
		std::string all;
		for (size_t k = 0; k < n; ++k)
			all += (k ? separator : "") + text(k);
		return all;
	};
	auto id = [](const char *base, size_t k) { return std::string(base) + std::to_string(k); };
	const std::string value = multi ? "skepu_temp.e" : "skepu_temp";

	PartialSources_CL out;
	out.kernels = "\n__kernel void {{KERNEL_NAME}}_Partial(\n"
		+ each([&](size_t k) { return "\t__global " + clTypes[k] + " *" + id("skepu_partials_", k) + ",\n"; })
		+ R"~~~(	{{KERNEL_PARAMS_PARTIAL}}
	{{SIZE_PARAMS}}
	size_t skepu_total,
	size_t skepu_extent,
	size_t skepu_chunks,
	size_t skepu_base
)
{
	size_t skepu_o = get_global_id(0);
	size_t skepu_c = get_global_id(1);
	if (skepu_o >= skepu_total || skepu_c >= skepu_extent || skepu_c >= skepu_chunks)
		return;
	size_t skepu_i = skepu_o;
	{{INDEX_INITIALIZER}}
	{{CONTAINER_PROXIES_PARTIAL}}
)~~~"
		+ each([&](size_t k) { return "\t" + clTypes[k] + " " + id("skepu_result_", k) + ";\n"; })
		+ R"~~~(	bool skepu_first = true;
	for (skepu_i = skepu_c; skepu_i < skepu_extent; skepu_i += skepu_chunks)
	{
		{{CONTAINER_PROXIE_INNER_PARTIAL}}
		)~~~" + (multi ? "{{MULTI_TYPE}}" : "{{MAP_RESULT_TYPE}}") + R"~~~( skepu_temp = {{FUNCTION_NAME_MAP}}({{MAP_ARGS_PARTIAL}});
		if (skepu_first) { )~~~"
		+ each([&](size_t k) { return id("skepu_result_", k) + " = " + value + (multi ? std::to_string(k) : "") + "; "; })
		+ "skepu_first = false; }\n\t\telse { "
		+ each([&](size_t k) { return id("skepu_result_", k) + " = {{FUNCTION_NAME_REDUCE}}(" + id("skepu_result_", k) + ", " + value + (multi ? std::to_string(k) : "") + "); "; })
		+ "}\n\t}\n"
		+ each([&](size_t k) { return "\t" + id("skepu_partials_", k) + "[skepu_c * skepu_total + skepu_o] = " + id("skepu_result_", k) + ";\n"; })
		+ "}\n\n__kernel void {{KERNEL_NAME}}_PartialCombine(\n"
		+ each([&](size_t k) { return "\t__global " + clTypes[k] + " *" + id("skepu_partials_", k) + ",\n"; })
		+ each([&](size_t k) { return "\t__global " + clTypes[k] + " *" + id("skepu_out_", k) + ",\n"; })
		+ "\tsize_t skepu_total,\n\tsize_t skepu_chunks,\n\tint skepu_use_start"
		// OpenCL C takes no bool argument
		+ each([&](size_t k) { return ",\n\t" + (clTypes[k] == "bool" ? std::string("uchar") : clTypes[k]) + " " + id("skepu_start_", k); })
		+ R"~~~(
)
{
	size_t skepu_o = get_global_id(0);
	if (skepu_o >= skepu_total)
		return;
)~~~"
		+ "\tsize_t skepu_c0 = skepu_use_start ? 0 : 1;\n"
		+ each([&](size_t k) { return "\t" + clTypes[k] + " " + id("skepu_result_", k) + " = skepu_use_start ? " + id("skepu_start_", k) + " : " + id("skepu_partials_", k) + "[skepu_o];\n"; })
		+ "\tfor (size_t skepu_c = skepu_c0; skepu_c < skepu_chunks; ++skepu_c)\n\t{\n"
		+ each([&](size_t k) { return "\t\t" + id("skepu_result_", k) + " = {{FUNCTION_NAME_REDUCE}}(" + id("skepu_result_", k) + ", " + id("skepu_partials_", k) + "[skepu_c * skepu_total + skepu_o]);\n"; })
		+ "\t}\n"
		+ each([&](size_t k) { return "\t" + id("skepu_out_", k) + "[skepu_o] = " + id("skepu_result_", k) + ";\n"; })
		+ "}\n";

	auto devicePointers = [&](const char *base) { return each([&](size_t k) { return "skepu::backend::DeviceMemPointer_CL<" + cpuTypes[k] + "> *" + id(base, k) + ", "; }); };
	out.hostFunctions = "\n\t{{TEMPLATE_HEADER}}\n\tstatic void partial\n\t(\n\t\tsize_t skepu_deviceID, size_t skepu_globalO, size_t skepu_globalC,\n\t\t"
		+ devicePointers("skepu_partials_") + R"~~~(
		{{HOST_KERNEL_PARAMS_PARTIAL}}
		{{SIZES_TUPLE_PARAM}} size_t skepu_total, size_t skepu_extent, size_t skepu_chunks, size_t skepu_base
	)
	{
		cl_kernel skepu_kernel = kernels(skepu_deviceID, KERNEL_PARTIAL);
		skepu_kernel = skepu::backend::cl_helpers::setKernelArgs(skepu_kernel, )~~~"
		+ each([&](size_t k) { return id("skepu_partials_", k) + "->getDeviceDataPointer()"; }, ", ")
		+ R"~~~(, {{KERNEL_ARGS_PARTIAL}} {{SIZE_ARGS}} skepu_total, skepu_extent, skepu_chunks, skepu_base);
		size_t skepu_global[2] = {skepu_globalO, skepu_globalC};
		cl_int skepu_err = skepu::backend::enqueueNDRangeKernel(skepu::backend::Environment<int>::getInstance()->m_devices_CL.at(skepu_deviceID)->getQueue(), skepu_kernel, 2, NULL, skepu_global, NULL, 0, NULL, NULL);
		SKEPU_CL_CHECK_ERROR(skepu_err, "Error launching the MapReduce kernel over slices");
	}

	static void partialCombine
	(
		size_t skepu_deviceID, size_t skepu_total,
		)~~~" + devicePointers("skepu_partials_") + "\n\t\t" + devicePointers("skepu_out_") + "\n\t\tsize_t skepu_chunks, bool skepu_use_start"
		+ each([&](size_t k) { return ", " + (clTypes[k] == "bool" ? std::string("cl_uchar") : cpuTypes[k]) + " " + id("skepu_start_", k); })
		+ R"~~~(
	)
	{
		cl_kernel skepu_kernel = kernels(skepu_deviceID, KERNEL_COMBINE);
		skepu_kernel = skepu::backend::cl_helpers::setKernelArgs(skepu_kernel, )~~~"
		+ each([&](size_t k) { return id("skepu_partials_", k) + "->getDeviceDataPointer()"; }, ", ") + ", "
		+ each([&](size_t k) { return id("skepu_out_", k) + "->getDeviceDataPointer()"; }, ", ")
		+ ", skepu_total, skepu_chunks, (int)skepu_use_start"
		+ each([&](size_t k) { return ", " + id("skepu_start_", k); })
		+ R"~~~();
		size_t skepu_global = skepu_total;
		cl_int skepu_err = skepu::backend::enqueueNDRangeKernel(skepu::backend::Environment<int>::getInstance()->m_devices_CL.at(skepu_deviceID)->getQueue(), skepu_kernel, 1, NULL, &skepu_global, NULL, 0, NULL, NULL);
		SKEPU_CL_CHECK_ERROR(skepu_err, "Error launching the MapReduce combine kernel");
	}
)~~~";
	return out;
}

static const char *PartialKernelCreate = R"~~~(
			cl_kernel kernel_partial = clCreateKernel(program, "{{KERNEL_NAME}}_Partial", &err);
			SKEPU_CL_CHECK_ERROR(err, "Error creating MapReduce kernel '{{KERNEL_NAME}}_Partial'");
			cl_kernel kernel_combine = clCreateKernel(program, "{{KERNEL_NAME}}_PartialCombine", &err);
			SKEPU_CL_CHECK_ERROR(err, "Error creating MapReduce kernel '{{KERNEL_NAME}}_PartialCombine'");
			kernels(counter, KERNEL_PARTIAL, &kernel_partial);
			kernels(counter, KERNEL_COMBINE, &kernel_combine);)~~~";

const std::string Constructor = R"~~~(
class {{KERNEL_CLASS}}
{
public:

	enum
	{
		KERNEL_MAPREDUCE = 0,
		KERNEL_REDUCE,
		KERNEL_PARTIAL,
		KERNEL_COMBINE,
		KERNEL_COUNT
	};

	static cl_kernel kernels(size_t deviceID, size_t kerneltype, cl_kernel *newkernel = nullptr)
	{
		static cl_kernel arr[8][KERNEL_COUNT]; // Hard-coded maximum
		if (newkernel)
		{
			arr[deviceID][kerneltype] = *newkernel;
			return nullptr;
		}
		else return arr[deviceID][kerneltype];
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
			cl_kernel kernel_mapreduce = clCreateKernel(program, "{{KERNEL_NAME}}", &err);
			SKEPU_CL_CHECK_ERROR(err, "Error creating MapReduce kernel '{{KERNEL_NAME}}'");

			cl_kernel kernel_reduce = clCreateKernel(program, "{{KERNEL_NAME}}_ReduceOnly", &err);
			SKEPU_CL_CHECK_ERROR(err, "Error creating MapReduce kernel '{{KERNEL_NAME}}'");

			kernels(counter, KERNEL_MAPREDUCE, &kernel_mapreduce);
			kernels(counter, KERNEL_REDUCE,    &kernel_reduce);
			{{PARTIAL_KERNEL_CREATE}}
			counter++;
		}

		initialized = true;
	}

	{{TEMPLATE_HEADER}}
	static void mapReduce
	(
		size_t skepu_deviceID, size_t skepu_localSize, size_t skepu_globalSize,
		{{HOST_KERNEL_PARAMS}}
		{{SIZES_TUPLE_PARAM}} size_t skepu_n, size_t skepu_base, skepu::StrideList<{{STRIDE_COUNT}}> skepu_strides,
		size_t skepu_sharedMemSize
	)
	{
		cl_kernel skepu_kernel = kernels(skepu_deviceID, KERNEL_MAPREDUCE);
		skepu_kernel = skepu::backend::cl_helpers::setKernelArgs(skepu_kernel, {{KERNEL_ARGS}} {{SIZE_ARGS}} {{STRIDE_ARGS}} skepu_n, skepu_base);
		{{LOCAL_ARGS}}
		cl_int skepu_err = skepu::backend::enqueueNDRangeKernel(skepu::backend::Environment<int>::getInstance()->m_devices_CL.at(skepu_deviceID)->getQueue(), skepu_kernel, 1, NULL, &skepu_globalSize, &skepu_localSize, 0, NULL, NULL);
		SKEPU_CL_CHECK_ERROR(skepu_err, "Error launching MapReduce kernel");
	}

	static void reduceOnly
	(
		size_t skepu_deviceID, size_t skepu_localSize, size_t skepu_globalSize,
	//	skepu::backend::DeviceMemPointer_CL<{{REDUCE_RESULT_CPU}}> *skepu_input, skepu::backend::DeviceMemPointer_CL<{{REDUCE_RESULT_CPU}}> *skepu_output,
		{{HOST_KERNEL_PARAMS_REDUCE_ONLY}}
		size_t skepu_n, size_t skepu_sharedMemSize
	)
	{
		cl_kernel skepu_kernel = kernels(skepu_deviceID, KERNEL_REDUCE);
		skepu_kernel = skepu::backend::cl_helpers::setKernelArgs(skepu_kernel,
		//	skepu_input->getDeviceDataPointer(), skepu_output->getDeviceDataPointer(),
			{{KERNEL_ARGS_REDUCE_ONLY}} skepu_n);
		{{LOCAL_ARGS_REDUCE_ONLY}}
		cl_int skepu_err = skepu::backend::enqueueNDRangeKernel(skepu::backend::Environment<int>::getInstance()->m_devices_CL.at(skepu_deviceID)->getQueue(), skepu_kernel, 1, NULL, &skepu_globalSize, &skepu_localSize, 0, NULL, NULL);
		SKEPU_CL_CHECK_ERROR(skepu_err, "Error launching MapReduce reduce-only kernel");
	}

	{{PARTIAL_HOST_FUNCTIONS}}
};
)~~~";



// Each returned value is reduced separately, in a local array of its own: a kernel argument for each value, sized by the host (see localArguments_CL).
static std::string multiValueKernels_CL(UserFunction &mapFunc)
{
	std::vector<std::string> types;
	for (const std::string &type : mapFunc.multipleReturnTypes)
		types.push_back(multipleMemberTypeCL(type));

	auto eachValue = [&](const std::function<std::string(size_t, const std::string &)> &text)
	{
		std::string all;
		for (size_t k = 0; k < types.size(); ++k)
			all += text(k, types[k]);
		return all;
	};
	auto name = [](const char *base, size_t k) { return std::string(base) + std::to_string(k); };

	const std::string results = eachValue([&](size_t k, const std::string &type) { return "\t" + type + " " + name("skepu_result_", k) + ";\n"; });
	std::string localParams;
	for (size_t k = 0; k < types.size(); ++k)
		localParams += "__local " + types[k] + " *" + name("skepu_sdata_", k) + (k + 1 < types.size() ? ", " : "");
	std::string tree;
	for (size_t half = 512; half >= 1; half /= 2)
		tree += "\tif (skepu_blockSize >= " + std::to_string(2 * half) + ") { if (skepu_tid < " + std::to_string(half) + " && skepu_tid + " + std::to_string(half) + " < skepu_valid) { "
			+ eachValue([&](size_t k, const std::string &) { return name("skepu_sdata_", k) + "[skepu_tid] = {{FUNCTION_NAME_REDUCE}}(" + name("skepu_sdata_", k) + "[skepu_tid], "
				+ name("skepu_sdata_", k) + "[skepu_tid + " + std::to_string(half) + "]); "; })
			+ "} barrier(CLK_LOCAL_MEM_FENCE); }\n";

	const std::string first = eachValue([&](size_t k, const std::string &) { return "\t\t" + name("skepu_result_", k) + " = skepu_out_temp.e" + std::to_string(k) + ";\n"; });
	const std::string next = eachValue([&](size_t k, const std::string &) { return "\t\t" + name("skepu_result_", k) + " = {{FUNCTION_NAME_REDUCE}}(" + name("skepu_result_", k) + ", skepu_out_temp.e" + std::to_string(k) + ");\n"; });
	const std::string store = eachValue([&](size_t k, const std::string &) { return "\t" + name("skepu_sdata_", k) + "[skepu_tid] = " + name("skepu_result_", k) + ";\n"; });
	const std::string write = eachValue([&](size_t k, const std::string &) { return "\t\t" + name("skepu_output_", k) + "[get_group_id(0)] = " + name("skepu_sdata_", k) + "[skepu_tid];\n"; });
	const std::string firstOnly = eachValue([&](size_t k, const std::string &) { return "\t\t" + name("skepu_result_", k) + " = " + name("skepu_output_", k) + "[skepu_i];\n"; });
	const std::string nextOnly = eachValue([&](size_t k, const std::string &) { return "\t\t" + name("skepu_result_", k) + " = {{FUNCTION_NAME_REDUCE}}(" + name("skepu_result_", k) + ", " + name("skepu_output_", k) + "[skepu_i]);\n"; });

	return std::string(R"~~~(
__kernel void {{KERNEL_NAME}}(
	{{KERNEL_PARAMS}}
	{{SIZE_PARAMS}}
	{{STRIDE_PARAMS}}
	size_t skepu_n,
	size_t skepu_base,
	)~~~" + localParams + R"~~~(
)
{
	size_t skepu_blockSize = get_local_size(0);
	size_t skepu_tid = get_local_id(0);
	size_t skepu_global_id = get_group_id(0) * skepu_blockSize + skepu_tid;
	size_t skepu_i = get_group_id(0) * skepu_blockSize + skepu_tid;
	size_t skepu_gridSize = skepu_blockSize * get_num_groups(0);
	size_t skepu_blockStart = get_group_id(0) * skepu_blockSize;
	size_t skepu_valid = (skepu_blockStart < skepu_n) ? ((skepu_n - skepu_blockStart < skepu_blockSize) ? skepu_n - skepu_blockStart : skepu_blockSize) : 0;
	{{CONTAINER_PROXIES}}
	{{STRIDE_INIT}}
)~~~") + results + R"~~~(
	if (skepu_i < skepu_n)
	{
		{{RANDOM_INIT}}
		{{INDEX_INITIALIZER}}
		{{CONTAINER_PROXIE_INNER}}
		{{MULTI_TYPE}} skepu_out_temp = {{FUNCTION_NAME_MAP}}({{MAP_ARGS}});
)~~~" + first + R"~~~(
		skepu_i += skepu_gridSize;
	}

	while (skepu_i < skepu_n)
	{
		{{RANDOM_INIT}}
		{{INDEX_INITIALIZER}}
		{{CONTAINER_PROXIE_INNER}}
		{{MULTI_TYPE}} skepu_out_temp = {{FUNCTION_NAME_MAP}}({{MAP_ARGS}});
)~~~" + next + R"~~~(
		skepu_i += skepu_gridSize;
	}

)~~~" + store + "\tbarrier(CLK_LOCAL_MEM_FENCE);\n\n" + tree + R"~~~(
	if (skepu_tid == 0)
	{
)~~~" + write + R"~~~(	}
}

__kernel void {{KERNEL_NAME}}_ReduceOnly(
	{{KERNEL_PARAMS_REDUCE_ONLY}}
	size_t skepu_n,
	)~~~" + localParams + R"~~~(
)
{
	size_t skepu_blockSize = get_local_size(0);
	size_t skepu_tid = get_local_id(0);
	size_t skepu_i = get_group_id(0) * skepu_blockSize + get_local_id(0);
	size_t skepu_gridSize = skepu_blockSize * get_num_groups(0);
	size_t skepu_blockStart = get_group_id(0) * skepu_blockSize;
	size_t skepu_valid = (skepu_blockStart < skepu_n) ? ((skepu_n - skepu_blockStart < skepu_blockSize) ? skepu_n - skepu_blockStart : skepu_blockSize) : 0;
)~~~" + results + R"~~~(
	if (skepu_i < skepu_n)
	{
)~~~" + firstOnly + R"~~~(		skepu_i += skepu_gridSize;
	}

	while (skepu_i < skepu_n)
	{
)~~~" + nextOnly + R"~~~(		skepu_i += skepu_gridSize;
	}

)~~~" + store + "\tbarrier(CLK_LOCAL_MEM_FENCE);\n\n" + tree + R"~~~(
	if (skepu_tid == 0)
	{
)~~~" + write + R"~~~(	}
}
)~~~";
}

// The local memory of a kernel: one buffer shared by the threads of a group, or a buffer for each value that the map function returns (as many elements as threads)
static std::string localArguments_CL(UserFunction &mapFunc, const std::string &firstArgument)
{
	if (mapFunc.multipleReturnTypes.empty())
		return "clSetKernelArg(skepu_kernel, " + firstArgument + ", skepu_sharedMemSize, NULL);";
	std::string text;
	for (size_t k = 0; k < mapFunc.multipleReturnTypes.size(); ++k)
		text += "clSetKernelArg(skepu_kernel, " + firstArgument + " + " + std::to_string(k) + ", sizeof(" + mapFunc.multipleReturnTypes[k] + ") * skepu_localSize, NULL);\n\t\t";
	return text;
}

std::string createMapReduceKernelProgram_CL(SkeletonInstance &instance, UserFunction &mapFunc, UserFunction &reduceFunc, std::string dir)
{
	std::stringstream sourceStream, SSKernelParamList, SSMapFuncArgs, SSHostKernelParamList, SSKernelArgs;
	std::stringstream SSKernelParamListRO, SSHostKernelParamListRO, SSKernelArgsRO;
	std::stringstream SSStrideParams, SSStrideArgs, SSStrideInit;
	IndexCodeGen indexInfo = indexInitHelper_CL(mapFunc);
	bool first = !indexInfo.hasIndex;
	SSMapFuncArgs << indexInfo.mapFuncParam;
	
	handleOutputs_CL(mapFunc, SSHostKernelParamList, SSKernelParamList, SSKernelArgs, true);
	handleOutputs_reduceOnly_CL(mapFunc, SSHostKernelParamListRO, SSKernelParamListRO, SSKernelArgsRO, true);
	std::string randomInit;
	handleRandomParam_CL(mapFunc, sourceStream, SSMapFuncArgs, SSHostKernelParamList, SSKernelParamList, SSKernelArgs, first, &randomInit);
	// a stream for each element of the slice
	if (!randomInit.empty())
		randomInit = "size_t skepu_global_prng_id = skepu_i; " + randomInit;
	
	// A function with slice arguments and an index reduces into containers: the work items go over the elements of the output and the chunks of the slices
	const bool partial = mapFunc.reducesIntoContainers();
	if (partial)
	{
		for (UserFunction::RandomAccessParam& param : mapFunc.anyContainerParams)
			if (param.containerType == ContainerType::MatRow || param.containerType == ContainerType::MatCol)
				SkePUAbort("ERROR: MapReduce into containers over slices on OpenCL: no MatRow or MatCol arguments");
	}

	size_t stride_counter = 0;
	for (UserFunction::Param& param : mapFunc.elwiseParams)
	{
		if (!first) { SSMapFuncArgs << ", "; }
		SSStrideParams << "int skepu_stride_" << stride_counter << ", ";
		SSStrideArgs << "skepu_strides[" << stride_counter << "], ";
		SSStrideInit << "if (skepu_stride_" << stride_counter << " < 0) { " << param.name << " += (-skepu_n + 1) * skepu_stride_" << stride_counter << "; }\n";
		SSKernelParamList << "__global " << param.typeNameOpenCL() << " * " << param.name << ", ";
		SSHostKernelParamList << "skepu::backend::DeviceMemPointer_CL<const " << param.resolvedTypeName << "> * " << param.name << ", ";
		SSKernelArgs << param.name << "->getDeviceDataPointer(), ";
		SSMapFuncArgs << param.name << "[skepu_i * skepu_stride_" << stride_counter++ << "]";
		first = false;
	}
	
	auto argsInfo = handleRandomAccessAndUniforms_CL(mapFunc, SSMapFuncArgs, SSHostKernelParamList, SSKernelParamList, SSKernelArgs, first, SliceChoice::Number);
	handleUserTypesConstantsAndPrecision_CL({&mapFunc, &reduceFunc}, sourceStream);
	
	proxyCodeGenHelper_CL(argsInfo.containerProxyTypes, sourceStream);

	std::set<UserFunction*> emittedUFs;
	if (mapFunc.refersTo(reduceFunc))
		sourceStream << generateUserFunctionCode_CL(mapFunc, emittedUFs);
	else if (reduceFunc.refersTo(mapFunc))
		sourceStream << generateUserFunctionCode_CL(reduceFunc, emittedUFs);
	else
		sourceStream << generateUserFunctionCode_CL(mapFunc, emittedUFs) << generateUserFunctionCode_CL(reduceFunc, emittedUFs);

	if (mapFunc.multipleReturnTypes.size() > 0)
		sourceStream << multiValueKernels_CL(mapFunc);
	else
		sourceStream << MapReduceKernelTemplate_CL << ReduceKernelTemplate_CL;

	// The arguments of the kernels over slices: the same user function arguments as for the other kernels, in a list of their own
	std::stringstream SSMapFuncArgsP, SSHostKernelParamListP, SSKernelParamListP, SSKernelArgsP;
	RandomAccessAndScalarsResult argsInfoP;
	PartialSources_CL partialSources;
	if (partial)
	{
		SSMapFuncArgsP << indexInfo.mapFuncParam;
		bool firstP = !indexInfo.hasIndex;
		argsInfoP = handleRandomAccessAndUniforms_CL(mapFunc, SSMapFuncArgsP, SSHostKernelParamListP, SSKernelParamListP, SSKernelArgsP, firstP);
		partialSources = partialSources_CL(mapFunc, reduceFunc);
		sourceStream << partialSources.kernels;
	}
	
	std::stringstream SSKernelName;
	SSKernelName << instance << "_" << transformToCXXIdentifier(ResultName) << "_MapReduceKernel_" << mapFunc.uniqueName << "_" << reduceFunc.uniqueName << "_arity_" << mapFunc.Varity << "uid_" << GlobalSkeletonIndex++;
	const std::string kernelName = SSKernelName.str();
	std::stringstream SSKernelArgCount, SSKernelArgCountRO;
	SSKernelArgCount << mapFunc.numKernelArgsCL() + 2 + indexInfo.sizeParamCount + stride_counter;
	SSKernelArgCountRO << 1 + std::max<size_t>(1, mapFunc.multipleReturnTypes.size());
	
	std::stringstream SSStrideCount;
	SSStrideCount << mapFunc.elwiseParams.size();
	
	std::ofstream FSOutFile {dir + "/" + kernelName + "_cl_source.inl"};
	FSOutFile << specializableKernels_CL(templateString(Constructor,
	{
		{"{{OPENCL_KERNEL}}",          sourceStream.str()},
		{"{{PARTIAL_KERNEL_CREATE}}",  partial ? PartialKernelCreate : ""},
		{"{{PARTIAL_HOST_FUNCTIONS}}", partial ? partialSources.hostFunctions : ""},
		{"{{HOST_KERNEL_PARAMS_PARTIAL}}",     SSHostKernelParamListP.str()},
		{"{{KERNEL_PARAMS_PARTIAL}}",          SSKernelParamListP.str()},
		{"{{KERNEL_ARGS_PARTIAL}}",            SSKernelArgsP.str()},
		{"{{MAP_ARGS_PARTIAL}}",               SSMapFuncArgsP.str()},
		{"{{CONTAINER_PROXIES_PARTIAL}}",      argsInfoP.proxyInitializer},
		{"{{CONTAINER_PROXIE_INNER_PARTIAL}}", argsInfoP.proxyInitializerInner},
		{"{{KERNEL_CLASS}}",           "CLWrapperClass_" + kernelName},
		{"{{KERNEL_ARGS}}",            SSKernelArgs.str()},
		{"{{KERNEL_ARG_COUNT}}",       SSKernelArgCount.str()},
		{"{{HOST_KERNEL_PARAMS}}",     SSHostKernelParamList.str()},
		{"{{CONTAINER_PROXIES}}",      argsInfo.proxyInitializer},
		{"{{CONTAINER_PROXIE_INNER}}", argsInfo.proxyInitializerInner},
		{"{{KERNEL_PARAMS}}",          SSKernelParamList.str()},
		{"{{MAP_ARGS}}",               SSMapFuncArgs.str()},
		{"{{REDUCE_RESULT_TYPE}}",     reduceFunc.returnTypeNameOpenCL()},
		{"{{REDUCE_RESULT_CPU}}",      reduceFunc.resolvedReturnTypeName},
		{"{{MAP_RESULT_TYPE}}",        mapFunc.returnTypeNameOpenCL()},
		{"{{FUNCTION_NAME_MAP}}",      mapFunc.uniqueName},
		{"{{FUNCTION_NAME_REDUCE}}",   reduceFunc.uniqueName},
		{"{{KERNEL_NAME}}",            kernelName},
		{"{{INDEX_INITIALIZER}}",      indexInfo.indexInit},
		{"{{RANDOM_INIT}}",            randomInit},
		{"{{SIZE_PARAMS}}",            indexInfo.sizeParams},
		{"{{SIZE_ARGS}}",              indexInfo.sizeArgs},
		{"{{SIZES_TUPLE_PARAM}}",      indexInfo.sizesTupleParam},
		{"{{STRIDE_PARAMS}}",          SSStrideParams.str()},
		{"{{STRIDE_ARGS}}",            SSStrideArgs.str()},
		{"{{STRIDE_COUNT}}",           SSStrideCount.str()},
		{"{{STRIDE_INIT}}",            SSStrideInit.str()},
		{"{{TEMPLATE_HEADER}}",        indexInfo.templateHeader},
		{"{{MULTI_TYPE}}",             mapFunc.multiReturnTypeNameGPU()},
		
		{"{{KERNEL_ARGS_REDUCE_ONLY}}",            SSKernelArgsRO.str()},
		{"{{KERNEL_PARAMS_REDUCE_ONLY}}",          SSKernelParamListRO.str()},
		{"{{HOST_KERNEL_PARAMS_REDUCE_ONLY}}",     SSHostKernelParamListRO.str()},
		{"{{KERNEL_ARG_COUNT_REDUCE_ONLY}}",       SSKernelArgCountRO.str()},
		{"{{LOCAL_ARGS}}",             localArguments_CL(mapFunc, SSKernelArgCount.str())},
		{"{{LOCAL_ARGS_REDUCE_ONLY}}", localArguments_CL(mapFunc, SSKernelArgCountRO.str())}
	}), &mapFunc);

	return kernelName;
}
