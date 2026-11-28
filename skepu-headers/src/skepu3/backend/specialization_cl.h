// The kernels of skepu::KernelSpecialization. Into a kernel with configuration arguments, skepu-tool puts, under SKEPU_SPECIALIZE_<kernel>,
// an assignment of SKEPU_ARG_<index> to each of them.
#pragma once

#ifdef SKEPU_OPENCL

#include <cctype>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "environment.h"
#include "skepu_opencl_helpers.h"

namespace skepu
{
	namespace backend
	{
		namespace cl_helpers
		{
			struct SpecializableKernel
			{
				bool inspected = false;
				std::string name, source;
				Device_CL *device = nullptr;
				std::vector<size_t> arguments;   // the indices of the configuration arguments
				std::map<std::vector<unsigned long long>, cl_kernel> variants;   // by the values of those
			};

			inline void inspectKernel(cl_kernel kernel, SpecializableKernel &result)
			{
				result.inspected = true;
				cl_program program;
				cl_context context;
				char name[1024] = "";
				size_t length = 0;
				SKEPU_CL_CHECK_ERROR(clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, sizeof(name), name, NULL), "Error querying a kernel");
				SKEPU_CL_CHECK_ERROR(clGetKernelInfo(kernel, CL_KERNEL_PROGRAM, sizeof(program), &program, NULL), "Error querying a kernel");
				SKEPU_CL_CHECK_ERROR(clGetKernelInfo(kernel, CL_KERNEL_CONTEXT, sizeof(context), &context, NULL), "Error querying a kernel");
				SKEPU_CL_CHECK_ERROR(clGetProgramInfo(program, CL_PROGRAM_SOURCE, 0, NULL, &length), "Error querying a program");
				std::string source(length, '\0');
				SKEPU_CL_CHECK_ERROR(clGetProgramInfo(program, CL_PROGRAM_SOURCE, length, &source[0], NULL), "Error querying a program");
				source.resize(std::string(source.c_str()).size());
				result.name = name;

				const std::string guard = "#ifdef SKEPU_SPECIALIZE_" + result.name + "\n";
				const size_t begin = source.find(guard);
				if (begin == std::string::npos)
					return;
				const size_t end = source.find("#endif", begin);
				const std::string macro = "SKEPU_ARG_";
				for (size_t at = source.find(macro, begin); at < end; at = source.find(macro, at + 1))
					result.arguments.push_back(std::stoul(source.substr(at + macro.size())));

				cl_uint devices = 0;
				SKEPU_CL_CHECK_ERROR(clGetProgramInfo(program, CL_PROGRAM_NUM_DEVICES, sizeof(devices), &devices, NULL), "Error querying a program");
				std::vector<cl_device_id> ids(devices);
				SKEPU_CL_CHECK_ERROR(clGetProgramInfo(program, CL_PROGRAM_DEVICES, devices * sizeof(cl_device_id), ids.data(), NULL), "Error querying a program");
				for (Device_CL *device : Environment<int>::getInstance()->m_devices_CL)
					if (!ids.empty() && device->getContext() == context && device->getDeviceID() == ids[0])
					{
						result.device = device;
						break;
					}
				if (result.device)
					result.source = std::move(source);
				else
					result.arguments.clear();
			}

			//! The kernel to launch for the arguments: a specialized one if there is one or one is to be built, else the given one
			inline cl_kernel selectKernel(cl_kernel kernel, KernelArgValue const *values, size_t count)
			{
				// not destroyed: skeletons can run while the program exits
				static std::mutex &mutex = *new std::mutex;
				static std::map<cl_kernel, SpecializableKernel> &kernels = *new std::map<cl_kernel, SpecializableKernel>;
				std::lock_guard<std::mutex> lock(mutex);

				SpecializableKernel &known = kernels[kernel];
				if (!known.inspected)
					inspectKernel(kernel, known);
				if (known.arguments.empty())
					return kernel;

				std::vector<unsigned long long> key;
				for (size_t argument : known.arguments)
				{
					if (argument >= count || !values[argument].integral)
						return kernel;
					key.push_back(values[argument].bits);
				}
				auto found = known.variants.find(key);
				if (found != known.variants.end())
					return found->second;
				if (!KernelSpecialization::active())
					return kernel;

				std::string options = "-DSKEPU_SPECIALIZE_" + known.name;
				for (size_t argument : known.arguments)
				{
					KernelArgValue const &value = values[argument];
					options += " -DSKEPU_ARG_" + std::to_string(argument) + "="
						+ (value.is_signed ? std::to_string(static_cast<long long>(value.bits)) : std::to_string(value.bits) + "UL");
				}
#ifdef SKEPU_TRACING
				auto const scope = tracing::LaunchingInstance::ofThread().compileScope();
#endif
				cl_program program = buildProgram(known.device, known.source, options, 0, "specialized " + known.name);
				cl_int err;
				cl_kernel variant = clCreateKernel(program, known.name.c_str(), &err);
				SKEPU_CL_CHECK_ERROR(err, "Error creating the specialized kernel '" << known.name << "'");
				clReleaseProgram(program);   // the kernel keeps it
				known.variants.emplace(std::move(key), variant);
				++KernelSpecialization::built();
				return variant;
			}
		}
	}
}

#endif // SKEPU_OPENCL
