// The Metal kernels of skepu::KernelSpecialization. skepu-tool puts a line "//skepu-specialize <kernel> <buffer>:<words>:<bytes>:<constant> ..." into the source
// of a kernel with configuration arguments: the words of the argument in that buffer, each of that many bytes, are the function constants from that index.
#pragma once

#ifdef SKEPU_METAL

#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "../../impl/specialization.hpp"
#include "metal_api.h"

namespace skepu
{
	namespace backend
	{
		namespace metal
		{
			struct SpecializableKernel
			{
				struct Argument { unsigned buffer, words, bytes, constant; };

				const char *source = nullptr;
				std::string entry;
				std::vector<skepu_mtl_constant> constants;   // those of the generic pipeline
				bool inspected = false;
				std::vector<Argument> arguments;             // the configuration arguments
				std::map<std::vector<unsigned long long>, skepu_mtl_pipeline *> variants;   // by the values of those arguments

				void inspect()
				{
					this->inspected = true;
					const std::string marker = "//skepu-specialize " + this->entry + " ";
					const char *line = std::strstr(this->source, marker.c_str());
					if (!line)
						return;
					line += marker.size();
					std::istringstream words(std::string(line, std::strcspn(line, "\n")));
					for (std::string word; words >> word;)
					{
						Argument a;
						if (std::sscanf(word.c_str(), "%u:%u:%u:%u", &a.buffer, &a.words, &a.bytes, &a.constant) == 4)
							this->arguments.push_back(a);
					}
				}
			};

			struct SpecializableKernels
			{
				std::mutex mutex;
				std::map<skepu_mtl_pipeline *, SpecializableKernel> byPipeline;   // by the generic pipeline

				// not destroyed: skeletons can run while the program exits
				static SpecializableKernels &get() { static SpecializableKernels &kernels = *new SpecializableKernels; return kernels; }
			};

			inline void registerKernel(skepu_mtl_pipeline *pipeline, const char *source, const char *entry, std::vector<skepu_mtl_constant> constants = {})
			{
				if (!pipeline)
					return;
				SpecializableKernels &kernels = SpecializableKernels::get();
				std::lock_guard<std::mutex> lock(kernels.mutex);
				SpecializableKernel &kernel = kernels.byPipeline[pipeline];
				kernel.source = source;
				kernel.entry = entry;
				kernel.constants = std::move(constants);
			}

			//! The pipeline to launch: one specialized for the arguments if it exists or KernelSpecialization is active, else the given one. The given one also if the
			//! specialized one cannot have threadgroups of the launch size.
			inline skepu_mtl_pipeline *selectPipeline(skepu_mtl_pipeline *pipeline, const skepu_mtl_arg *args, unsigned count, size_t groupThreads)
			{
				if (!KernelSpecialization::active() && KernelSpecialization::built() == 0)
					return pipeline;
				SpecializableKernels &kernels = SpecializableKernels::get();
				std::lock_guard<std::mutex> lock(kernels.mutex);
				auto registered = kernels.byPipeline.find(pipeline);
				if (registered == kernels.byPipeline.end())
					return pipeline;
				SpecializableKernel &known = registered->second;
				if (!known.inspected)
					known.inspect();
				if (known.arguments.empty())
					return pipeline;

				std::vector<unsigned long long> key;
				for (SpecializableKernel::Argument const &argument : known.arguments)
				{
					const skepu_mtl_arg *found = nullptr;
					for (unsigned i = 0; i < count; ++i)
						if (args[i].kind == SKEPU_MTL_BYTES && args[i].index == argument.buffer)
							found = &args[i];
					if (!found || found->size < static_cast<size_t>(argument.words) * argument.bytes)
						return pipeline;
					for (unsigned w = 0; w < argument.words; ++w)
					{
						unsigned long long value = 0;   // the device is little-endian
						std::memcpy(&value, static_cast<const char *>(found->data) + w * argument.bytes, argument.bytes);
						key.push_back(value);
					}
				}

				auto variant = known.variants.find(key);
				if (variant == known.variants.end())
				{
					if (!KernelSpecialization::active())
						return pipeline;

					std::vector<skepu_mtl_constant> constants = known.constants;
					std::string options;
					size_t value = 0;
					for (SpecializableKernel::Argument const &argument : known.arguments)
					{
						options += (options.empty() ? "buffer" : " buffer") + std::to_string(argument.buffer) + "=";
						for (unsigned w = 0; w < argument.words; ++w, ++value)
						{
							constants.push_back({argument.constant + w, 1, key[value]});
							options += (w ? "," : "") + std::to_string(static_cast<long long>(key[value]));
						}
					}
					char message[4096] = "";
#ifdef SKEPU_TRACING
					auto const scope = tracing::LaunchingInstance::ofThread().compileScope();
#endif
					BuildTrace build;
					skepu_mtl_pipeline *built = skepu_mtl_make_pipeline(known.source, known.entry.c_str(), constants.data(), static_cast<unsigned>(constants.size()), message, sizeof(message));
					build.finish(("specialized " + known.entry).c_str(), options, std::strlen(known.source), built != nullptr, message);
					if (!built)
						SKEPU_ERROR("Error building the specialized Metal kernel '" << known.entry << "': " << message);
					variant = known.variants.emplace(std::move(key), built).first;
					++KernelSpecialization::built();
				}
				return skepu_mtl_max_threads(variant->second) >= groupThreads ? variant->second : pipeline;
			}

			// skepu_mtl_dispatch and its variants, with the pipeline selected
			inline skepu_mtl_fence *dispatch(skepu_mtl_pipeline *pipeline, const char *label, const skepu_mtl_arg *args, unsigned count,
				size_t threadsOrGroups, size_t groupSize, int wholeGroups)
			{
				return skepu_mtl_dispatch(selectPipeline(pipeline, args, count, groupSize), label, args, count, threadsOrGroups, groupSize, wholeGroups);
			}

			inline skepu_mtl_fence *dispatch2d(skepu_mtl_pipeline *pipeline, const char *label, const skepu_mtl_arg *args, unsigned count,
				size_t width, size_t height, size_t groupWidth, size_t groupHeight)
			{
				return skepu_mtl_dispatch2d(selectPipeline(pipeline, args, count, groupWidth * groupHeight), label, args, count, width, height, groupWidth, groupHeight);
			}

			inline skepu_mtl_fence *dispatch2dTile(skepu_mtl_pipeline *pipeline, const char *label, const skepu_mtl_arg *args, unsigned count,
				size_t width, size_t height, size_t groupWidth, size_t groupHeight, size_t threadgroupBytes)
			{
				return skepu_mtl_dispatch2d_tile(selectPipeline(pipeline, args, count, groupWidth * groupHeight), label, args, count, width, height,
					groupWidth, groupHeight, threadgroupBytes);
			}
		}
	}
}

#endif // SKEPU_METAL
