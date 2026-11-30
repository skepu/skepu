/*! \file mapreduce_cl.inl
 *  \brief Contains the definitions of OpenCL specific member functions for the MapReduce skeleton.
 */

#ifdef SKEPU_OPENCL

namespace skepu
{
	namespace backend
	{
		template<typename T>
		DeviceMemPointer_CL<T> makeTempReduceMemPointer(T *res, size_t numBlocks, Device_CL *device)
		{
			return DeviceMemPointer_CL<T>(res, numBlocks, device);
		}


		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs>
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::mapReduceSingle_CL(size_t deviceID, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args)
		{
			Ret startValue = res;
			auto aArgs  = std::forward_as_tuple(get<AI>(std::forward<CallArgs>(args)...)...);
			
			const size_t numThreads = this->m_selected_spec->GPUThreads();
			const size_t numBlocks = std::max<size_t>(1, std::min(size / numThreads, this->m_selected_spec->GPUBlocks()));
			Device_CL *device = this->m_environment->m_devices_CL[deviceID];
			
			SKEPU_DEBUG_TEXT_LEVEL1("OpenCL MapReduce: numThreads = " << numThreads << ", numBlocks = " << numBlocks);
			
			// Copies the elements to the device
			auto elwiseMemP = std::make_tuple(get<EI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<EI>(std::forward<CallArgs>(args)...).getAddress() + startIdx, size * abs(this->m_strides[EI]), device, true)...);
			auto anyMemP    = std::make_tuple(std::get<AI-arity>(aArgs).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...).getAddress(),
				get<AI>(std::forward<CallArgs>(args)...).size(), device, hasReadAccess(MapFunc::anyAccessMode[AI-arity]))...);
			
			// Create the output memory
		//	auto outMemP = std::make_tuple(makeTempReduceMemPointer(&get_or_return<OI>(res), numBlocks, device)...);
			auto outMemP = std::make_tuple(
				new DeviceMemPointer_CL<typename return_type_index<typename MapFunc::Ret, OI>::type>(&get_or_return<OI>(res), numBlocks, device, "Internal (reduce-temp)"
			)...);
#ifdef SKEPU_TRACING
			std::get<0>(outMemP)->m_container_id = UniqueIdentifier::generate();
#endif
			
			size_t threads = std::min<size_t>(size, numBlocks * numThreads);
			auto random = this->template prepareRandom_CL<MapFunc::randomCount>(size, threads);
			auto randomMemP = random.updateDevice_CL(random.getAddress(), threads, device, true);
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			
			CLKernel::mapReduce (
				deviceID, numThreads, numBlocks * numThreads,
				std::get<OI>(outMemP)...,
				randomMemP,
				device_mem_pointer_const_cast(std::get<EI>(elwiseMemP))...,
				cl_helpers::kernelProxyArg(get<AI>(std::forward<CallArgs>(args)...).getParent(), std::get<AI-arity>(anyMemP), std::tuple_element_t<AI-arity, typename MapFunc::ProxyTags>{})...,
				get<CI>(std::forward<CallArgs>(args)...)...,
				size_info(defaultDim{}, this->default_size_i, this->default_size_j, this->default_size_k, this->default_size_l, get<EI>(std::forward<CallArgs>(args)...)...),
				// the base of the indices that the kernel computes; the data is at startIdx
				size, startIdx + index_base_of_first_elwise<sizeof...(EI)>(std::forward<CallArgs>(args)...) + this->m_default_origin, this->m_strides,
				sizeof(Ret) * numThreads
			);
			
			CLKernel::reduceOnly (
				deviceID, numThreads, numThreads,
				std::get<OI>(outMemP)...,
			//	std::get<OI>(outMemP)...,
				numBlocks, sizeof(Ret) * numThreads
			);
			
			// Copy back result
			SKEPU_EXPAND(std::get<AI-arity>(anyMemP)->changeDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));
			SKEPU_EXPAND(std::get<OI>(outMemP)->changeDeviceData());

			auto trace_call = [&]([[maybe_unused]] auto &result)
			{
				SKEPU_TRACE_DEVICE_END_CL(trace_handle);
				SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {size}, tracing::scalar_output_labels(result),
					{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
					{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
					tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
					this->template randomID<MapFunc::randomCount>()
				);
			};

			// a single value is waited for when the program reads it
			if constexpr (std::is_same_v<scalar_wrapper_t<typename MapFunc::Ret>, Scalar<Ret>>)
			{
				auto result = pendingScalar_CL(*std::get<0>(outMemP), device, [startValue, apply = this->m_apply_start](Ret value)
				{
					return apply ? ReduceFunc::CPU(value, startValue) : value;
				});
				SKEPU_EXPAND(delete std::get<OI>(outMemP));
				trace_call(result);
				return result;
			}
			else
			{
				{
					SKEPU_TRACE_RESULT_WAIT
					SKEPU_EXPAND(std::get<OI>(outMemP)->copyDeviceToHost(1));
				}
				SKEPU_EXPAND(delete std::get<OI>(outMemP));

			//	return ReduceFunc::CPU(res, startValue);
				if (this->m_apply_start)
					SKEPU_EXPAND(get_or_return<OI>(res) = ReduceFunc::CPU(get_or_return<OI>(res), get_or_return<OI>(startValue)));

				auto result = scalar_wrapper_t<typename MapFunc::Ret>(res);
				trace_call(result);
				return result;
			}
		}
		
		
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs>
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::mapReduceNumDevices_CL(size_t numDevices, size_t startIdx, size_t size, pack_indices<OI...>, pack_indices<EI...> ei, pack_indices<AI...> ai, pack_indices<CI...> ci, Ret &res, CallArgs&&... args)
		{
			auto aArgs  = std::forward_as_tuple(get<AI>(std::forward<CallArgs>(args)...)...);
			
			const size_t numElemPerSlice = size / numDevices;
			const size_t rest = size % numDevices;
			
			Ret result[numDevices];//[sizeof...(OI)];
			// (by pointer: a DeviceMemPointer_CL that is copied would release its memory more than once)
			std::vector<std::tuple<std::unique_ptr<DeviceMemPointer_CL<typename return_type_index<typename MapFunc::Ret, OI>::type>>...>> outMemP;
			auto geometry = [&](size_t i)
			{
				const size_t numElem = numElemPerSlice + (i == numDevices - 1 ? rest : 0);
				const size_t numThreads = this->m_selected_spec->GPUThreads();
				const size_t numBlocks = std::max<size_t>(1, std::min(numElem / numThreads, this->m_selected_spec->GPUBlocks()));
				const size_t threads = std::min<size_t>(numElem, numBlocks * numThreads);
				return std::make_tuple(numElem, numThreads, numBlocks, threads);
			};
			// the slice of each device: its numbers follow those of the previous devices
			auto random = this->template prepareDeviceRandom_CL<MapFunc::randomCount>(numDevices, [&](size_t i)
			{
				const auto sizes = geometry(i);
				return std::make_pair(std::get<0>(sizes), std::get<3>(sizes));
			});
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);

			for (size_t i = 0; i < numDevices; ++i)
			{
				const auto [numElem, numThreads, numBlocks, threads] = geometry(i);
				Device_CL *device = this->m_environment->m_devices_CL[i];
				const size_t baseIndex = startIdx + i * numElemPerSlice;
				
				SKEPU_DEBUG_TEXT_LEVEL1("OpenCL MapReduce: device = " << i << ", numThreads = " << numThreads << ", numBlocks = " << numBlocks);
				
				// Copies the elements to the device
				auto elwiseMemP = std::make_tuple(get<EI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<EI>(std::forward<CallArgs>(args)...).getAddress() + (startIdx + strided_slice_offset(this->m_strides[EI], i * numElemPerSlice, numElem, size)), numElem * abs(this->m_strides[EI]), device, true)...);
				auto anyMemP    = std::make_tuple(std::get<AI-arity>(aArgs).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...).getAddress(),
					get<AI>(std::forward<CallArgs>(args)...).size(), device, hasReadAccess(MapFunc::anyAccessMode[AI-arity]))...);
			
				// Create the output memory
		//		outMemP.emplace_back(&result[i], numBlocks, device);
				outMemP.emplace_back(std::make_unique<DeviceMemPointer_CL<typename return_type_index<typename MapFunc::Ret, OI>::type>>(&get_or_return<OI>(result[i]), numBlocks, device, "Internal (reduce-temp)")...);
#ifdef SKEPU_TRACING
				SKEPU_EXPAND(std::get<OI>(outMemP.back())->m_container_id = UniqueIdentifier::generate());
#endif

				auto randomMemP = random[i].updateDevice_CL(random[i].getAddress(), threads, device, true);
				
				CLKernel::mapReduce (
					i, numThreads, numBlocks * numThreads,
					std::get<OI>(outMemP[i]).get()...,
					randomMemP,
					device_mem_pointer_const_cast(std::get<EI>(elwiseMemP))...,
					cl_helpers::kernelProxyArg(get<AI>(std::forward<CallArgs>(args)...).getParent(), std::get<AI-arity>(anyMemP), std::tuple_element_t<AI-arity, typename MapFunc::ProxyTags>{})...,
					get<CI>(std::forward<CallArgs>(args)...)...,
					size_info(defaultDim{}, this->default_size_i, this->default_size_j, this->default_size_k, this->default_size_l, get<EI>(std::forward<CallArgs>(args)...)...),
					numElem, baseIndex + index_base_of_first_elwise<sizeof...(EI)>(std::forward<CallArgs>(args)...) + this->m_default_origin, this->m_strides,
					sizeof(Ret) * numThreads
				);
				
				CLKernel::reduceOnly (
					i, numThreads, numThreads,
					std::get<OI>(outMemP[i]).get()...,
					numBlocks,
					sizeof(Ret) * numThreads
				);
				
				// Copy back result
				SKEPU_EXPAND(std::get<AI-arity>(anyMemP)->changeDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));
				SKEPU_EXPAND(std::get<OI>(outMemP[i])->changeDeviceData());
			}
			
			// Reduces results from each device on the CPU to yield the total result.
			bool seeded = this->m_apply_start;
			for (size_t i = 0; i < numDevices; ++i)
			{
				{
					SKEPU_TRACE_RESULT_WAIT
					SKEPU_EXPAND(std::get<OI>(outMemP[i])->copyDeviceToHost(1));
				}
			//	res = ReduceFunc::CPU(res, result[i]);
				if (!seeded)
				{
					res = result[i];
					seeded = true;
				}
				else
					SKEPU_EXPAND(get_or_return<OI>(res) = ReduceFunc::CPU(get_or_return<OI>(res), get_or_return<OI>(result[i])));
			}

			auto result_w = scalar_wrapper_t<typename MapFunc::Ret>(res);
			SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {size}, tracing::scalar_output_labels(result_w),
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>()
			);
			return result_w;
		}
		
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::CL(size_t startIdx, size_t size, pack_indices<OI...> oi, pack_indices<EI...> ei, pack_indices<AI...> ai, pack_indices<CI...> ci, Ret &res, CallArgs&&... args)
		{
			SKEPU_DEBUG_TEXT_LEVEL1("OpenCL MapReduce: size = " << size << ", maxDevices = " << this->m_selected_spec->devices()
				<< ", maxBlocks = " << this->m_selected_spec->GPUBlocks() << ", maxThreads = " << this->m_selected_spec->GPUThreads());
			
			// a device needs at least one element: no more devices than there are elements to split
			const size_t numDevices = std::min({this->m_selected_spec->devices(), this->m_environment->m_devices_CL.size(), std::max<size_t>(1, size)});
#ifndef SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL
			
			if (numDevices <= 1)
				return mapReduceSingle_CL(0, startIdx, size, oi, ei, ai, ci, res, std::forward<CallArgs>(args)...);

#endif // SKEPU_DEBUG_FORCE_MULTI_GPU_IMPL

			return mapReduceNumDevices_CL(numDevices, startIdx, size, oi, ei, ai, ci, res, std::forward<CallArgs>(args)...);
		}
		
		// The reduction over the slices into the output (a partial reduction): a work item for each (element of the output, chunk of the slices) adds up its chunk,
		// and a second kernel adds up the chunks of each element, with the start value. With several devices each has a part of the elements of the output
		// (and all the slices), so that nothing has to be combined between the devices.
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::PartialCL(size_t total, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			// a device needs at least one element of the output
			const size_t numDevices = std::min({this->m_selected_spec->devices(), this->m_environment->m_devices_CL.size(), std::max<size_t>(1, total)});
			const size_t perDevice = total / numDevices;
			const size_t rest = total % numDevices;

			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			for (size_t d = 0; d < numDevices; ++d)
			{
				Device_CL *device = this->m_environment->m_devices_CL[d];
				const size_t first = d * perDevice;                                  // the first element of the output of this device
				const size_t count = perDevice + (d == numDevices - 1 ? rest : 0);   // and how many it has

				const size_t chunks = partialReductionChunks(count, extent);
				SKEPU_DEBUG_TEXT_LEVEL1("OpenCL MapReduce into containers: device " << d << ", " << count << " elements, " << extent << " slices each, " << chunks << " chunks");

				auto anyMemP = std::make_tuple(get<AI + outArity>(std::forward<CallArgs>(args)...).updateDevice_CL(get<AI + outArity>(std::forward<CallArgs>(args)...).getAddress(),
					get<AI + outArity>(std::forward<CallArgs>(args)...).size(), device, hasReadAccess(MapFunc::anyAccessMode[AI-arity]))...);
				auto outMemP = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress() + first, count, device, false)...);

				// The partial results of each returned value, in host memory of their own
				// not vectors: a vector of bool has no array
				std::tuple<std::unique_ptr<PartialValue<OI>[]>...> backing{std::make_unique<PartialValue<OI>[]>(chunks * count)...};
				std::tuple<std::unique_ptr<DeviceMemPointer_CL<PartialValue<OI>>>...> partials{
					std::make_unique<DeviceMemPointer_CL<PartialValue<OI>>>(std::get<OI>(backing).get(), chunks * count, device, "Internal (reduce-temp)")...};
#ifdef SKEPU_TRACING
				SKEPU_EXPAND(std::get<OI>(partials)->m_container_id = UniqueIdentifier::generate());
#endif

				CLKernel::partial(
					d, count, chunks,
					std::get<OI>(partials).get()...,
					cl_helpers::kernelProxyArg(get<AI + outArity>(std::forward<CallArgs>(args)...), std::get<AI-arity>(anyMemP), std::tuple_element_t<AI-arity, typename MapFunc::ProxyTags>{})...,
					get<CI + outArity>(std::forward<CallArgs>(args)...)...,
					dims, count, extent, chunks, this->m_partial_origin + first
				);
				CLKernel::partialCombine(d, count, std::get<OI>(partials).get()..., std::get<OI>(outMemP)..., chunks, this->m_apply_start, get_or_return<OI>(this->m_start)...);

				SKEPU_EXPAND(std::get<AI-arity>(anyMemP)->changeDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));
				SKEPU_EXPAND(std::get<OI>(outMemP)->changeDeviceData());
			}
			SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {total * extent},
				{get<OI>(std::forward<CallArgs>(args)...).getObjectID()...},
				{},
				{get<AI + outArity>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI + outArity>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>()
			);
		}

	} // end namespace backend
} // end namespace skepu

#endif
