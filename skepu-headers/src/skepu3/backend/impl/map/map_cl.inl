/*! \file map_cl.inl
 *  \brief Contains the definitions of OpenCL specific member functions for the Map skeleton.
 */

#ifdef SKEPU_OPENCL

namespace skepu
{

	inline void synchronize()
	{
		for (size_t i = 0; i < skepu::backend::Environment<int>::getInstance()->m_devices_CL.size(); ++i)
		{
			clFinish(skepu::backend::Environment<int>::getInstance()->m_devices_CL[i]->getQueue());
			SKEPU_TRACE_SYNC_CL(skepu::backend::Environment<int>::getInstance()->m_devices_CL[i], Finish, UniqueIdentifier::null(), std::string())
		}
	}

	namespace backend
	{
		template<size_t arity, typename MapFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void Map<arity, MapFunc, CUDAKernel, CLKernel>
		::mapNumDevices_CL(size_t startIdx, size_t numDevices, size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			constexpr size_t numKernelArgs = numArgs + 3;
			const size_t numElemPerSlice = size / numDevices;
			const size_t rest = size % numDevices;

			for (size_t i = 0; i < numDevices; ++i)
			{
				Device_CL *device = this->m_environment->m_devices_CL[i];
				const size_t numElem = numElemPerSlice + ((i == numDevices-1) ? rest : 0);

				SKEPU_EXPAND(get<EI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<EI>(std::forward<CallArgs>(args)...).getAddress() + (startIdx + strided_slice_offset(this->m_strides[EI], i * numElemPerSlice, numElem, size)), numElem * abs(this->m_strides[EI]), device, false));
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<AI>(std::forward<CallArgs>(args)...).getAddress(), get<AI>(std::forward<CallArgs>(args)...).size(), device, false));
				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress() + (startIdx + strided_slice_offset(this->m_strides[OI], i * numElemPerSlice, numElem, size)), numElem * abs(this->m_strides[OI]), device, false));
			}

			SKEPU_DEBUG_TEXT_LEVEL1("OpenCL Map: numDevices " << numDevices);
			auto geometry = [&](size_t i)
			{
				const size_t numElem = numElemPerSlice + ((i == numDevices-1) ? rest : 0);
				const size_t numThreads = std::min(this->m_selected_spec->GPUThreads(), numElem);
				const size_t numBlocks = std::min(numElem / numThreads + (numElem % numThreads == 0 ? 0 : 1), this->m_selected_spec->GPUBlocks());
				const size_t threads = std::min<size_t>(numElem, numBlocks * numThreads);
				return std::make_tuple(numElem, numThreads, numBlocks, threads);
			};
			// the slice of each device: its numbers follow those of the previous devices
			auto random = this->template prepareDeviceSplit_CL<MapFunc::randomCount>(numDevices, [&](size_t i)
			{
				const auto sizes = geometry(i);
				return std::make_pair(std::get<0>(sizes), std::get<3>(sizes));
			});
			SKEPU_TRACE_START_EVENT(trace_handle);
			SKEPU_TRACE_DEVICE_BEGIN_CL(trace_handle);
			std::vector<cl_event> events(numDevices);

			for (size_t i = 0; i < numDevices; ++i)
			{
				const auto [numElem, numThreads, numBlocks, threads] = geometry(i);
				Device_CL *device = this->m_environment->m_devices_CL[i];
				const size_t baseIndex = startIdx + i * numElemPerSlice;

				SKEPU_DEBUG_TEXT_LEVEL1("OpenCL Map: label = '" << this->getLabel() << "'  device " << i << ", numElem = " << numElem << ", numBlocks = " << numBlocks << ", numThreads = " << numThreads);

				// Copies the elements to the device
				auto elwiseMemP = std::make_tuple(get<EI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<EI>(std::forward<CallArgs>(args)...).getAddress() + (startIdx + strided_slice_offset(this->m_strides[EI], i * numElemPerSlice, numElem, size)), numElem * abs(this->m_strides[EI]), device, true)...);
				auto anyMemP    = std::make_tuple(cl_helpers::proxyArg(get<AI>(std::forward<CallArgs>(args)...).getParent(), device, hasReadAccess(MapFunc::anyAccessMode[AI-arity-outArity]), std::tuple_element_t<AI-arity-outArity, typename MapFunc::ProxyTags>{}, size, std::get<0>(get<0>(std::forward<CallArgs>(args)...).getParent().size_info()))...);
				auto outMemP    = std::make_tuple(get<OI>(std::forward<CallArgs>(args)...).getParent().updateDevice_CL(get<OI>(std::forward<CallArgs>(args)...).getAddress() + (startIdx + strided_slice_offset(this->m_strides[OI], i * numElemPerSlice, numElem, size)), numElem * abs(this->m_strides[OI]), device, abs(this->m_strides[OI]) != 1 /* upload if not unit stride */)...);

				CLKernel::map(
					&events[i], i, numThreads, numBlocks * numThreads,
					std::get<OI>(outMemP)...,
					random[i],
					std::get<EI-outArity>(elwiseMemP)...,
					std::get<AI-arity-outArity>(anyMemP)...,
					get<CI>(std::forward<CallArgs>(args)...)...,
					get<0>(std::forward<CallArgs>(args)...).getParent().size_info(),
					// (the base of the indices that the kernel computes; the data is at baseIndex, which is not the same
					// for a part of a container that is distributed over processes)
					numElem, baseIndex + iterator_index_base(get<0>(std::forward<CallArgs>(args)...)), this->m_strides
				);

				// Make sure the data is marked as changed by the device
				SKEPU_EXPAND(std::get<1>(std::get<AI-arity-outArity>(anyMemP))->changeDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity-outArity])));
				SKEPU_EXPAND(std::get<OI>(outMemP)->changeDeviceData());
			}

			SKEPU_TRACE_DEVICE_END_CL(trace_handle);
			SKEPU_TRACE_CALL(trace_handle, "Map", this, {size},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>()
			);

		//	synchronize();
		}


		template<size_t arity, typename MapFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void Map<arity, MapFunc, CUDAKernel, CLKernel>
		::CL(size_t startIdx, size_t size, pack_indices<OI...> oi, pack_indices<EI...> ei, pack_indices<AI...> ai, pack_indices<CI...> ci, CallArgs&&... args)
		{
			SKEPU_DEBUG_TEXT_LEVEL1("OpenCL Map: label = '" << this->getLabel() << "'  size = " << size << ", maxDevices = " << this->m_selected_spec->devices()
				<< ", maxBlocks = " << this->m_selected_spec->GPUBlocks() << ", maxThreads = " << this->m_selected_spec->GPUThreads());

			// a device needs at least one element: no more devices than there are elements to split
			const size_t numDevices = std::min({this->m_selected_spec->devices(), this->m_environment->m_devices_CL.size(), std::max<size_t>(1, size)});

			// Same method is invoked no matter how many GPUs we use
			this->mapNumDevices_CL(startIdx, numDevices, size, oi, ei, ai, ci, std::forward<CallArgs>(args)...);
		}

	} // namespace backend
} // namespace skepu

#endif
