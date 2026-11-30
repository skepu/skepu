/*! \file mapreduce_cpu.inl
 *  \brief Contains the definitions of CPU specific member functions for the MapReduce skeleton.
 */

namespace skepu
{
	namespace backend
	{
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::CPU(size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args)
		{
			SKEPU_DEBUG_TEXT_LEVEL1("CPU MapReduce (mode A): size = " << size);

			// Sync with device data
			SKEPU_EXPAND(get<EI>(std::forward<CallArgs>(args)...).getParent().updateHost());
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().updateHost(hasReadAccess(MapFunc::anyAccessMode[AI-arity])));
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().invalidateDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));

			auto random = this->template prepareRandom<MapFunc::randomCount>(size);
			SKEPU_TRACE_START_EVENT(trace_handle);

			// an element that is given no index is numbered in the whole container, for a MatRow: a part of a distributed container has an origin
			size_t element_origin = 0;
			if constexpr (sizeof...(EI) > 0)
				element_origin = get<0>(std::forward<CallArgs>(args)...).getParent().linearIndexOrigin();

			bool seeded = this->m_apply_start; // the first element is the start of the reduction if there is no start value
			for (size_t i = 0; i < size; i++)
			{
				TempIndexType index;
				if constexpr (MapFunc::indexed && sizeof...(EI) > 0)
					index = (get<0>(std::forward<CallArgs>(args)...) + i).getIndex();
				else
					index = make_index(defaultDim{}, i + this->m_default_origin + element_origin, this->default_size_j, this->default_size_k, this->default_size_l);
				
				Ret temp = F::forward(MapFunc::CPU,
					index, random,
					get<EI>(std::forward<CallArgs>(args)...)(i)...,
					reduction_proxy(get<AI>(std::forward<CallArgs>(args)...), std::get<AI-arity>(typename MapFunc::ProxyTags{}), index, i)...,
					get<CI>(std::forward<CallArgs>(args)...)...
				);
				if (!seeded)
				{
					res = temp;
					seeded = true;
				}
				else
					SKEPU_EXPAND(get_or_return<OI>(res) = ReduceFunc::CPU(get_or_return<OI>(res), get_or_return<OI>(temp)));
			}

			scalar_wrapper_t<typename MapFunc::Ret> result(res);
			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {size}, tracing::scalar_output_labels(result),
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>()
			);
			return result;
		}
		

		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::PartialCPU(size_t total, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...> oi, pack_indices<AI...> ai, pack_indices<CI...> ci, CallArgs&&... args)
		{
			SKEPU_DEBUG_TEXT_LEVEL1("CPU MapReduce into containers: " << total << " elements, " << extent << " slices each");

			// Sync with device data
			SKEPU_EXPAND(get<AI + outArity>(std::forward<CallArgs>(args)...).getParent().updateHost(hasReadAccess(MapFunc::anyAccessMode[AI-arity])));
			SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).invalidateDeviceData());

			SKEPU_TRACE_START_EVENT(trace_handle);
			auto random = this->template prepareRandom<MapFunc::randomCount>(total * extent);

			for (size_t o = 0; o < total; ++o)
				this->partialElement(o, extent, dims, oi, ai, ci, random, std::forward<CallArgs>(args)...);

			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {total * extent},
				{get<OI>(std::forward<CallArgs>(args)...).getObjectID()...},
				{},
				{get<AI + outArity>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI + outArity>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>()
			);
		}
	}
}
