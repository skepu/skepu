/*! \file mapreduce_cpu.inl
 *  \brief Contains the definitions of CPU specific member functions for the MapReduce skeleton.
 */

namespace skepu
{
	namespace backend
	{
		template<size_t Varity, size_t Harity, typename MapPairsFunc, typename ReduceFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... VEI, size_t... HEI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapPairsReduce<Varity, Harity, MapPairsFunc, ReduceFunc, CUDAKernel, CLKernel>
		::CPU(size_t Vsize, size_t Hsize, pack_indices<OI...>, pack_indices<VEI...>, pack_indices<HEI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			SKEPU_DEBUG_TEXT_LEVEL1("CPU MapPairsReduce: hsize = " << Hsize << ", vsize = " << Vsize);
			
			// Sync with device data
			SKEPU_EXPAND(get<HEI>(std::forward<CallArgs>(args)...).getParent().updateHost());
			SKEPU_EXPAND(get<VEI>(std::forward<CallArgs>(args)...).getParent().updateHost());
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().updateHost(hasReadAccess(MapPairsFunc::anyAccessMode[AI-Varity-Harity-outArity])));
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().invalidateDeviceData(hasWriteAccess(MapPairsFunc::anyAccessMode[AI-Varity-Harity-outArity])));
			auto random = this->template prepareRandom<MapPairsFunc::randomCount>(Vsize * Hsize);
			SKEPU_TRACE_START_EVENT(trace_handle);
			
			if (this->m_mode == ReduceMode::RowWise)
				for (size_t i = 0; i < Vsize; ++i)
				{
					if (this->m_apply_start)
						SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...)(i) = get_or_return<OI>(this->m_start));
					for (size_t j = 0; j < Hsize; ++j)
					{
						Index2D index{ i + this->m_row_origin, j };
						auto temp = F::forward(MapPairsFunc::CPU, index, random,
							get<VEI>(std::forward<CallArgs>(args)...)(i)...,
							get<HEI>(std::forward<CallArgs>(args)...)(j)...,
							get<AI>(std::forward<CallArgs>(args)...).hostProxy(std::get<AI-Varity-Harity-outArity>(typename MapPairsFunc::ProxyTags{}), index)...,
							get<CI>(std::forward<CallArgs>(args)...)...
						);
						if (!this->m_apply_start && j == 0)
							SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...)(i) = get_or_return<OI>(temp));
						else
							SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...)(i) = ReduceFunc::CPU(get<OI>(std::forward<CallArgs>(args)...)(i), get_or_return<OI>(temp)));
					}
				}
			else if (this->m_mode == ReduceMode::ColWise)
				for (size_t j = 0; j < Hsize; ++j)
				{
					if (this->m_apply_start)
						SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...)(j) = get_or_return<OI>(this->m_start));
					for (size_t i = 0; i < Vsize; ++i)
					{
						Index2D index{ i + this->m_row_origin, j };
						auto temp = F::forward(MapPairsFunc::CPU, index, random,
							get<VEI>(std::forward<CallArgs>(args)...)(i)...,
							get<HEI>(std::forward<CallArgs>(args)...)(j)...,
							get<AI>(std::forward<CallArgs>(args)...).hostProxy(std::get<AI-Varity-Harity-outArity>(typename MapPairsFunc::ProxyTags{}), index)...,
							get<CI>(std::forward<CallArgs>(args)...)...
						);
						if (!this->m_apply_start && i == 0)
							SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...)(j) = get_or_return<OI>(temp));
						else
							SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...)(j) = ReduceFunc::CPU(get<OI>(std::forward<CallArgs>(args)...)(j), get_or_return<OI>(temp)));
					}
				}
			SKEPU_TRACE_CALL(trace_handle, "MapPairsReduce", this, {Hsize, Vsize},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<VEI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...,
					get<HEI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapPairsFunc::randomCount>()
			);
		}
		
	}
}
