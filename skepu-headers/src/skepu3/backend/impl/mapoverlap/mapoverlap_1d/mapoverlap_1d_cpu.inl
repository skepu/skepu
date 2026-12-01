/*! \file mapoverlap_1d_cpu.inl
 *  \brief Contains the definitions of CPU specific member functions for the MapOverlap1D skeleton.
 */

namespace skepu
{
	namespace backend
	{

        template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::vector_CPU(Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			// Sync with device data
			arg.updateHost();
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().updateHost(hasReadAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().invalidateDeviceData(hasWriteAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
			// with the update modes Red and Black, and in mirror mode, some elements of the output are not computed: they keep their values
			if (p != Parity::None || this->m_mirror_mode)
				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().updateHost());
			SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().invalidateDeviceData());
			
			const int overlap = this->m_overlap[0];
			const size_t size = arg.size();
			
			// one number for each element of the output: with the edge mode None it is 2 * overlap smaller than the input
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			auto random = this->template prepareRandom<MapOverlapFunc::randomCount>(this->m_edge == Edge::None ? size - 2 * overlap : size);
			if (this->m_mirror_mode) // mirror mode: the elements near the edges are not computed: their numbers are skipped
				this->template skipRandom<MapOverlapFunc::randomCount>(2 * overlap);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			
			if (this->m_edge != Edge::None)
			{
				std::unique_ptr<T[]> start(new T[3*overlap]), end(new T[3*overlap]);
				// a line can be shorter than twice the overlap
				const size_t head = std::min<size_t>(overlap, size), tail = std::max<size_t>(head, size - head);
				
				skepu::impl::overlap_edge_buffers(&start[0], &end[0], size, overlap, this->m_edge, this->m_pad,
					[&](long i) { return arg(i); });
				
				for (size_t i = 0; i < head; ++i)
				{
					if (p == Parity::None || index_parity(p, i))
					{
						auto res = F::forward(MapOverlapFunc::CPU, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random, Region1D<T>{overlap, 1, &start[i + overlap]}, get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
						SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i)..., res);
					}
				}
				
				for (size_t i = head; i < tail; ++i)
				{
					if (p == Parity::None || index_parity(p, i))
					{
						auto res = F::forward(MapOverlapFunc::CPU, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random, Region1D<T>{overlap, 1, arg.getAddress() + i}, get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
						SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i)..., res);
					}
				}
				
				for (size_t i = tail; i < size; ++i)
				{
					if (p == Parity::None || index_parity(p, i))
					{
						auto res = F::forward(MapOverlapFunc::CPU, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random, Region1D<T>{overlap, 1, &end[i + 2 * overlap - size]}, get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
						SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i)..., res);
					}
				}
			}

			else
			{
				const size_t first = this->m_mirror_mode ? overlap : 0;
				for (size_t i = 0; i < size - overlap * 2; ++i)
					{
						if (p == Parity::None || index_parity(p, i + first))
						{
							const size_t in_index = i + overlap;
							auto res = F::forward(MapOverlapFunc::CPU, Index1D{i + first + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random, Region1D<T>{overlap, 1, arg.getAddress() + in_index}, get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i + first)..., res);
						}
					}
			}

			SKEPU_TRACE_CALL(trace_handle, "MapOverlap 1D", this, {size},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}
		
		
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::colwise_CPU(Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			// Sync with device data
			arg.updateHost();
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().updateHost(hasReadAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().invalidateDeviceData(hasWriteAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
			// with the update modes Red and Black, and in mirror mode, some elements of the output are not computed: they keep their values
			if (p != Parity::None || this->m_mirror_mode)
				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().updateHost());
			SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().invalidateDeviceData());
			
			const int overlap = this->m_overlap[0];
			std::unique_ptr<T[]> start(new T[3*overlap]), end(new T[3*overlap]);
			
			const size_t rowWidth = arg.total_cols();
			const size_t colWidth = arg.total_rows();
			const size_t stride = rowWidth;
			// a line can be shorter than twice the overlap
			const size_t head = std::min<size_t>(overlap, colWidth), tail = std::max<size_t>(head, colWidth - head);
			
			const T *inputBegin = arg.getAddress();
			
			// one number for each element of the output; in mirror mode the elements near the edges are not computed and their numbers are skipped
			const size_t out_total = get<0>(std::forward<CallArgs>(args)...).total_rows() * get<0>(std::forward<CallArgs>(args)...).total_cols();
			const size_t computed = this->m_mirror_mode ? (get<0>(std::forward<CallArgs>(args)...).total_rows() - 2 * overlap) * get<0>(std::forward<CallArgs>(args)...).total_cols() : out_total;
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			auto random = this->template prepareRandom<MapOverlapFunc::randomCount>(computed);
			if (this->m_mirror_mode)
				this->template skipRandom<MapOverlapFunc::randomCount>(out_total - computed);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			
			for (size_t col = 0; col < arg.total_cols(); ++col)
			{
				
				if (this->m_edge != Edge::None)
				{
					skepu::impl::overlap_edge_buffers(&start[0], &end[0], colWidth, overlap, this->m_edge, this->m_pad,
						[&](long i) { return inputBegin[i*stride]; });
					
					for (size_t i = 0; i < head; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::CPU, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random, Region1D<T>{overlap, 1, &start[i + overlap]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i, col)..., res);
						}
					}
						
					for (size_t i = head; i < tail; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::CPU, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random, Region1D<T>{overlap, stride, &inputBegin[i*stride]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i, col)..., res);
						}
					}
						
					for (size_t i = tail; i < colWidth; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::CPU, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random, Region1D<T>{overlap, 1, &end[i + 2 * overlap - colWidth]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i, col)..., res);
						}
					}
				}

				else // Edge::None
				{
					size_t out_rows = get<0>(std::forward<CallArgs>(args)...).total_rows();
					const size_t first = this->m_mirror_mode ? overlap : 0;
					for (size_t i = 0; i < out_rows - 2 * first; ++i)
					{
						if (p == Parity::None || index_parity(p, i + first))
						{
							auto res = F::forward(MapOverlapFunc::CPU, Index1D{i + first + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random, Region1D<T>{overlap, stride, &inputBegin[(i + overlap)*stride]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i + first, col)..., res);
						}
					}
				}

				inputBegin += 1;
			}

			SKEPU_TRACE_CALL(trace_handle, "MapOverlap ColWise", this, {colWidth, rowWidth},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}
		
		
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::rowwise_CPU(Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			auto &arg = get<OutArity>(std::forward<CallArgs>(args)...);
			// Sync with device data
			arg.updateHost();
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().updateHost(hasReadAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().invalidateDeviceData(hasWriteAccess(MapOverlapFunc::anyAccessMode[AI-InArity-OutArity])));
			// with the update modes Red and Black, and in mirror mode, some elements of the output are not computed: they keep their values
			if (p != Parity::None || this->m_mirror_mode)
				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().updateHost());
			SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().invalidateDeviceData());
			
			const int overlap = this->m_overlap[0];
			std::unique_ptr<T[]> start(new T[3*overlap]), end(new T[3*overlap]);
			
			size_t rowWidth = arg.total_cols();
			[[maybe_unused]] size_t colWidth = arg.total_rows();
			size_t stride = 1;
			// a line can be shorter than twice the overlap
			const size_t head = std::min<size_t>(overlap, rowWidth), tail = std::max<size_t>(head, rowWidth - head);
			
			const T *inputBegin = arg.getAddress();
			
			// (one number for each element of the output: with the edge mode None its rows are shorter than those of the input; in mirror mode
			// the elements near the edges are not computed and their numbers are skipped)
			size_t final_size = get<0>(std::forward<CallArgs>(args)...).total_rows() * get<0>(std::forward<CallArgs>(args)...).total_cols();
			const size_t computed = this->m_mirror_mode ? get<0>(std::forward<CallArgs>(args)...).total_rows() * (get<0>(std::forward<CallArgs>(args)...).total_cols() - 2 * overlap) : final_size;
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			auto random = this->template prepareRandom<MapOverlapFunc::randomCount>(computed);
			if (this->m_mirror_mode)
				this->template skipRandom<MapOverlapFunc::randomCount>(final_size - computed);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			
			for (size_t row = 0; row < arg.total_rows(); ++row)
			{
				
				if (this->m_edge != Edge::None)
				{
					skepu::impl::overlap_edge_buffers(&start[0], &end[0], rowWidth, overlap, this->m_edge, this->m_pad,
						[&](long i) { return inputBegin[i]; });
					
					for (size_t i = 0; i < head; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::CPU, Index1D{i}, random, Region1D<T>{overlap, stride, &start[i + overlap]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(row, i)..., res);
						}
					}
						
					for (size_t i = head; i < tail; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::CPU, Index1D{i}, random, Region1D<T>{overlap, stride, &inputBegin[i]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(row, i)..., res);
						}
					}
						
					for (size_t i = tail; i < rowWidth; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::CPU, Index1D{i}, random, Region1D<T>{overlap, stride, &end[i + 2 * overlap - rowWidth]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(row, i)..., res);
						}
					}
				}

				else // Edge::none
				{
					size_t out_cols = get<0>(std::forward<CallArgs>(args)...).total_cols();
					const size_t first = this->m_mirror_mode ? overlap : 0;
					for (size_t i = 0; i < out_cols - 2 * first; ++i)
					{
						if (p == Parity::None || index_parity(p, i + first))
						{
							auto res = F::forward(MapOverlapFunc::CPU, Index1D{i + first}, random, Region1D<T>{overlap, stride, &inputBegin[i + overlap]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(row, i + first)..., res);
						}
					}
				}
				
				inputBegin += rowWidth;
			}
			SKEPU_TRACE_CALL(trace_handle, "MapOverlap RowWise", this, {colWidth, rowWidth},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}

    } // backend

} // skepu