/*! \file mapoverlap_1d_omp.inl
*  \brief Contains the definitions of OpenMP specific member functions for the MapOverlap1D skeleton.
 */

#ifdef SKEPU_OPENMP

#include <omp.h>

namespace skepu
{
	namespace backend
	{

        /*!
		 *  Performs the MapOverlap on a range of elements using \em OpenMP as backend and a separate output range.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::vector_OpenMP(Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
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
			const size_t stride = 1;
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			// a line can be shorter than twice the overlap
			const size_t head = std::min<size_t>(overlap, size), tail = std::max<size_t>(head, size - head);
			const bool edges = this->m_edge != Edge::None;
			const size_t interior = edges ? tail - head : size - 2*overlap;
			auto random_pre = this->template prepareRandom<MapOverlapFunc::randomCount>(edges ? head : 0);
			size_t threads = std::min<size_t>(interior, omp_get_max_threads());
			auto random = this->template prepareRandom<MapOverlapFunc::randomCount>(interior, threads);
			auto random_post = this->template prepareRandom<MapOverlapFunc::randomCount>(edges ? size - tail : 0);
			if (this->m_mirror_mode) // mirror mode: the elements near the edges are not computed: their numbers are skipped
				this->template skipRandom<MapOverlapFunc::randomCount>(2 * overlap);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			
			if (this->m_edge != Edge::None)
			{
				std::unique_ptr<T[]> start(new T[3*overlap]), end(new T[3*overlap]);

				skepu::impl::overlap_edge_buffers(&start[0], &end[0], size, overlap, this->m_edge, this->m_pad,
					[&](long i) { return arg(i); });
				
				for (size_t i = 0; i < head; ++i)
				{
					if (p == Parity::None || index_parity(p, i))
					{
						auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random_pre, Region1D<T>{overlap, stride, &start[i + overlap]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
						SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i)..., res);
					}
				}
					
#pragma omp parallel for schedule(runtime)
				for (size_t i = head; i < tail; ++i)
				{
					if (p == Parity::None || index_parity(p, i))
					{
						auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random(omp_get_thread_num()), Region1D<T>{overlap, stride, &arg(i)},
							get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
						SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i)..., res);
					}
				}
					
				for (size_t i = tail; i < size; ++i)
				{
					if (p == Parity::None || index_parity(p, i))
					{
						auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random_post, Region1D<T>{overlap, stride, &end[i + 2 * overlap - size]},
							get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
						SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i)..., res);
					}
				}
			}

			else // Edge::None
			{
				const size_t first = this->m_mirror_mode ? overlap : 0;
#pragma omp parallel for schedule(runtime)
				for (size_t i = 0; i < size - overlap * 2; ++i)
				{
					if (p == Parity::None || index_parity(p, i + first))
					{
						auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + first + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random(omp_get_thread_num()), Region1D<T>{overlap, stride, &arg(i + overlap)},
							get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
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
		
		
		/*!
		 *  Performs the row-wise MapOverlap on a range of elements on the \em OpenMP with a separate output range.
		 *  Used internally by other methods to apply row-wise mapoverlap operation.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::rowwise_OpenMP(Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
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
			
			int overlap = this->m_overlap[0];
			
			size_t rowWidth = arg.total_cols();
			size_t colWidth = arg.total_rows();
			size_t stride = 1;
			
			const T *input = arg.getAddress();
			
			// a line can be shorter than twice the overlap
			const size_t head = std::min<size_t>(overlap, rowWidth), tail = std::max<size_t>(head, rowWidth - head);
			// parallel over the rows; within each one only if there are fewer than threads
			const size_t max_threads = omp_get_max_threads();
			const bool parallel_lines = colWidth >= max_threads;
			
			// all rows' substreams, in row order, before the call starts
			auto make_random = [&]
			{
				const bool edges = this->m_edge != Edge::None;
				const size_t inner = edges ? tail - head : rowWidth - 2*overlap;
				auto pre = this->template prepareRandom<MapOverlapFunc::randomCount>(edges ? head : 0);
				const size_t threads = std::min<size_t>(inner, parallel_lines ? 1 : max_threads);
				auto interior = this->template prepareRandom<MapOverlapFunc::randomCount>(inner, threads);
				auto post = this->template prepareRandom<MapOverlapFunc::randomCount>(edges ? rowWidth - tail : 0);
				return std::make_tuple(std::move(pre), std::move(interior), std::move(post));
			};
			std::vector<decltype(make_random())> randoms;
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			randoms.reserve(colWidth);
			for (size_t row = 0; row < colWidth; ++row)
				randoms.push_back(make_random());
			if (this->m_mirror_mode) // mirror mode: skips the numbers of the edge elements
				this->template skipRandom<MapOverlapFunc::randomCount>(colWidth * 2 * overlap);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);

			// start: edge buffers of the calling thread
			auto compute_row = [&](size_t row, T *start)
			{
				auto &random_pre = std::get<0>(randoms[row]);
				auto &random = std::get<1>(randoms[row]);
				auto &random_post = std::get<2>(randoms[row]);
				
				T *end = start + 3*overlap;
				const T *inputBegin = input + row * rowWidth;
				
				if (this->m_edge != Edge::None)
				{
					skepu::impl::overlap_edge_buffers(start, end, rowWidth, overlap, this->m_edge, this->m_pad,
						[&](long i) { return inputBegin[i]; });
					
					for (size_t i = 0; i < head; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i}, random_pre, Region1D<T>{overlap, stride, &start[i + overlap]}, get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(row, i)..., res);
						}
					}
						
#pragma omp parallel for schedule(runtime) if(!parallel_lines)
					for (size_t i = head; i < tail; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i}, random(omp_get_thread_num()), Region1D<T>{overlap, stride, &inputBegin[i]}, get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(row, i)..., res);
						}
					}
						
					for (size_t i = tail; i < rowWidth; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i}, random_post, Region1D<T>{overlap, stride, &end[i + 2 * overlap - rowWidth]}, get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(row, i)..., res);
						}
					}
				}

				else // Edge::None
				{
					size_t out_cols = get<0>(std::forward<CallArgs>(args)...).total_cols();
					const size_t first = this->m_mirror_mode ? overlap : 0;
#pragma omp parallel for schedule(runtime) if(!parallel_lines)
					for (size_t i = 0; i < out_cols - 2 * first; ++i)
					{
						if (p == Parity::None || index_parity(p, i + first))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + first}, random(omp_get_thread_num()), Region1D<T>{overlap, stride, &inputBegin[i + overlap]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(row, i + first)..., res);
						}
					}
				}
			};
			
			std::unique_ptr<T[]> buffers(new T[6*overlap*(parallel_lines ? max_threads : 1)]);
			// not an if clause: libgomp starts new threads for a parallel region inside an inactive one
			if (parallel_lines)
			{
#pragma omp parallel for schedule(runtime)
				for (size_t row = 0; row < colWidth; ++row)
					compute_row(row, &buffers[6*overlap*omp_get_thread_num()]);
			}
			else
				for (size_t row = 0; row < colWidth; ++row)
					compute_row(row, buffers.get());
			
			SKEPU_TRACE_CALL(trace_handle, "MapOverlap RowWise", this, {colWidth, rowWidth},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}
		
		
		/*!
		 *  Performs the column-wise MapOverlap on a range of elements on the \em OpenMP with a separate output range.
		 *  Used internally by other methods to apply column-wise mapoverlap operation.
		 */
		template<typename MapOverlapFunc, typename CUDAKernel, typename C2, typename C3, typename C4, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapOverlap1D<MapOverlapFunc, CUDAKernel, C2, C3, C4, CLKernel>
		::colwise_OpenMP(Parity p, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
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
			
			int overlap = this->m_overlap[0];
			
			size_t rowWidth = arg.total_cols();
			size_t colWidth = arg.total_rows();
			size_t stride = rowWidth;
			
			const T *input = arg.getAddress();

			// a line can be shorter than twice the overlap
			const size_t head = std::min<size_t>(overlap, colWidth), tail = std::max<size_t>(head, colWidth - head);
			// parallel over the columns; within each one only if there are fewer than threads
			const size_t max_threads = omp_get_max_threads();
			const bool parallel_lines = rowWidth >= max_threads;
			
			// all columns' substreams, in column order, before the call starts
			auto make_random = [&]
			{
				const bool edges = this->m_edge != Edge::None;
				const size_t inner = edges ? tail - head : colWidth - 2*overlap;
				auto pre = this->template prepareRandom<MapOverlapFunc::randomCount>(edges ? head : 0);
				const size_t threads = std::min<size_t>(inner, parallel_lines ? 1 : max_threads);
				auto interior = this->template prepareRandom<MapOverlapFunc::randomCount>(inner, threads);
				auto post = this->template prepareRandom<MapOverlapFunc::randomCount>(edges ? colWidth - tail : 0);
				return std::make_tuple(std::move(pre), std::move(interior), std::move(post));
			};
			std::vector<decltype(make_random())> randoms;
			auto forwarding = this->template forwardRandom<MapOverlapFunc::randomCount>();
			randoms.reserve(arg.total_cols());
			for (size_t col = 0; col < arg.total_cols(); ++col)
				randoms.push_back(make_random());
			if (this->m_mirror_mode) // mirror mode: skips the numbers of the edge elements
				this->template skipRandom<MapOverlapFunc::randomCount>(arg.total_cols() * 2 * overlap);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);

			// start: edge buffers of the calling thread
			auto compute_column = [&](size_t col, T *start)
			{
				auto &random_pre = std::get<0>(randoms[col]);
				auto &random = std::get<1>(randoms[col]);
				auto &random_post = std::get<2>(randoms[col]);
				
				T *end = start + 3*overlap;
				const T *inputBegin = input + col;
				
				if (this->m_edge != Edge::None)
				{
					skepu::impl::overlap_edge_buffers(start, end, colWidth, overlap, this->m_edge, this->m_pad,
						[&](long i) { return inputBegin[i*stride]; });
					
					for (size_t i = 0; i < head; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random_pre, Region1D<T>{overlap, 1, &start[i + overlap]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i, col)..., res);
						}
					}
						
#pragma omp parallel for schedule(runtime) if(!parallel_lines)
					for (size_t i = head; i < tail; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random(omp_get_thread_num()), Region1D<T>{overlap, stride, &inputBegin[i*stride]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i, col)..., res);
						}
					}
						
					for (size_t i = tail; i < colWidth; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random_post, Region1D<T>{overlap, 1, &end[i + 2 * overlap - colWidth]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i, col)..., res);
						}
					}
				}

				else // Edge::None
				{
					size_t out_rows = get<0>(std::forward<CallArgs>(args)...).total_rows();
					const size_t first = this->m_mirror_mode ? overlap : 0;
#pragma omp parallel for schedule(runtime) if(!parallel_lines)
					for (size_t i = 0; i < out_rows - 2 * first; ++i)
					{
						if (p == Parity::None || index_parity(p, i + first))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + first + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random(omp_get_thread_num()), Region1D<T>{overlap, stride, &inputBegin[(i + overlap)*stride]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i + first, col)..., res);
						}
					}
				}
			};
			
			std::unique_ptr<T[]> buffers(new T[6*overlap*(parallel_lines ? max_threads : 1)]);
			// not an if clause: libgomp starts new threads for a parallel region inside an inactive one
			if (parallel_lines)
			{
#pragma omp parallel for schedule(runtime)
				for (size_t col = 0; col < rowWidth; ++col)
					compute_column(col, &buffers[6*overlap*omp_get_thread_num()]);
			}
			else
				for (size_t col = 0; col < rowWidth; ++col)
					compute_column(col, buffers.get());
			
			SKEPU_TRACE_CALL(trace_handle, "MapOverlap ColWise", this, {colWidth, rowWidth},
				{get<OI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<EI>(std::forward<CallArgs>(args)...).getParent().getObjectID()...},
				{get<AI>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapOverlapFunc::randomCount>()
			);
		}

    } // backend

} // skepu

#endif // SKEPU_OPENMP