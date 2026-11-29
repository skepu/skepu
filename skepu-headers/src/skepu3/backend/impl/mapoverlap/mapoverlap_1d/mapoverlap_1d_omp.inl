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
		 *  Performs the MapOverlap on a range of elements using \em OpenMP as backend and a seperate output range.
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
			auto random_pre = this->template prepareRandom<MapOverlapFunc::randomCount>(this->m_edge != Edge::None ? overlap : 0);
			size_t threads = std::min<size_t>(size - 2*overlap, omp_get_max_threads());
			auto random = this->template prepareRandom<MapOverlapFunc::randomCount>(size - 2*overlap, threads);
			auto random_post = this->template prepareRandom<MapOverlapFunc::randomCount>(this->m_edge != Edge::None ? overlap : 0);
			if (this->m_mirror_mode) // mirror mode: the elements near the edges are not computed: their numbers are skipped
				this->template skipRandom<MapOverlapFunc::randomCount>(2 * overlap);
			forwarding.finish();
			SKEPU_TRACE_START_EVENT(trace_handle);
			
			if (this->m_edge != Edge::None)
			{
				std::unique_ptr<T[]> start(new T[3*overlap]), end(new T[3*overlap]);

#pragma omp parallel for schedule(runtime)
				for (size_t i = 0; i < overlap; ++i)
				{
					switch (this->m_edge)
					{
					case Edge::Cyclic:
						start[i] = arg(size + i  - overlap);
						end[3*overlap-1 - i] = arg(overlap-i-1);
						break;
					case Edge::Duplicate:
						start[i] = arg(0);
						end[3*overlap-1 - i] = arg(size-1);
						break;
					case Edge::Pad:
						start[i] = this->m_pad;
						end[3*overlap-1 - i] = this->m_pad;
						break;
					default:
						break;
					}
				}
				
				for (size_t i = overlap, j = 0; i < 3*overlap; ++i, ++j)
					start[i] = arg(j);
				
				for (size_t i = 0, j = 0; i < 2*overlap; ++i, ++j)
					end[i] = arg(j + size - 2*overlap);
				
				for (size_t i = 0; i < overlap; ++i)
				{
					if (p == Parity::None || index_parity(p, i))
					{
						auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random_pre, Region1D<T>{overlap, stride, &start[i + overlap]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
						SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i)..., res);
					}
				}
					
#pragma omp parallel for schedule(runtime)
				for (size_t i = overlap; i < size - overlap; ++i)
				{
					if (p == Parity::None || index_parity(p, i))
					{
						auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random(omp_get_thread_num()), Region1D<T>{overlap, stride, &arg(i)},
							get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
						SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i)..., res);
					}
				}
					
				for (size_t i = size - overlap; i < size; ++i)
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
		 *  Performs the row-wise MapOverlap on a range of elements on the \em OpenMP with a seperate output range.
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
			
			// parallel over the rows; within each one only if there are fewer than threads
			const size_t max_threads = omp_get_max_threads();
			const bool parallel_lines = colWidth >= max_threads;
			
			// all rows' substreams, in row order, before the call starts
			auto make_random = [&]
			{
				auto pre = this->template prepareRandom<MapOverlapFunc::randomCount>(this->m_edge != Edge::None ? overlap : 0);
				const size_t threads = std::min<size_t>(rowWidth - 2*overlap, parallel_lines ? 1 : max_threads);
				auto interior = this->template prepareRandom<MapOverlapFunc::randomCount>(rowWidth - 2*overlap, threads);
				auto post = this->template prepareRandom<MapOverlapFunc::randomCount>(this->m_edge != Edge::None ? overlap : 0);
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
				const T *inputEnd = inputBegin + rowWidth;
				
				if (this->m_edge != Edge::None)
				{
					for (size_t i = 0; i < overlap; ++i)
					{
						switch (this->m_edge)
						{
						case Edge::Cyclic:
							start[i] = inputEnd[i  - overlap];
							end[3*overlap-1 - i] = inputBegin[overlap-i-1];
							break;
						case Edge::Duplicate:
							start[i] = inputBegin[0];
							end[3*overlap-1 - i] = inputEnd[-1];
							break;
						case Edge::Pad:
							start[i] = this->m_pad;
							end[3*overlap-1 - i] = this->m_pad;
							break;
						default:
							break;
						}
					}
					
					for (size_t i = overlap, j = 0; i < 3*overlap; ++i, ++j)
						start[i] = inputBegin[j];
					
					for (size_t i = 0, j = 0; i < 2*overlap; ++i, ++j)
						end[i] = inputEnd[j - 2*overlap];
					
					for (size_t i = 0; i < overlap; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i}, random_pre, Region1D<T>{overlap, stride, &start[i + overlap]}, get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(row, i)..., res);
						}
					}
						
#pragma omp parallel for schedule(runtime) if(!parallel_lines)
					for (size_t i = overlap; i < rowWidth - overlap; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i}, random(omp_get_thread_num()), Region1D<T>{overlap, stride, &inputBegin[i]}, get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(row, i)..., res);
						}
					}
						
					for (size_t i = rowWidth - overlap; i < rowWidth; ++i)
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
		 *  Performs the column-wise MapOverlap on a range of elements on the \em OpenMP with a seperate output range.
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

			// parallel over the columns; within each one only if there are fewer than threads
			const size_t max_threads = omp_get_max_threads();
			const bool parallel_lines = rowWidth >= max_threads;
			
			// all columns' substreams, in column order, before the call starts
			auto make_random = [&]
			{
				auto pre = this->template prepareRandom<MapOverlapFunc::randomCount>(this->m_edge != Edge::None ? overlap : 0);
				const size_t threads = std::min<size_t>(colWidth - 2*overlap, parallel_lines ? 1 : max_threads);
				auto interior = this->template prepareRandom<MapOverlapFunc::randomCount>(colWidth - 2*overlap, threads);
				auto post = this->template prepareRandom<MapOverlapFunc::randomCount>(this->m_edge != Edge::None ? overlap : 0);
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
				const T *inputEnd = inputBegin + (rowWidth * (colWidth-1));
				
				if (this->m_edge != Edge::None)
				{
					for (size_t i = 0; i < overlap; ++i)
					{
						switch (this->m_edge)
						{
						case Edge::Cyclic:
							start[i] = inputEnd[(i+1-overlap)*stride];
							end[3*overlap-1 - i] = inputBegin[(overlap-i-1)*stride];
							break;
						case Edge::Duplicate:
							start[i] = inputBegin[0];
							end[3*overlap-1 - i] = inputEnd[0]; // hmmm...
							break;
						case Edge::Pad:
							start[i] = this->m_pad;
							end[3*overlap-1 - i] = this->m_pad;
							break;
						default:
							break;
						}
					}
					
					for (size_t i = overlap, j = 0; i < 3*overlap; ++i, ++j)
						start[i] = inputBegin[j*stride];
					
					for (size_t i = 0, j = 0; i < 2*overlap; ++i, ++j)
						end[i] = inputEnd[(j - 2*overlap + 1)*stride];
					
					for (size_t i = 0; i < overlap; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random_pre, Region1D<T>{overlap, 1, &start[i + overlap]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i, col)..., res);
						}
					}
						
#pragma omp parallel for schedule(runtime) if(!parallel_lines)
					for (size_t i = overlap; i < colWidth - overlap; ++i)
					{
						if (p == Parity::None || index_parity(p, i))
						{
							auto res = F::forward(MapOverlapFunc::OMP, Index1D{i + get<0>(std::forward<CallArgs>(args)...).indexOrigin()}, random(omp_get_thread_num()), Region1D<T>{overlap, stride, &inputBegin[i*stride]},
								get<AI>(std::forward<CallArgs>(args)...).hostProxy()..., get<CI>(std::forward<CallArgs>(args)...)...);
							SKEPU_VARIADIC_RETURN(get<OI>(std::forward<CallArgs>(args)...)(i, col)..., res);
						}
					}
						
					for (size_t i = colWidth - overlap; i < colWidth; ++i)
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