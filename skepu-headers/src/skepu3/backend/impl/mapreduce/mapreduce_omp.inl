/*! \file mapreduce_omp.inl
*  \brief Contains the definitions of OpenMP specific member functions for the MapReduce skeleton.
*/

#ifdef SKEPU_OPENMP

#include <omp.h>
#include <iostream>
#include <vector>

namespace skepu
{
	namespace backend
	{
		template<size_t arity, typename MapFunc, typename ReduceFunc, typename CUDAKernel, typename CUDAReduceKernel, typename CUDAPartialKernels, typename CLKernel>
		template<size_t... OI, size_t... EI, size_t... AI, size_t... CI, typename ...CallArgs>
		scalar_wrapper_t<typename MapFunc::Ret> MapReduce<arity, MapFunc, ReduceFunc, CUDAKernel, CUDAReduceKernel, CUDAPartialKernels, CLKernel>
		::OMP(size_t size, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, pack_indices<CI...>, Ret &res, CallArgs&&... args)
		{
			SKEPU_DEBUG_TEXT_LEVEL1("OpenMP MapReduce (mode A): size = " << size);
			// Sync with device data
			SKEPU_EXPAND(get<EI>(std::forward<CallArgs>(args)...).getParent().updateHost());
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().updateHost(hasReadAccess(MapFunc::anyAccessMode[AI-arity])));
			SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).getParent().invalidateDeviceData(hasWriteAccess(MapFunc::anyAccessMode[AI-arity])));

			std::vector<Ret> parsums(std::min<size_t>(size, omp_get_max_threads()));
			bool first = true;
			
			size_t threads = std::min<size_t>(size, omp_get_max_threads());
			auto random = this->template prepareRandom<MapFunc::randomCount>(size, threads);
			SKEPU_TRACE_START_EVENT(trace_handle);

			// an element that is given no index is numbered in the whole container, for a MatRow: a part of a distributed container has an origin
			size_t element_origin = 0;
			if constexpr (sizeof...(EI) > 0)
				element_origin = get<0>(std::forward<CallArgs>(args)...).getParent().linearIndexOrigin();
			
			// Perform Map and partial Reduce with OpenMP
#pragma omp parallel for schedule(runtime) firstprivate(first)
			for (size_t i = 0; i < size; ++i)
			{
				size_t myid = omp_get_thread_num();
				TempIndexType index;
				if constexpr (MapFunc::indexed && sizeof...(EI) > 0)
					index = (get<0>(std::forward<CallArgs>(args)...) + i).getIndex();
				else
					index = make_index(defaultDim{}, i + this->m_default_origin + element_origin, this->default_size_j, this->default_size_k, this->default_size_l);
				
				Ret tempMap = F::forward(MapFunc::OMP,
					index, random(omp_get_thread_num()),
					get<EI>(std::forward<CallArgs>(args)...)(i)...,
					reduction_proxy(get<AI>(std::forward<CallArgs>(args)...), std::get<AI-arity>(typename MapFunc::ProxyTags{}), index, i)...,
					get<CI>(std::forward<CallArgs>(args)...)...
				);
				if (first)
				{
					parsums[myid] = tempMap;
					first = false;
				}
				else
					SKEPU_EXPAND(get_or_return<OI>(parsums[myid]) = ReduceFunc::OMP(get_or_return<OI>(parsums[myid]), get_or_return<OI>(tempMap)));
			}
			
			// Final Reduce sequentially
			bool seeded = this->m_apply_start;
			for (Ret const& parsum : parsums)
			{
				if (!seeded)
				{
					res = parsum;
					seeded = true;
				}
				else
					SKEPU_EXPAND(get_or_return<OI>(res) = ReduceFunc::OMP(get_or_return<OI>(res), get_or_return<OI>(parsum)));
			}

			auto result = scalar_wrapper_t<typename MapFunc::Ret>(res);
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
		::PartialOMP(size_t total, size_t extent, const std::tuple<size_t, size_t, size_t, size_t> &dims, pack_indices<OI...> oi, pack_indices<AI...> ai, pack_indices<CI...> ci, CallArgs&&... args)
		{
			SKEPU_DEBUG_TEXT_LEVEL1("OpenMP MapReduce into containers: " << total << " elements, " << extent << " slices each");

			// Sync with device data
			SKEPU_EXPAND(get<AI + outArity>(std::forward<CallArgs>(args)...).getParent().updateHost(hasReadAccess(MapFunc::anyAccessMode[AI-arity])));
			SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).invalidateDeviceData());

			SKEPU_TRACE_START_EVENT(trace_handle);
			auto random = this->template prepareRandom<MapFunc::randomCount>(total * extent);

			const size_t max_threads = omp_get_max_threads();
			if (total < max_threads && extent >= max_threads)
			{
				// Fewer outputs than threads and many slices: the threads take a part of the slices each, for all the outputs, and the parts are combined in the order
				// of the threads. (The order of the additions differs from that of the other backends.)
				std::vector<Ret> partials(max_threads * total);
				size_t used = 1;
#pragma omp parallel
				{
					const size_t threads = omp_get_num_threads(), t = omp_get_thread_num();
					if (t == 0)
						used = threads;
					const size_t first = extent * t / threads, last = extent * (t + 1) / threads;
					for (size_t o = 0; o < total; ++o)
					{
						const auto index = make_index(defaultDim{}, o + this->m_partial_origin, std::get<1>(dims), std::get<2>(dims), std::get<3>(dims));
						if (first < last)
						{
							Ret acc = this->partialTerm(index, first, ai, ci, random, std::forward<CallArgs>(args)...);
							for (size_t r = first + 1; r < last; ++r)
							{
								Ret temp = this->partialTerm(index, r, ai, ci, random, std::forward<CallArgs>(args)...);
								SKEPU_EXPAND(get_or_return<OI>(acc) = ReduceFunc::OMP(get_or_return<OI>(acc), get_or_return<OI>(temp)));
							}
							partials[t * total + o] = acc;
						}
					}
				}
				for (size_t o = 0; o < total; ++o)
				{
					Ret res = this->m_start;
					bool seeded = this->m_apply_start;
					for (size_t t = 0; t < used; ++t)
						if (extent * t / used < extent * (t + 1) / used)
						{
							if (!seeded)
							{
								res = partials[t * total + o];
								seeded = true;
							}
							else
								SKEPU_EXPAND(get_or_return<OI>(res) = ReduceFunc::OMP(get_or_return<OI>(res), get_or_return<OI>(partials[t * total + o])));
						}
					SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getAddress()[o] = get_or_return<OI>(res));
				}
			}
			else
			{
				// the elements of the outputs are independent: one thread for each, the slices of an element in order
#pragma omp parallel for schedule(runtime)
				for (size_t o = 0; o < total; ++o)
					this->partialElement(o, extent, dims, oi, ai, ci, random, std::forward<CallArgs>(args)...);
			}

			SKEPU_TRACE_CALL(trace_handle, "MapReduce", this, {total * extent},
				{get<OI>(std::forward<CallArgs>(args)...).getObjectID()...},
				{},
				{get<AI + outArity>(std::forward<CallArgs>(args)...).getObjectID()...},
				tracing::scalar_labels(get<CI + outArity>(std::forward<CallArgs>(args)...)...),
				this->template randomID<MapFunc::randomCount>()
			);
		}
	} // namespace backend
} // namespace skepu

#endif
