/*! \file mappairsreduce_mtl.inl
 *  \brief Contains the definitions of Metal specific member functions for the MapPairsReduce skeleton.
 */

#ifdef SKEPU_METAL

namespace skepu
{
	namespace backend
	{
		/*!
		 *  One launch with a threadgroup for each element of the result, which reduces the pairs of its row, or of its column in column mode: the threads stride by the
		 *  group size and reduce in a tree. The start value is the first operand, unless m_apply_start is off.
		 *
		 *  Kernel arguments as for MapPairs, then a start value for each result and the sizes, and the threadgroup memory of a group for each result.
		 */
		template<size_t Varity, size_t Harity, typename MapPairsFunc, typename ReduceFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... VEI, size_t... HEI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapPairsReduce<Varity, Harity, MapPairsFunc, ReduceFunc, CUDAKernel, CLKernel>
		::MTL(size_t Vsize, size_t Hsize, pack_indices<OI...>, pack_indices<VEI...>, pack_indices<HEI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			constexpr bool supported = metal::has_kernel<CLKernel>
				&& metal::all_of_type<metal::is_container_iterator, MetalIterator<std::remove_reference_t<decltype(get<OI>(std::forward<CallArgs>(args)...))>>...,
					MetalIterator<std::remove_reference_t<decltype(get<VEI>(std::forward<CallArgs>(args)...))>>...,
					MetalIterator<std::remove_reference_t<decltype(get<HEI>(std::forward<CallArgs>(args)...))>>...>::value
				&& metal::all_of_type<metal::is_container, std::decay_t<decltype(get<AI>(std::forward<CallArgs>(args)...))>...>::value
				&& 2 * outArity + Varity + Harity + 2 * anyArity + sizeof...(CI) + (MapPairsFunc::usesPRNG ? 1 : 0) + 1 <= 31;

			if constexpr (!supported)
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
			}
			else
			{
				if (Vsize == 0 || Hsize == 0)
					return;
				using Kernel = metal::kernel_of_t<CLKernel>;
				SKEPU_DEBUG_TEXT_LEVEL1("Metal MapPairsReduce: label = '" << this->getLabel() << "'  vsize = " << Vsize << ", hsize = " << Hsize);

				const bool columns = this->m_mode == ReduceMode::ColWise;
				const size_t length = columns ? Vsize : Hsize, results = columns ? Hsize : Vsize;

				constexpr unsigned elwiseEnd = outArity + Varity + Harity;
				constexpr unsigned uniformSlot = elwiseEnd + 2 * anyArity;
				constexpr unsigned randomSlot = uniformSlot + sizeof...(CI);
				constexpr unsigned startSlot = randomSlot + (MapPairsFunc::usesPRNG ? 1 : 0);
				constexpr size_t firstUniform = elwiseEnd + anyArity;

				skepu_mtl_pipeline *pipeline = metal::pipeline<Kernel>();
				// a power of two, no larger than the pairs of a result need and at least a SIMD group, if the kernel allows
				size_t group = metal::reductionGroupSize(pipeline);
				while (group > 32 && group / 2 >= length)
					group /= 2;

				metal::Launch launch;
				SKEPU_EXPAND(launch.iterator(OI, get<OI>(std::forward<CallArgs>(args)...)));
				SKEPU_EXPAND(launch.iterator(VEI, get<VEI>(std::forward<CallArgs>(args)...)));
				SKEPU_EXPAND(launch.iterator(HEI, get<HEI>(std::forward<CallArgs>(args)...)));
				SKEPU_EXPAND(launch.container(elwiseEnd + 2 * (AI - elwiseEnd), get<AI>(std::forward<CallArgs>(args)...)));
				SKEPU_EXPAND(launch.uniform(uniformSlot + (CI - firstUniform),
					static_cast<std::decay_t<std::tuple_element_t<CI - firstUniform, typename MapPairsFunc::UniformArgs>>>(get<CI>(std::forward<CallArgs>(args)...))));
				if constexpr (MapPairsFunc::usesPRNG)
				{
					auto random = this->template prepareRandom<MapPairsFunc::randomCount>(Vsize * Hsize);
					launch.uniform(randomSlot, static_cast<uint64_t>(random.m_state));
				}
				SKEPU_EXPAND(launch.uniform(startSlot + OI, static_cast<ReducedValue<OI>>(get_or_return<OI>(this->m_start))));
				// base: the first row. Sizes: Vsize, Hsize, column mode, whether the start value is an operand.
				launch.info(startSlot + outArity, this->m_row_origin, Vsize * Hsize,
					std::make_tuple(Vsize, Hsize, static_cast<size_t>(columns ? 1 : 0), static_cast<size_t>(this->m_apply_start ? 1 : 0)));
				SKEPU_EXPAND(launch.threadgroupMemory(OI, group * sizeof(ReducedValue<OI>)));

				SKEPU_TRACE_START_EVENT(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch(pipeline, this->getLabel().c_str(), launch.args(), launch.count(), results, group, 1));

				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, true));
				SKEPU_EXPAND(get<VEI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, false));
				SKEPU_EXPAND(get<HEI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, false));
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).metalBinding().use(fence, hasWriteAccess(MapPairsFunc::anyAccessMode[AI - Varity - Harity - outArity])));

#ifdef SKEPU_TRACING
				metal::wait(fence); // (a traced call has its time measured: it is waited for)
#endif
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

	} // namespace backend
} // namespace skepu

#endif // SKEPU_METAL
