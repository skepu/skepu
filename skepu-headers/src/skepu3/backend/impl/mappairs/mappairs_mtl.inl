/*! \file mappairs_mtl.inl
 *  \brief Contains the definitions of Metal specific member functions for the MapPairs skeleton.
 */

#ifdef SKEPU_METAL

namespace skepu
{
	namespace backend
	{
		/*!
		 *  One launch with a thread for each element of the result matrices, in a grid of the horizontal by the vertical size.
		 *
		 *  Kernel arguments as for Map (map_mtl.inl): the result matrices, the vertical and then the horizontal vectors, the containers of random access, the uniform
		 *  arguments, the random state, the sizes of the call.
		 */
		template<size_t Varity, size_t Harity, typename MapPairsFunc, typename CUDAKernel, typename CLKernel>
		template<size_t... OI, size_t... VEI, size_t... HEI, size_t... AI, size_t... CI, typename... CallArgs>
		void MapPairs<Varity, Harity, MapPairsFunc, CUDAKernel, CLKernel>
		::MTL(size_t Vsize, size_t Hsize, pack_indices<OI...>, pack_indices<VEI...>, pack_indices<HEI...>, pack_indices<AI...>, pack_indices<CI...>, CallArgs&&... args)
		{
			constexpr bool supported = metal::has_kernel<CLKernel>
				&& metal::all_of_type<metal::is_container, std::decay_t<decltype(get<OI>(std::forward<CallArgs>(args)...))>...>::value
				&& metal::all_of_type<metal::is_container_iterator, MetalIterator<std::remove_reference_t<decltype(get<VEI>(std::forward<CallArgs>(args)...))>>...,
					MetalIterator<std::remove_reference_t<decltype(get<HEI>(std::forward<CallArgs>(args)...))>>...>::value
				&& metal::all_of_type<metal::is_container, std::decay_t<decltype(get<AI>(std::forward<CallArgs>(args)...))>...>::value
				&& outArity + Varity + Harity + 2 * anyArity + sizeof...(CI) + (MapPairsFunc::usesPRNG ? 1 : 0) + 1 <= 31;

			if constexpr (!supported)
			{
				SKEPU_ERROR("Internal error: unsupported call on the Metal backend");
			}
			else
			{
				if (Vsize == 0 || Hsize == 0)
					return;
				using Kernel = metal::kernel_of_t<CLKernel>;
				SKEPU_DEBUG_TEXT_LEVEL1("Metal MapPairs: label = '" << this->getLabel() << "'  vsize = " << Vsize << ", hsize = " << Hsize);

				constexpr unsigned elwiseEnd = outArity + Varity + Harity;
				constexpr unsigned uniformSlot = elwiseEnd + 2 * anyArity;
				constexpr unsigned randomSlot = uniformSlot + sizeof...(CI);
				constexpr unsigned infoSlot = randomSlot + (MapPairsFunc::usesPRNG ? 1 : 0);
				constexpr size_t firstUniform = elwiseEnd + anyArity;

				metal::Launch launch;
				SKEPU_EXPAND(launch.whole(OI, get<OI>(std::forward<CallArgs>(args)...)));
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
				// base: the first row of this part in the whole distributed matrix. Sizes: Vsize, Hsize, the row stride of a result, in place.
				launch.info(infoSlot, get<0>(std::forward<CallArgs>(args)...).indexOrigin(), Vsize * Hsize,
					std::make_tuple(Vsize, Hsize, static_cast<size_t>(get<0>(std::forward<CallArgs>(args)...).total_cols()), static_cast<size_t>(this->m_in_place ? 1 : 0)));

				skepu_mtl_pipeline *pipeline = metal::pipeline<Kernel>();
				const size_t groupWidth = 32, groupHeight = std::max<size_t>(1, std::min<size_t>(8, skepu_mtl_max_threads(pipeline) / groupWidth));

				SKEPU_TRACE_START_EVENT(trace_handle);
				metal::Fence fence = metal::makeFence(metal::dispatch2d(pipeline, this->getLabel().c_str(), launch.args(), launch.count(), Hsize, Vsize, groupWidth, groupHeight));

				SKEPU_EXPAND(get<OI>(std::forward<CallArgs>(args)...).metalBinding().use(fence, true));
				SKEPU_EXPAND(get<VEI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, false));
				SKEPU_EXPAND(get<HEI>(std::forward<CallArgs>(args)...).getParent().metalBinding().use(fence, false));
				SKEPU_EXPAND(get<AI>(std::forward<CallArgs>(args)...).metalBinding().use(fence, hasWriteAccess(MapPairsFunc::anyAccessMode[AI - Varity - Harity - outArity])));

#ifdef SKEPU_TRACING
				metal::wait(fence); // (a traced call has its time measured: it is waited for)
#endif
				SKEPU_TRACE_CALL(trace_handle, "MapPairs", this, {Hsize, Vsize},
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
