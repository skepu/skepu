/*! \file mapoverlap.h
 *  \brief Contains a class declaration for the MapOverlap skeleton.
 */

#ifndef MAPOVERLAP_PAR_H
#define MAPOVERLAP_PAR_H

#include "skepu3/impl/region.hpp"
#include "skepu3/mapoverlap_base.hpp"

namespace skepu
{

	namespace backend
	{
		// The block of a MapOverlap (innermost dimension first) with its tile of (threads + 2 * overlap) elements per dimension: the largest dimension is halved
		// until the block is within the thread limit and the tile within the shared memory. `hold[n]` is the extent that the tile has to hold along a dimension that is
		// not split (a thread count still equal to its initial one): a user function may read the whole dimension through the region, as the DNN library does along channels.
		// `strides` (0 for one) spreads the threads of a block over (threads - 1) * stride + 1 elements of the input.
		template <unsigned N>
		inline std::array<size_t, N> fitOverlapBlock(std::array<size_t, N> threads, const std::array<size_t, N>& overlap, size_t max_threads, size_t max_shared_bytes, size_t element_size,
		                                             const std::array<size_t, N>& hold = {}, const std::array<size_t, N>& strides = {})
		{
			const std::array<size_t, N> whole = threads;
			while (true)
			{
				size_t total_threads = 1, tile = element_size;
				for (unsigned n = 0; n < N; ++n)
				{
					total_threads *= threads[n];
					const size_t span = (threads[n] - 1) * std::max<size_t>(1, strides[n]) + 1;
					tile *= ((threads[n] == whole[n] && hold[n] > threads[n]) ? std::max(hold[n], span) : span) + 2 * overlap[n];
				}
				if (total_threads <= max_threads && tile <= max_shared_bytes)
					return threads;

				unsigned largest = 0;
				for (unsigned n = 1; n < N; ++n)
					if (threads[n] >= threads[largest]) largest = n;
				if (threads[largest] <= 1)
					SKEPU_ERROR("The overlap of a MapOverlap is too large for the shared memory of the device: the tile of a block of one thread needs " << tile << " bytes, " << max_shared_bytes << " are available");
				threads[largest] = (threads[largest] + 1) / 2;
			}
		}

		// The block of a one-dimensional MapOverlap: the threads of the spec, at most the elements, and few enough for the tile of (threads + 2 * overlap) elements to fit
		// the shared memory. The overlap is not limited by the block: the threads load the halo in turns.
		inline size_t vectorBlockSize(size_t max_threads, size_t elements, size_t overlap, size_t max_shared_bytes, size_t element_size)
		{
			const size_t room = max_shared_bytes / element_size;
			if (room <= 2 * overlap)
				SKEPU_ERROR("The overlap of a MapOverlap is too large for the shared memory of the device: a tile of 2 * " << overlap << " + 1 elements needs more than " << max_shared_bytes << " bytes");
			return std::max<size_t>(1, std::min({max_threads, elements, room - 2 * overlap}));
		}

        template <typename MapOverlapFunc, SkeletonType skeletonType>
        class MapOverlapPar: public impl::MapOverlapBase<typename region_type<typename parameter_type<(MapOverlapFunc::indexed ? 1 : 0) + (MapOverlapFunc::usesPRNG ? 1 : 0), decltype(&MapOverlapFunc::CPU)>::type>::type>
        {
        protected:
            using Ret = typename MapOverlapFunc::Ret;
            static constexpr bool isPool = MapOverlapFunc::isPool;
			using RegionType = typename parameter_type<(MapOverlapFunc::indexed ? 1 : 0) + (MapOverlapFunc::usesPRNG ? 1 : 0), decltype(&MapOverlapFunc::CPU)>::type;
            using T = typename region_type<RegionType>::type;
            using F = ConditionalIndexForwarder<MapOverlapFunc::indexed, MapOverlapFunc::usesPRNG, decltype(&MapOverlapFunc::CPU)>;
            // The parameters of the overlap, for the trace: the overlap, strides and edge, or the window and stride of a pool
            void describeOverlap(tracing::Parameters &parameters, size_t dimensions) const
            {
                int overlap[4], strides[4];
                for (size_t d = 0; d < dimensions; ++d)
                {
                    overlap[d] = this->m_overlap[d];
                    strides[d] = this->m_strides[d];
                }
                if (isPool)
                {
                    parameters.add("pool", true);
                    parameters.add("pool_size", overlap, dimensions);
                    parameters.add("stride", strides, dimensions);
                    return;
                }
                parameters.add("overlap", overlap, dimensions);
                if (std::any_of(strides, strides + dimensions, [](int s) { return s != 1; }))
                    parameters.add("stride", strides, dimensions);
                if (this->m_edge != Edge::Duplicate)     // the default
                    parameters.add("edge", to_string(this->m_edge));
                if (this->m_edge == Edge::Pad)
                    parameters.addNumber("pad", this->m_pad);
                if (this->m_updateMode != UpdateMode::Normal)
                    parameters.add("update_mode", to_string(this->m_updateMode));
            }

            // The backend of the call, checked: mirror mode (the edge mode None with an input of the size of the output; only the interior of the
            // output is computed) is not implemented for the Hybrid backend.
            Backend::Type checkMirrorBackend(Backend::Type type, const char *skeleton)
            {
                if (this->m_mirror_mode && type == Backend::Type::Hybrid)
                    SKEPU_ERROR(skeleton << " with the edge mode None and an input of the size of the output (mirror mode) is not implemented for the Hybrid backend");
                return type;
            }

            size_t expectedInputSize(size_t size, size_t dim) const
			{
				if (isPool) return this->m_overlap[dim] + this->m_strides[dim] * (size - 1);
				else if (this->m_edge == Edge::None) return size + 2 * this->m_overlap[dim];
				else return size;
			}

            bool isInputSizeValid(size_t out_size, size_t in_size, size_t dim) const
			{
                // input must be greater than or equal to the area that will be traversed
                // to obtain the outputs.
                if (this->isPool) 
                    return in_size >= this->getSmallestAllowedInputSizePool(out_size, dim);
                
                // input must be sized exactly so that there is no edge handling
                else if (this->m_edge == skepu::Edge::None)
                    return in_size == this->getAllowedInputSizeNone(out_size, dim);

                // difference between in_size and out_size must be even
                return this->isRegularInputSizeValid(in_size, out_size);
			}

			// On entry each thread count is the output extent of its dimension and each block count 1. The block shape is halved in its largest dimension until the
			// block and its tile fit the device; the grid then rounds up and overhangs the output, which the kernels guard.
			template <typename T, typename U, unsigned N, unsigned M>
			void configurePoolKernelParameters(size_t max_threads_per_block, const std::array<U*, N>& num_threads, const std::array<U*, N>& num_blocks,
											   bool should_use_global_memory, size_t max_shared_memory_per_block, const std::array<size_t*, M>& shared_memory, const std::array<size_t, M>& in_size)
			{
				std::array<U, N> extent;
				for (unsigned n = 0; n < N; ++n)
					extent[n] = *num_threads[n] * *num_blocks[n];

				while (true)
				{
					if (should_use_global_memory)
						for (size_t* shared_memory : shared_memory)
							*shared_memory = 0;
					else if (N == M)
						// thread dimension n is tensor dimension N-n-1 (innermost first)
						for (int n = N-1; n >= 0; --n)
						{
							const size_t d = N-n-1;
							*shared_memory[d] = std::min<size_t>(in_size[d], (*num_threads[n] - 1) * this->m_strides[d] + this->m_overlap[d]);
						}

					U total_threads = 1;
					for (U* numThread : num_threads)
						total_threads *= *numThread;

					size_t total_shared_memory = sizeof(T);
					for (size_t* shared_mem : shared_memory)
						total_shared_memory *= *shared_mem;

					if (total_threads <= max_threads_per_block && total_shared_memory <= max_shared_memory_per_block)
						break;

					bool modifiedSomething = false;
					int largest = 0;
					for (int n = 0; n < (int)N; ++n)
						if (*num_threads[n] >= *num_threads[largest]) largest = n;
					if (*num_threads[largest] > 1)
					{
						*num_threads[largest] = (*num_threads[largest] + 1) / 2;
						*num_blocks[largest] = (extent[largest] + *num_threads[largest] - 1) / *num_threads[largest];
						modifiedSomething = true;
					}
					if (!modifiedSomething)
					{
						std::string dim = std::to_string(M);
						SKEPU_ERROR("Could not find a valid setup of threads and blocks when running MapPool" << dim << "D Kernel");
					}
				}
			}

        public:
            using ResultArg = std::tuple<T>;
            using ElwiseArgs = std::tuple<T>;
            using ContainerArgs = typename MapOverlapFunc::ContainerArgs;
            using UniformArgs = typename MapOverlapFunc::UniformArgs;
            static constexpr bool prefers_matrix = false;

            static constexpr size_t InArity = 1;
            static constexpr size_t OutArity = MapOverlapFunc::outArity;
			static constexpr size_t numArgs = MapOverlapFunc::totalArity - (MapOverlapFunc::indexed ? 1 : 0) - (MapOverlapFunc::usesPRNG ? 1 : 0) + OutArity;
			static constexpr size_t anyArity = std::tuple_size<typename MapOverlapFunc::ContainerArgs>::value;

            static constexpr typename make_pack_indices<OutArity, 0>::type out_indices{};
            static constexpr typename make_pack_indices<InArity + OutArity, OutArity>::type elwise_indices{};
            static constexpr typename make_pack_indices<InArity + anyArity + OutArity, InArity + OutArity>::type any_indices{};
            static constexpr typename make_pack_indices<numArgs, InArity + anyArity + OutArity>::type const_indices{};

        }; // MapOverlapPar

    } // backend

} // skepu

#endif // MAPOVERLAP_PAR_H