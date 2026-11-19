#pragma once

#include <skepu-lib/benchmark.hpp>

#define SKEPU_MEASURE_REPEATS 9
#define SKEPU_ARG_SIZE_STEP_FACTOR 4
#define SKEPU_ARG_SIZE_MIN 16
#define SKEPU_ARG_SIZE_MAX (1 << 18)

namespace skepu
{	
	namespace backend
	{
		namespace tuner
		{
			template<typename T>
			struct container_args_tuple_transformer
			{};
			
			// Requires each of ´Types´ either be ´Vec<T>´ or ´Matrix<T>´ for some type ´T´
			template<typename... Types>
			struct container_args_tuple_transformer<std::tuple<Types...>>
			{
				using type = std::tuple<typename std::decay<Types>::type::ContainerType...>;
			};
			
			template<typename C>
			void container_update_host_invalidate(C &c)
			{
				c.updateHostAndInvalidateDevice();
			}
			
			template<class Tuple, size_t...Is>
			void update_host_invalidate_all_in_tuple(Tuple&& tuple, std::index_sequence<Is...>)
			{
				int hej[] = { 0, (container_update_host_invalidate(std::get<Is>(std::forward<Tuple>(tuple))), 0)... };
			}
			
			template<class Tuple>
			void update_host_invalidate_all_in_tuple(Tuple&& tuple)
			{
				update_host_invalidate_all_in_tuple(std::forward<Tuple>(tuple),
					std::make_index_sequence<std::tuple_size<typename std::decay<Tuple>::type>::value>{});
			}
			
#ifdef SKEPU_PRECOMPILED
			
			template<typename Skeleton, size_t... ResultIdx, size_t... ElwiseIdx, size_t... ContainerIdx, size_t... UniformIdx>
			void tune_impl(Skeleton& instance, const size_t min, const size_t max, const size_t factor, [[maybe_unused]] const size_t repeats,
				std::index_sequence<ResultIdx...>,    std::index_sequence<ElwiseIdx...>,
				std::index_sequence<ContainerIdx...>, std::index_sequence<UniformIdx...>)
			{
				// Tuple with container for the output container (can be empty)
				std::conditional_t<Skeleton::prefers_matrix,
					typename add_container_layer<Matrix, typename Skeleton::ResultArg>::type,
					typename add_container_layer<Vector, typename Skeleton::ResultArg>::type> resultArg;
				
				// Tuple with containers for the element-wise arguments (can be empty)
				std::conditional_t<Skeleton::prefers_matrix,
					typename add_container_layer<Matrix, typename Skeleton::ElwiseArgs>::type,
					typename add_container_layer<Vector, typename Skeleton::ElwiseArgs>::type> elwiseArgs;
				
				// Tuple with containers for the random-access container arguments (can be different container types, can be empty)
				typename container_args_tuple_transformer<typename Skeleton::ContainerArgs>::type containerArgs;
				
				// Tuple with uniform arguments (can be empty)
				typename Skeleton::UniformArgs uniformArgs;
				
				// The plan which will be generated
				ExecPlan *plan = new ExecPlan();
				plan->setCalibrated();
				
				// Run tests for all input sizes
				for (size_t i = min, prev_i = 0; i <= max; prev_i = i, i *= factor)
				{
					auto mintime = benchmark::TimeSpan::max();
					BackendSpec bestBackendSpec;
					
					// Run tests for all available backends
					for (auto backend : Backend::availableTypes())
					{
						BackendSpec spec{backend};
						instance.setBackend(spec);
						
						auto duration = benchmark::basicBenchmark(
							SKEPU_MEASURE_REPEATS, i,
							[&] (size_t) {
								instance(
									std::get<ResultIdx>(resultArg)...,
									std::get<ElwiseIdx>(elwiseArgs)...,
									std::get<ContainerIdx>(containerArgs)...,
									std::get<UniformIdx>(uniformArgs)...);
							},
							[&]([[maybe_unused]] benchmark::TimeSpan duration)
							{
								skepu::containerutils::updateHostAndInvalidateDevice(
									std::get<ResultIdx>(resultArg)...,
									std::get<ElwiseIdx>(elwiseArgs)...,
									std::get<ContainerIdx>(containerArgs)...);
							}
						);
						
						// If best time, save this
						if (duration < mintime)
						{
							mintime = duration;
							bestBackendSpec = spec;
						}
					}
					
					plan->add(prev_i, i, bestBackendSpec);
				}
				
				instance.setExecPlan(std::move(plan));
			}
			
			
			template<typename Skeleton>
			void tune(Skeleton& instance, size_t maxSize = SKEPU_ARG_SIZE_MAX)
			{
				tune_impl(instance, SKEPU_ARG_SIZE_MIN, maxSize, SKEPU_ARG_SIZE_STEP_FACTOR, SKEPU_MEASURE_REPEATS,
					std::make_index_sequence<std::tuple_size<typename Skeleton::ResultArg>::value>{},
					std::make_index_sequence<std::tuple_size<typename Skeleton::ElwiseArgs>::value>{},
					std::make_index_sequence<std::tuple_size<typename Skeleton::ContainerArgs>::value>{},
					std::make_index_sequence<std::tuple_size<typename Skeleton::UniformArgs>::value>{});
			}
			
#else
			
			template<typename S>
			void tune([[maybe_unused]] S& instance)
			{
				// Do nothing
			}
			
#endif
		}
	}
}
