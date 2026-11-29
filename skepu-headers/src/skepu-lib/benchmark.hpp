#pragma once
#ifndef SKEPU_BENCHMARK_H
#define SKEPU_BENCHMARK_H 1

#include <algorithm>
#include <chrono>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include <skepu3/impl/backend.hpp>
#include <skepu3/impl/meta_helpers.hpp>
#include <skepu3/impl/tracing.h>

namespace skepu
{
	namespace backend { inline void synchronize(); }   // defined by <skepu>

	namespace containerutils
	{
		inline void updateHostAndInvalidateDevice() {}

		template<typename Arg, typename... Args>
		inline void updateHostAndInvalidateDevice(Arg& arg, Args&&... args)
		{
			arg.updateHostAndInvalidateDevice();
			updateHostAndInvalidateDevice(std::forward<Args>(args)...);
		}

		inline void reserve([[maybe_unused]] size_t size) {}

		template<typename T, typename... Args>
		inline void reserve(size_t size, skepu::Matrix<T> &arg, Args&&... args);

		template<typename T, typename... Args>
		inline void reserve(size_t size, skepu::Vector<T> &arg, Args&&... args)
		{
			arg.reserve(size);
			reserve(size, std::forward<Args>(args)...);
		}

		template<typename T, typename... Args>
		inline void reserve(size_t size, [[maybe_unused]] skepu::Matrix<T> &arg, Args&&... args)
		{
		//	arg.reserve(size);
			reserve(size, std::forward<Args>(args)...);
		}

		inline void resize([[maybe_unused]] size_t size) {}

		template<typename T, typename... Args>
		inline void resize(size_t size, skepu::Matrix<T> &arg, Args&&... args);

		template<typename T, typename... Args>
		inline void resize(size_t size, skepu::Vector<T> &arg, Args&&... args)
		{
			arg.resize(size);
			resize(size, std::forward<Args>(args)...);
		}

		template<typename T, typename... Args>
		inline void resize(size_t size, skepu::Matrix<T> &arg, Args&&... args)
		{
			arg.resize(size, size);
			resize(size, std::forward<Args>(args)...);
		}
	} // namespace containerutils

	namespace benchmark
	{
		using TimeSpan = std::chrono::microseconds;

		inline std::tuple<size_t, size_t, size_t>
		parseArgs(int argc, char *argv[], size_t min = 1, size_t max = 1000, size_t reps = 10)
		{
			size_t minSize{min}, maxSize{max}, repetitions{reps};
			if (argc == 1)
				std::cerr << "Usage: " << argv[0] << " min-size max-size repetitions\n";
			if (argc > 1)
				minSize = std::stoul(argv[1]);
			if (argc > 2)
				maxSize = std::stoul(argv[2]);
			if (argc > 3)
				repetitions = std::stoul(argv[3]);

			return {minSize, maxSize, repetitions};
		}
		
		template<typename T>
		inline T median(std::vector<T> &v)
		{
			std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
			return *std::next(v.begin(), v.size() / 2);
		}

		class BenchmarkResult
		{
			using Key = std::pair<Backend::Type, size_t>;

		public:

			BenchmarkResult(std::string benchname): name(benchname)
			{}

			void set(Backend::Type type, size_t size, TimeSpan duration)
			{
				Key key = std::make_pair(type, size);
				data[key] = duration;
			}

			TimeSpan get(Backend::Type type, size_t size)
			{
				Key key = std::make_pair(type, size);
				return data[key];
			}

			void serialize(std::ostream &o = std::cout)
			{
				o << this->name << "\n";
				for (auto &entry : this->data)
				{
					o << entry.first.first << " " << entry.first.second << " " << entry.second.count() << "\n";
				}
			}

		private:
			std::string name;
			std::map<Key, TimeSpan> data;
		};

		using BenchmarkFunc = std::function<void(size_t size, BackendSpec &spec)>;

		// The time of a call of f until the devices are done with its work. Results stay on the device unless f reads them.
		template<typename BF, typename... Args>
		inline std::chrono::microseconds measure(BF f, Args&&... args)
		{
			SKEPU_TRACE_API_NO_SITE("benchmark.measure");
			skepu::backend::synchronize();   // earlier work is not timed
			auto t1 = std::chrono::steady_clock::now();
			f(std::forward<Args>(args)...);
			skepu::backend::synchronize();
			auto t2 = std::chrono::steady_clock::now();
			return std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1);
		}

		template<typename BF, typename... Args>
		inline std::chrono::microseconds measureMedian(size_t repeats, BF f, Args&&... args)
		{
			SKEPU_TRACE_API_NO_SITE("benchmark.measureMedian");
			if (repeats == 0)
				SKEPU_ERROR("benchmark::measureMedian: the number of repetitions must be at least 1");
			std::vector<TimeSpan> durations(repeats);
			for (auto &duration : durations)
				duration = measure(f, args...);   // the arguments are reused, so not forwarded
			return median(durations);
		}

		// deprecated, kept for compatibility
		template<typename BF, typename... Args>
		inline std::chrono::microseconds measureExecTime(BF f, Args&&... args)
		{
			return measure(f, std::forward<Args>(args)...);
		}

		// deprecated, kept for compatibility
		template<typename BF, typename... Args>
		inline std::chrono::microseconds measureExecTimeIdempotent(BF f, Args&&... args)
		{
			return measureMedian(3, f, std::forward<Args>(args)...);
		}


		using Callback = std::function<void(TimeSpan duration)>;

		inline void nullCallbackFn(TimeSpan) {}

		template<typename BF>
		inline std::vector<TimeSpan> measureForEachBackend(size_t repeats, size_t size, std::vector<BackendSpec> backends, BF f, Callback callback = nullCallbackFn SKEPU_CALL_SITE_PARAM)
		{
			SKEPU_TRACE_API("benchmark.measureForEachBackend");
			std::vector<TimeSpan> medianTimes;
			for (auto &spec : backends)
			{
				std::vector<TimeSpan> durations(repeats);

				// Run multiple tests to smooth out fluctuations
				for (auto &duration : durations)
				{
					duration = measure(f, size, spec);
					callback(duration);
				}

				// Find median execution time
				medianTimes.push_back(median(durations));
			}
			return medianTimes;
		}

		// Runs a skeleton instance with the currently set ExecPlan and BackendSpec ´repeats´ times
		// and returns the median execution time
		template<typename BF>
		inline TimeSpan basicBenchmark(size_t repeats, size_t size, BF f, Callback callback = nullCallbackFn SKEPU_CALL_SITE_PARAM)
		{
			SKEPU_TRACE_API("benchmark.basicBenchmark");
			std::vector<TimeSpan> durations(repeats);

			// Run multiple tests to smooth out fluctuations
			for (auto &duration : durations)
			{
				duration = measure(f, size);
				callback(duration);
			}

			// Find median execution time
			return median(durations);
		}

		// Returns the next size to run, or ´BENCHMARK_TERMINATE´ to stop the benchmarking
		using UpdateFunc = std::function<void(size_t nextSize)>;

		template<class Tuple, size_t...Is>
		inline void set_backend_tuple(Tuple&& tuple, BackendSpec &spec, std::index_sequence<Is...>)
		{
			SKEPU_EXPAND(std::get<Is>(tuple).setBackend(spec));
		}

		template<class Tuple>
		inline void set_backend_tuple(Tuple&& tuple, BackendSpec &spec)
		{
			set_backend_tuple(std::forward<Tuple>(tuple), spec,
				std::make_index_sequence<std::tuple_size<typename std::decay<Tuple>::type>::value>{});
		}

		template<class Tuple, size_t...Is>
		inline void reset_backend_tuple(Tuple&& tuple, std::index_sequence<Is...>)
		{
			SKEPU_EXPAND(std::get<Is>(tuple).resetBackend());
		}

		template<class Tuple>
		inline void reset_backend_tuple(Tuple&& tuple)
		{
			reset_backend_tuple(std::forward<Tuple>(tuple),
				std::make_index_sequence<std::tuple_size<typename std::decay<Tuple>::type>::value>{});
		}

		// Run tests for all available backends
		template<typename... Skeletons>
		inline BenchmarkResult fullBenchmark(
			std::string name, std::tuple<Skeletons...> &instances, size_t minSize, size_t maxSize, size_t repeats,
			BenchmarkFunc f, UpdateFunc update, Callback callback SKEPU_CALL_SITE_PARAM)
		{
			SKEPU_TRACE_API("benchmark.fullBenchmark");
			skepu::benchmark::BenchmarkResult result(name);
			const size_t stepFactor = 2;

			for (auto backend : Backend::availableTypes())
			{
				BackendSpec spec{backend};
				set_backend_tuple(instances, spec);
				for (size_t size = minSize; size <= maxSize; size *= stepFactor)
				{
					update(size);
					auto duration = basicBenchmark(repeats, size, f, callback SKEPU_CALL_SITE_FORWARD_ARG);
					result.set(backend, size, duration);
				}
			}

			reset_backend_tuple(instances);
			for (size_t size = minSize; size <= maxSize; size *= stepFactor)
			{
				update(size);
				auto duration = basicBenchmark(repeats, size, f, callback SKEPU_CALL_SITE_FORWARD_ARG);
				result.set(Backend::Type::Auto, size, duration);
			}
			return result;
		}

		template<typename Skeleton>
		inline BenchmarkResult fullBenchmark(
			std::string name, Skeleton &instance, size_t minSize, size_t maxSize, size_t repeats,
			BenchmarkFunc f, UpdateFunc update, Callback callback SKEPU_CALL_SITE_PARAM)
		{
			// the one region is that of the call of the program: the call below is for the same library function
			SKEPU_TRACE_API("benchmark.fullBenchmark");
			auto tuple = std::make_tuple(&instance);
			return fullBenchmark(name, tuple, minSize, maxSize, repeats, f, update, callback SKEPU_CALL_SITE_FORWARD_ARG);
		}
	} // namespace benchmarks
} // namespace skepu

#endif // SKEPU_BENCHMARK_H
