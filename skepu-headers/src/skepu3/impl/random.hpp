#pragma once

#define SKEPU_PRNG_PLACEHOLDER {}

namespace skepu
{
	#define SKEPU_RAND_DEFAULT_SEED 0

	#define SKEPU_RND_MOD ((1LL << 48)-1)
	#define SKEPU_RND_EXP 1
	#define SKEPU_RND_BASE 0x5deece66d
	#define SKEPU_RND_INC 11
	#define SKEPU_RND_NORMAL_DIV (1LL << 31)

	// A draw is an affine map of the state modulo 2^48: any number of draws is its power, by repeated squaring
	namespace prng_detail
	{
#ifdef SKEPU_CUDA
#define SKEPU_PRNG_CONSTEXPR __host__ __device__ constexpr
#else
#define SKEPU_PRNG_CONSTEXPR constexpr
#endif
		struct AffineMap
		{
			uint64_t a, c;
		};

		SKEPU_PRNG_CONSTEXPR AffineMap draw_map()
		{
			AffineMap map{1, 0};
			for (size_t i = 0; i < SKEPU_RND_EXP; ++i)
				map = AffineMap{(map.a * SKEPU_RND_BASE) & SKEPU_RND_MOD, (map.c * SKEPU_RND_BASE + SKEPU_RND_INC) & SKEPU_RND_MOD};
			return map;
		}

		SKEPU_PRNG_CONSTEXPR AffineMap draws_map(size_t steps)
		{
			AffineMap base = draw_map(), total{1, 0};
			for (size_t remaining = steps; remaining > 0; remaining >>= 1)
			{
				if (remaining & 1)
					total = AffineMap{(base.a * total.a) & SKEPU_RND_MOD, (base.a * total.c + base.c) & SKEPU_RND_MOD};
				base = AffineMap{(base.a * base.a) & SKEPU_RND_MOD, (base.a * base.c + base.c) & SKEPU_RND_MOD};
			}
			return total;
		}

		SKEPU_PRNG_CONSTEXPR uint64_t advance(uint64_t state, AffineMap map)
		{
			return (map.a * state + map.c) & SKEPU_RND_MOD;
		}
	}

	// [deprecated-random-reference] Tags the code that exists for the deprecated form skepu::Random<N> &, to be removed with it.
	// SKEPU_ALLOW_RANDOM_REFERENCE turns the warning off.
	namespace deprecated_random
	{
#ifndef SKEPU_ALLOW_RANDOM_REFERENCE
		template<typename Func>
		[[deprecated("a user function with a skepu::Random<N> & parameter is deprecated: take the stream by value, skepu::Random<N>")]]
		constexpr void warn() {}
#else
		template<typename Func>
		constexpr void warn() {}
#endif
	}

	struct RandomForCL
	{
		uint64_t m_state;
	};

	// For substreams computed in the kernel: item i starts i * per + min(i, rest) * extra numbers after `state`. `counting`: SKEPU_DEBUG_PRNG,
	// where the state counts the numbers. Same layout as skepu_random_split in the kernels.
	struct RandomSplitCL
	{
		uint64_t state, per, rest, extra, counting;
	};

	struct RandomImpl
	{
		using State = uint64_t;
		using RetType = uint32_t;
		using Normalized = double;

		State m_state;
#ifdef SKEPU_PRNG_VERIFY_FORWARD
		int m_valid_uses;
#endif

		RandomImpl()
		: m_state{0}
#ifdef SKEPU_PRNG_VERIFY_FORWARD
		, m_valid_uses{0}
#endif
		{}

		RandomImpl(State state, [[maybe_unused]] int uses)
		: m_state{state}
#ifdef SKEPU_PRNG_VERIFY_FORWARD
		, m_valid_uses{uses}
#endif
		{}

#ifdef SKEPU_CUDA
	__host__ __device__
#endif
		RetType get()
		{
#ifdef SKEPU_PRNG_VERIFY_FORWARD
#pragma omp critical
{
			this->m_valid_uses--;
			if (this->m_valid_uses < 0)
				SKEPU_ERROR("Random object ran out of valid uses");
}
#endif

#ifdef SKEPU_DEBUG_PRNG
			return ++this->m_state;
#else
			for (size_t i = 0; i < SKEPU_RND_EXP; ++i)
				this->m_state = (this->m_state * SKEPU_RND_BASE + SKEPU_RND_INC) & SKEPU_RND_MOD;
			return this->m_state >> 17;
#endif
		}

#ifdef SKEPU_CUDA
	__host__ __device__
#endif
		Normalized getNormalized()
		{
			const auto val = this->get();
			return (Normalized)val / SKEPU_RND_NORMAL_DIV;
		}

	};

	template<size_t GetCount = 0>
	class Random: public RandomImpl
	{
	public:

		Random(uint64_t state, int uses)
		: RandomImpl{state, uses}
		{}

		Random()
		: RandomImpl{}
		{}

		// Moves on by the N draws of an element, however many it drew
#ifdef SKEPU_CUDA
	__host__ __device__
#endif
		void skip()
		{
#ifdef SKEPU_DEBUG_PRNG
			this->m_state += GetCount;
#else
			constexpr prng_detail::AffineMap map = prng_detail::draws_map(GetCount);
			this->m_state = prng_detail::advance(this->m_state, map);
#endif
#ifdef SKEPU_PRNG_VERIFY_FORWARD
			this->m_valid_uses -= (int)GetCount;
#endif
		}
/*
		operator Random<>*()
		{
			return reinterpret_cast<Random<>*>(this);
		}*/
	};

	// A copy of the stream for an element, which the stream moves on from; called by the generated CUDA kernels for the stream of each thread
	template<size_t GetCount>
#ifdef SKEPU_CUDA
	__host__ __device__
#endif
	Random<GetCount> next_stream(Random<GetCount> &stream)
	{
		Random<GetCount> element = stream;
		stream.skip();
		return element;
	}

	// The substreams of the threads of a host backend
	template<size_t GetCount>
	class Substreams
	{
	public:
		explicit Substreams(size_t count) { this->m_streams.reserve(count); }
		void add(uint64_t state, int uses) { this->m_streams.emplace_back(state, uses); }
		Random<GetCount> &operator()(size_t i) { return this->m_streams[i]; }

	private:
		std::vector<Random<GetCount>> m_streams;
	};

	class PRNG
	{
	public:
		using State = RandomImpl::State;
		using RetType = RandomImpl::RetType;
		using Normalized = RandomImpl::Normalized;

		struct Placeholder {
			Placeholder operator()(size_t) { return {}; };
			Placeholder updateDevice_CL(int, int, void*, bool) { return {}; }
			Placeholder* updateDevice_CU(int, size_t, size_t, AccessMode, bool = false, size_t = 0) { return this; }
			Placeholder getDeviceDataPointer() { return {}; }
			int getAddress() { return 0; }
		};

	private:
		State m_state;
		size_t m_next_iterations = 0;
		void *m_target_instance = nullptr;
#ifdef SKEPU_TRACING
		// of the trace event of the forwarding in progress
		size_t m_substreams = 0, m_steps = 0;
		int m_forwarding = 0;
#endif // SKEPU_TRACING

		// A number of steps of the stream as one affine map of the state
		struct Jump
		{
			uint64_t a, c;

			State operator()(State state) const
			{
#ifdef SKEPU_DEBUG_PRNG
				return state + c;
#else
				return prng_detail::advance(state, {a, c});
#endif
			}
		};

		static constexpr Jump jump(size_t steps)
		{
#ifdef SKEPU_DEBUG_PRNG
			return {1, steps};
#else
			const prng_detail::AffineMap map = prng_detail::draws_map(steps);
			return {map.a, map.c};
#endif
		}

		// Hands out `copies` substreams that together have `size` elements, in chunks of whole `atomic_size` (which divides size):
		// make(state, elements) for each. An element draws `draws` numbers
		template<typename Make>
		void split(size_t size, size_t copies, size_t atomic_size, size_t draws, Make make)
		{
			if (copies == 0)
				return;
			const size_t chunks = size / atomic_size, rest = chunks % copies;
			const size_t shorter = chunks / copies * atomic_size, longer = shorter + atomic_size;
			// only two lengths: each substream is one multiplication
			const Jump past_shorter = jump(shorter * draws), past_longer = jump(longer * draws);
			for (size_t i = 0; i < copies; ++i)
			{
				const size_t elements = i < rest ? longer : shorter;
				make(this->m_state, elements);
				this->m_state = (i < rest ? past_longer : past_shorter)(this->m_state);
			}
			this->count(size * draws, shorter > 0 ? copies : rest);
		}

		void count([[maybe_unused]] size_t steps, [[maybe_unused]] size_t substreams)
		{
#ifdef SKEPU_TRACING
			this->m_steps += steps;
			if (steps > 0)
				this->m_substreams += substreams;
#endif
		}

#ifdef SKEPU_TRACING
	public:
		std::string m_label;
		UniqueIdentifier::ID m_object_id;
#endif // SKEPU_TRACING
		

	public:

		PRNG(State seed = SKEPU_RAND_DEFAULT_SEED, [[maybe_unused]] std::string label = "PRNG stream")
#ifndef SKEPU_DEBUG_PRNG
		: m_state{(seed << 32) + 0x330E}
#else
		: m_state{seed}
#endif
		{
			SKEPU_DEBUG_TEXT_LEVEL2("Creating PRNG stream with state " << this->m_state);
#ifdef SKEPU_TRACING
			this->m_object_id = UniqueIdentifier::generate();
			this->m_label = label;
			SKEPU_TRACE_ALLOCATION(this->m_object_id, this->m_label, __LINE__, 1, sizeof(State), "PRNG state");
#endif // SKEPU_TRACING
		}

		// A stream with a name (the label that a trace shows) and, optionally, a seed: skepu::PRNG prng("noise"); the default seed is the one of PRNG().
		explicit PRNG(std::string label, State seed = SKEPU_RAND_DEFAULT_SEED): PRNG(seed, label) {}

		// for frontends that save and restore a stream
		State state() const { return this->m_state; }
		void setState(State state) { this->m_state = state; }

		// While one exists, the numbers handed out form one "prng_forward" event, recorded by the outermost
		class Forwarding
		{
		public:
#ifdef SKEPU_TRACING
			Forwarding(PRNG &prng, UniqueIdentifier::ID instance): m_prng{&prng}, m_instance{instance}
			{
				if (prng.m_forwarding++ == 0)
				{
					prng.m_steps = prng.m_substreams = 0;
					this->m_start = tracing::timestamp_now();
				}
			}

			void finish()
			{
				if (this->m_prng && --this->m_prng->m_forwarding == 0 && this->m_prng->m_steps > 0)
					SKEPU_TRACE_PRNG_FORWARD(this->m_start, this->m_prng->getObjectID(), this->m_prng->getLabel(), this->m_instance, this->m_prng->m_substreams, this->m_prng->m_steps);
				this->m_prng = nullptr;
			}

			~Forwarding() { this->finish(); }

		private:
			PRNG *m_prng;
			UniqueIdentifier::ID m_instance;
			unsigned long m_start = 0;
#else
			Forwarding(PRNG &, UniqueIdentifier::ID) {}
			void finish() {}
#endif
		public:
			Forwarding(Forwarding const &) = delete;
			Forwarding &operator=(Forwarding const &) = delete;
		};

		void registerInstance(void *obj, size_t iterations)
		{
			this->m_target_instance = obj;
			this->m_next_iterations = iterations;
		}

		RetType get()
		{
			this->forward(1);
			return this->m_state >> 17;
		}

		Normalized getNormalized()
		{
			return (Normalized)this->get() / SKEPU_RND_NORMAL_DIV;
		}

		void forward(size_t steps)
		{
			this->m_state = jump(steps)(this->m_state);
		}

		// Advances the stream past numbers that no substream draws
		template<size_t GetCount>
		void skip(size_t size)
		{
			this->forward(size * GetCount);
			this->count(size * GetCount, 0);
		}

		template<size_t GetCount>
		Random<GetCount> asRandom(size_t size)
		{
			const size_t uses = size * GetCount;
			Random<GetCount> substream(this->m_state, uses);
			this->forward(uses);
			this->count(uses, 1);
			return substream;
		}

		template<size_t GetCount>
		Substreams<GetCount> asRandom(size_t size, size_t copies, size_t atomic_size = 1)
		{
			Substreams<GetCount> substreams(copies);
			this->split(size, copies, atomic_size, GetCount, [&](State state, size_t elements) { substreams.add(state, elements * GetCount); });
			return substreams;
		}

#ifdef SKEPU_CUDA

		// The substreams in a container, to copy to a device
		template<size_t GetCount>
		skepu::Vector<Random<GetCount>> asRandom_CU(size_t size, size_t copies, size_t atomic_size = 1)
		{
			skepu::Vector<Random<GetCount>> substreams(copies, "[Internal PRNG]");
			Random<GetCount> *next = substreams.getAddress(); // no device copies yet: written directly
			this->split(size, copies, atomic_size, GetCount, [&](State state, size_t elements) { *next++ = Random<GetCount>(state, elements * GetCount); });
			return substreams;
		}

#endif

#ifdef SKEPU_OPENCL

		// The substreams of asRandom_CL, without making them
		template<size_t GetCount>
		RandomSplitCL asSplit_CL(size_t size, size_t copies)
		{
#ifdef SKEPU_DEBUG_PRNG
			const uint64_t counting = 1;
#else
			const uint64_t counting = 0;
#endif
			RandomSplitCL split{this->m_state, 0, 0, GetCount, counting};
			if (copies > 0)
			{
				split.per = size / copies * GetCount;
				split.rest = size % copies;
				this->forward(size * GetCount);
				this->count(size * GetCount, size < copies ? size : copies);
			}
			return split;
		}

		template<size_t GetCount>
		skepu::Vector<RandomForCL> asRandom_CL(size_t size, size_t copies, size_t atomic_size = 1)
		{
			skepu::Vector<RandomForCL> substreams(copies, "[Internal PRNG]");
			RandomForCL *next = substreams.getAddress(); // no device copies yet: written directly
			this->split(size, copies, atomic_size, GetCount, [&](State state, size_t) { *next++ = RandomForCL{state}; });
			return substreams;
		}

#endif

#ifdef SKEPU_TRACING
		std::string getLabel()
		{
			if (this->m_label != "")
				return this->m_label;

			std::stringstream ss;
			ss << skepu::debug.getObjectName(this);
			return ss.str();
		}

		UniqueIdentifier::ID getObjectID()
		{
			return this->m_object_id;
		}
#endif

	};

	inline PRNG& getGlobalPRNG()
	{
		static PRNG prng(SKEPU_RAND_DEFAULT_SEED, "[Global PRNG]");
		return prng;
	}


	/* METAPROGRAMMING */

#define SKEPU_NO_RANDOM ((size_t)-1)


	// Check if type is skepu::Random
	template<typename T>
	struct is_random: std::false_type {};

	template<size_t RC>
	struct is_random<skepu::Random<RC>>: std::true_type {};

	// [deprecated-random-reference]
	template<size_t RC>
	struct is_random<skepu::Random<RC> &>: std::true_type {};


	// Get random count from type
	template<typename... Ts>
	struct get_random_count: std::integral_constant<size_t, SKEPU_NO_RANDOM> {};

	template<typename T, typename... Ts>
	struct get_random_count<T, Ts...>: get_random_count<Ts...> {};

	template<size_t RC, typename... Ts>
	struct get_random_count<skepu::Random<RC>, Ts...>: std::integral_constant<int, RC> {};

	// [deprecated-random-reference]
	template<size_t RC, typename... Ts>
	struct get_random_count<skepu::Random<RC>&, Ts...>: std::integral_constant<int, RC> {};



	// Check if parameter pack contains a random type
	template<typename... Args>
	struct has_random: std::false_type {};

	// [deprecated-random-reference]
	template<size_t RC, typename... Args>
	struct has_random<skepu::Random<RC> &, Args...>: std::true_type {};

	template<size_t RC, typename... Args>
	struct has_random<skepu::Random<RC>, Args...>: std::true_type {};

	template<typename T, typename... Args>
	struct has_random<T, Args...>: has_random<Args...> {};


	// By value, the stream is positioned at the element. By reference, it is passed through the elements: each draws from where the previous one left
	template<typename... Args>
	struct random_by_value: std::false_type {};

	template<size_t RC, typename... Args>
	struct random_by_value<skepu::Random<RC>, Args...>: std::true_type {};

	// [deprecated-random-reference]
	template<size_t RC, typename... Args>
	struct random_by_value<skepu::Random<RC> &, Args...>: std::false_type {};

	template<typename T, typename... Args>
	struct random_by_value<T, Args...>: random_by_value<Args...> {};

	template<typename Parameters>
	struct random_by_value_in;

	template<typename... Args>
	struct random_by_value_in<std::tuple<Args...>>: random_by_value<Args...> {};

	template<typename T>
	struct lambda_has_random {};

	template<typename Ret, typename Class, typename... Args>
	struct lambda_has_random<Ret(Class::*)(Args...) const>
	: has_random<Args...> {};

	template<typename Ret, typename Class, typename... Args>
	struct lambda_has_random<Ret(Class::*)(Args...)>
	: has_random<Args...> {};

}
