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
		struct AffineMap
		{
			uint64_t a, c;
		};

		constexpr AffineMap draw_map()
		{
			AffineMap map{1, 0};
			for (size_t i = 0; i < SKEPU_RND_EXP; ++i)
				map = AffineMap{(map.a * SKEPU_RND_BASE) & SKEPU_RND_MOD, (map.c * SKEPU_RND_BASE + SKEPU_RND_INC) & SKEPU_RND_MOD};
			return map;
		}

		constexpr AffineMap draws_map(size_t steps)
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

		constexpr uint64_t advance(uint64_t state, AffineMap map)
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
		struct [[deprecated("a user function with a skepu::Random<N> & parameter is deprecated: take the stream by value, skepu::Random<N>")]] reference_parameter {};

		template<typename Func>
		constexpr void warn() { [[maybe_unused]] reference_parameter<Func> deprecated; }
#else
		template<typename Func>
		constexpr void warn() {}
#endif
	}

	struct RandomForCL
	{
		uint64_t m_state;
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
#ifdef SKEPU_CUDA
	__host__ __device__
#endif
	template<size_t GetCount>
	Random<GetCount> next_stream(Random<GetCount> &stream)
	{
		Random<GetCount> element = stream;
		stream.skip();
		return element;
	}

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
		//	SKEPU_DEBUG_TEXT_LEVEL2("Forwarding PRNG stream: " << steps << " steps" << " from state " << this->m_state);
#ifdef SKEPU_DEBUG_PRNG
			this->m_state += steps;
#else
			this->m_state = prng_detail::advance(this->m_state, prng_detail::draws_map(steps));
#endif
		}

		template<size_t GetCount>
		Random<GetCount> asRandom(size_t size)
		{
			size_t uses = size * GetCount;
			Random<GetCount> retval(this->m_state, uses);
			this->forward(uses);
			return retval;
		}

		template<size_t GetCount>
		skepu::Vector<Random<GetCount>> asRandom(size_t size, size_t copies, size_t atomic_size = 1)
		{
			// precondition: size | atomic_size
			size_t atomic_chunk_count = size / atomic_size;
			size_t sub_chunk = atomic_chunk_count / copies;
			size_t sub_rest = atomic_chunk_count % copies;
			size_t chunk = sub_chunk * atomic_size;

			/*
			std::cout << "size: " << size << "\n";
			std::cout << "copies: " << copies << "\n";
			std::cout << "atomic_size: " << atomic_size << "\n";
			std::cout << "atomic_chunk_count: " << atomic_chunk_count << "\n";
			std::cout << "sub_chunk: " << sub_chunk << "\n";
			std::cout << "sub_rest: " << sub_rest << "\n";
			std::cout << "chunk: " << chunk << "\n";
			std::cout << "rest: " << rest << "\n";*/

			skepu::Vector<Random<GetCount>> retval_vec(copies, "[Internal PRNG]");
			for (size_t i = 0; i < copies; ++i)
			{
				size_t uses = (chunk + (i < sub_rest ? atomic_size : 0)) * GetCount;
				retval_vec[i] = Random<GetCount>(this->m_state, uses);
				this->forward(uses);
			}

			return retval_vec;
		}

#ifdef SKEPU_OPENCL

		template<size_t GetCount>
		skepu::Vector<RandomForCL> asRandom_CL(size_t size, size_t copies, size_t atomic_size = 1)
		{
			// precondition: size | atomic_size
			size_t atomic_chunk_count = size / atomic_size;
			size_t sub_chunk = atomic_chunk_count / copies;
			size_t sub_rest = atomic_chunk_count % copies;
			size_t chunk = sub_chunk * atomic_size;
			size_t rest = sub_rest * atomic_size;


			/*

			std::cout << "size: " << size << "\n";
			std::cout << "copies: " << copies << "\n";
			std::cout << "atomic_size: " << atomic_size << "\n";
			std::cout << "atomic_chunk_count: " << atomic_chunk_count << "\n";
			std::cout << "sub_chunk: " << sub_chunk << "\n";
			std::cout << "sub_rest: " << sub_rest << "\n";
			std::cout << "chunk: " << chunk << "\n";
			std::cout << "rest: " << rest << "\n";*/

			skepu::Vector<RandomForCL> retval_vec(copies, "[Internal PRNG]");
			for (size_t i = 0; i < copies; ++i)
			{
				size_t uses = (chunk + (i < sub_rest ? atomic_size : 0));
				retval_vec[i] = RandomForCL{this->m_state};
				this->forward(uses * GetCount);
			}
			return retval_vec;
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
