#ifndef SKELETON_COMMON_H
#define SKELETON_COMMON_H

namespace skepu
{
	namespace backend
	{
		struct NoForwarding { void finish() {} };

		// Shared by SeqSkeletonBase and SkeletonBase: where the instance is defined (for the traces) and its random stream
		class SkeletonCommon
		{
		public:
			void setSourceLoc([[maybe_unused]] std::string&& file_name, [[maybe_unused]] std::string&& file_content_hash, [[maybe_unused]] int line_nr)
			{
#ifdef SKEPU_TRACING
				this->m_file_name = std::move(file_name);
				this->m_file_content_hash = std::move(file_content_hash);
				this->m_line_nr = line_nr;
#endif
			}

#ifdef SKEPU_TRACING
			std::tuple<std::string&, std::string&, int> getSourceLoc()
			{
				return { this->m_file_name, this->m_file_content_hash, this->m_line_nr };
			}
#endif

			void setPRNG(PRNG &prng, size_t iterations = 1)
			{
				this->m_prng = &prng;
				this->m_prng->registerInstance(this, iterations);
			}

			PRNG *m_prng = nullptr;

		protected:
			PRNG &prng()
			{
				return this->m_prng ? *this->m_prng : getGlobalPRNG();
			}

			// The functions below do nothing for a skeleton whose user functions draw no numbers.

			// One trace event for the substreams made until finish() of the returned object
			template<size_t randomCount>
			auto forwardRandom()
			{
				if constexpr (randomCount == SKEPU_NO_RANDOM)
					return NoForwarding{};
				else
					return PRNG::Forwarding{this->prng(), this->traceInstance()};
			}

			// One substream for `size` elements
			template<size_t randomCount>
			auto prepareRandom([[maybe_unused]] size_t size)
			{
				if constexpr (randomCount == SKEPU_NO_RANDOM)
					return PRNG::Placeholder{};
				else
				{
					[[maybe_unused]] auto forwarding = this->forwardRandom<randomCount>();
					return this->prng().template asRandom<randomCount>(size);
				}
			}

			// Substreams of the threads of a host backend
			template<size_t randomCount>
			auto prepareRandom([[maybe_unused]] size_t size, [[maybe_unused]] size_t copies, [[maybe_unused]] size_t atomic_size = 1)
			{
				if constexpr (randomCount == SKEPU_NO_RANDOM)
					return PRNG::Placeholder{};
				else
				{
					[[maybe_unused]] auto forwarding = this->forwardRandom<randomCount>();
					return this->prng().template asRandom<randomCount>(size, copies, atomic_size);
				}
			}

#ifdef SKEPU_CUDA
			template<size_t randomCount>
			auto prepareRandom_CU([[maybe_unused]] size_t size, [[maybe_unused]] size_t copies, [[maybe_unused]] size_t atomic_size = 1)
			{
				if constexpr (randomCount == SKEPU_NO_RANDOM)
					return PRNG::Placeholder{};
				else
				{
					[[maybe_unused]] auto forwarding = this->forwardRandom<randomCount>();
					return this->prng().template asRandom_CU<randomCount>(size, copies, atomic_size);
				}
			}
#endif

			// skips the numbers of `size` elements that are not computed
			template<size_t randomCount>
			void skipRandom([[maybe_unused]] size_t size)
			{
				if constexpr (randomCount != SKEPU_NO_RANDOM)
				{
					[[maybe_unused]] auto forwarding = this->forwardRandom<randomCount>();
					this->prng().template skip<randomCount>(size);
				}
			}

			virtual tracing::TraceID traceInstance() const { return UniqueIdentifier::null(); }

#ifdef SKEPU_TRACING
			std::string m_file_name;
			std::string m_file_content_hash;
			int m_line_nr = -1;
#endif
		};
	}
}

#endif
