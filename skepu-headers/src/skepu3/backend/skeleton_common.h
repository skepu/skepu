#ifndef SKELETON_COMMON_H
#define SKELETON_COMMON_H

namespace skepu
{
	namespace backend
	{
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

			template<size_t randomCount, SKEPU_REQUIRES(randomCount != SKEPU_NO_RANDOM)>
			Random<randomCount> prepareRandom(size_t size)
			{
				return this->prng().template asRandom<randomCount>(size);
			}

			template<size_t randomCount, SKEPU_REQUIRES(randomCount != SKEPU_NO_RANDOM)>
			skepu::Vector<Random<randomCount>> prepareRandom(size_t size, size_t copies, size_t atomic_size = 1)
			{
				return this->prng().template asRandom<randomCount>(size, copies, atomic_size);
			}

			template<size_t randomCount, SKEPU_REQUIRES(randomCount == SKEPU_NO_RANDOM)>
			PRNG::Placeholder prepareRandom([[maybe_unused]] size_t size = 0, [[maybe_unused]] size_t copies = 0, [[maybe_unused]] size_t atomic_size = 0)
			{
				return {};
			}

#ifdef SKEPU_TRACING
			std::string m_file_name;
			std::string m_file_content_hash;
			int m_line_nr = -1;
#endif
		};
	}
}

#endif
