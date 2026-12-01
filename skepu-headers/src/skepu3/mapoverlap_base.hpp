#pragma once

#include "skepu3/impl/common.hpp"



namespace skepu
{
    namespace impl
    {
		// The edge buffers of a line of n elements of a 1D MapOverlap, of any length against the overlap: `start` gets the positions
		// [-overlap, 2 * overlap) and `end` [n - 2 * overlap, n + overlap) of the line, with the edge handling applied. `read(i)` gives element i.
		template<typename T, typename Read>
		void overlap_edge_buffers(T *start, T *end, long n, long overlap, Edge edge, T const &pad, Read read)
		{
			if (n <= 0 || edge == Edge::None)
				return;
			auto at = [&](long i) -> T
			{
				if (i >= 0 && i < n)
					return read(i);
				if (edge == Edge::Cyclic)
					return read(((i % n) + n) % n);
				if (edge == Edge::Duplicate)
					return read(i < 0 ? 0 : n - 1);
				return pad;
			};
			for (long k = 0; k < 3 * overlap; ++k)
			{
				start[k] = at(k - overlap);
				end[k] = at(n - 2 * overlap + k);
			}
		}

        template<typename T>
		class MapOverlapBase
		{
		public:
			void setEdgeMode(Edge mode)
			{
				this->m_edge = mode;
			}

			Edge getEdgeMode() const
			{
				return this->m_edge;
			}

			void setPad(T pad)
			{
				this->m_pad = pad;
			}

			T getPad() const
			{
				return this->m_pad;
			}

			void setUpdateMode(UpdateMode mode)
			{
				this->m_updateMode = mode;
			}

			UpdateMode getUpdateMode() const
			{
				return this->m_updateMode;
			}

		protected:
			Edge m_edge = Edge::Duplicate;
			UpdateMode m_updateMode = skepu::UpdateMode::Normal;
			T m_pad {};
            int m_overlap[4] = {1, 1, 1, 1};

#ifdef SKEPU_METAL
            // see metal::OverlapKey; a kernel of one dimension has only the first overlap
            std::array<int, 5> metalKey(bool oneDimension = false) const
            {
                if (oneDimension)
                    return {static_cast<int>(this->m_edge), this->m_overlap[0], 1, 1, 1};
                return {static_cast<int>(this->m_edge), this->m_overlap[0], this->m_overlap[1], this->m_overlap[2], this->m_overlap[3]};
            }
#endif
            StrideList<4> m_strides{1, 1, 1, 1};
            bool m_mirror_mode = false;

            // Mirror mode (the edge mode None with an input of the size of the output; only the interior of the output is computed) when no element
            // has its whole overlap in the input: a dimension of the output is not larger than twice its overlap. Nothing is computed.
            template<typename... Sizes>
            bool mirrorHasNoInterior(Sizes... sizes) const
            {
                size_t k = 0;
                bool empty = false;
                ((empty = empty || (size_t)sizes <= 2 * (size_t)this->m_overlap[k++]), ...);
                return this->m_mirror_mode && empty;
            }

            // The update modes Red and Black compute the elements of one colour at a time, in several passes: the numbering of the random
            // numbers of the elements is not the same on all the backends, so the combination is not supported
            void checkUpdateModeRandom(size_t random_count) const
            {
                if (this->m_updateMode != UpdateMode::Normal && random_count != SKEPU_NO_RANDOM)
                    SKEPU_ERROR("MapOverlap: the update modes Red, Black and RedBlack cannot be used with a user function that uses random numbers");
            }

            // Checks first of all: the combination of update mode and random numbers (above), and, in the normal update mode, an output that is also an input.
            // The backend computes elements in its own order (and in parallel), so a stencil that reads what it writes has no defined result; only the update
            // modes Red, Black and RedBlack are made for in-place use.
            template<size_t... OI, size_t... EI, size_t... AI, typename... CallArgs>
            void checkUpdateMode(size_t random_count, pack_indices<OI...>, pack_indices<EI...>, pack_indices<AI...>, CallArgs&&... args) const
            {
                this->checkUpdateModeRandom(random_count);
                if (this->m_updateMode != UpdateMode::Normal)
                    return;
                bool overwritten = false;
                auto against_inputs = [&](auto &output)
                {
                    overwritten = overwritten
                        || (sameContainer(output, get<EI>(std::forward<CallArgs>(args)...)) || ...)
                        || (sameContainer(output, get<AI>(std::forward<CallArgs>(args)...)) || ...);
                };
                (against_inputs(get<OI>(std::forward<CallArgs>(args)...)), ...);
                if (overwritten)
                    SKEPU_ERROR("MapOverlap: an output is also an input of the call, which is not defined in the normal update mode (the elements are computed in an "
                        "order that depends on the backend, and in parallel). Use another container for the output, or setUpdateMode(skepu::UpdateMode::RedBlack)");
            }

            size_t getSmallestAllowedInputSizePool(size_t out_size, size_t dim) const
            {
                return (out_size - 1) * this->m_strides[dim] + this->m_overlap[dim];
            }

            size_t isRegularInputSizeValid(size_t in_size, size_t out_size) const
            {
                if (in_size >= out_size)
                    return ((in_size - out_size) % 2) == 0;
                return ((out_size - in_size) % 2) == 0;
            }

            size_t getAllowedInputSizeNone(size_t out_size, size_t dim) const
            {
                return out_size + 2 * this->m_overlap[dim];
            }
		};
    }
}
