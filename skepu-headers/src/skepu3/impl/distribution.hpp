#pragma once

#include <cstddef>

namespace skepu
{
	// A hint for where the elements of a container live when the program has more than one part (processes, devices): block (the default),
	// block-cyclic, or replicated. It changes performance, never the result; with one part it does nothing.
	class Distribution
	{
	public:
		enum class Kind { Block, Cyclic, Replicated };

		static Distribution block()                       { return Distribution(Kind::Block, 0); }
		// blocks of `rows` elements of the leading axis, dealt out to the parts in turn
		static Distribution cyclic(size_t rows = 1)       { return Distribution(Kind::Cyclic, rows); }
		static Distribution replicated()                  { return Distribution(Kind::Replicated, 0); }

		Kind kind() const { return this->m_kind; }
		size_t blockRows() const { return this->m_rows; }

	private:
		Distribution(Kind kind, size_t rows): m_kind(kind), m_rows(rows) {}

		Kind m_kind;
		size_t m_rows;
	};
}
