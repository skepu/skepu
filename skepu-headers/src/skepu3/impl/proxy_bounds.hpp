#pragma once

// Run-time checks of the proxy arguments that are selected by an index (slices, MatRow, MatCol) against the index range of the call, where the call is made, as the
// sizes of the other containers are (the static part, the types, is in call_check.hpp). The headers read the proxy at the index without checking it, so a container
// with too few slices, rows or columns is read outside its memory.

#include <array>
#include <string>

namespace skepu
{
	namespace proxy_bounds
	{
		template<typename Tag> struct slice_axes: std::integral_constant<int, 0> {};
		template<> struct slice_axes<ProxyTag::Slice1D>: std::integral_constant<int, 1> {};
		template<> struct slice_axes<ProxyTag::Slice2D>: std::integral_constant<int, 2> {};
		template<> struct slice_axes<ProxyTag::Slice3D>: std::integral_constant<int, 3> {};

		// The extents of a container: its size_info (a Vector: its size, then 1); a SparseMatrix has its rows and columns
		template<typename Container>
		inline std::array<size_t, 4> extents(const Container &c)
		{
			if constexpr (is_instance_of<SparseMatrix, remove_cvref_t<Container>>::value)
				return { c.rows(), c.cols(), 1, 1 };
			else
			{
				const auto info = c.size_info();
				return { std::get<0>(info), std::get<1>(info), std::get<2>(info), std::get<3>(info) };
			}
		}

		inline std::string join(const std::array<size_t, 4> &e, int n)
		{
			std::string s;
			for (int a = 0; a < n; ++a) s += (a ? " x " : "") + std::to_string(e[a]);
			return s;
		}

		// The index range of the output of a Map: the extents of the output, and their number. `size` is the number of the elements that a Vector output has in the strided
		// sequence, which its index counts.
		template<typename Out>
		inline std::array<size_t, 4> map_range(const Out &out, size_t size, int &dim)
		{
			const auto &parent = out.getParent();
			dim = proxy_rules::data_dimension<remove_cvref_t<decltype(parent)>>::value;
			auto e = extents(parent);
			if (dim == 1)
				e[0] = size;
			return e;
		}

		// A proxy argument of a Map. The first components of the index of the output element select a slice (as many as the container has axes outside the slice); the
		// first select a MatRow (a Vector output: its element, a Matrix output: its row), the last a MatCol (its column, or the element of a Vector).
		template<typename Proxy, typename Tag>
		inline void map(const char *skeleton, const Proxy &p, Tag, const std::array<size_t, 4> &range, int dim)
		{
			if constexpr (slice_axes<Tag>::value > 0)
			{
				constexpr int lead = proxy_rules::data_dimension<remove_cvref_t<Proxy>>::value - slice_axes<Tag>::value;
				const auto e = extents(p);
				for (int a = 0; a < lead; ++a)
					if (a >= dim || range[a] > e[a])
						SKEPU_ERROR(skeleton << ": a slice argument has " << join(e, lead) << " slices along its leading axes, and the index of the output ranges over " << join(range, dim)
							<< " (its first " << lead << " components select the slice)");
			}
			else if constexpr (std::is_same<Tag, ProxyTag::MatRow>::value)
			{
				if (range[0] > extents(p)[0])
					SKEPU_ERROR(skeleton << ": a MatRow argument has " << extents(p)[0] << " rows, and the index of the output goes up to " << range[0]);
			}
			else if constexpr (std::is_same<Tag, ProxyTag::MatCol>::value)
			{
				const size_t needed = dim == 1 ? range[0] : range[1];
				if (needed > extents(p)[1])
					SKEPU_ERROR(skeleton << ": a MatCol argument has " << extents(p)[1] << " columns, and the index of the output goes up to " << needed);
			}
		}

		// A proxy argument of a MapPairs or a MapPairsReduce: a MatRow is selected by the row of a pair, a MatCol by its column. The pairs of the call are the rows
		// from `first_row` on: of a distributed matrix, the call has the part that begins there, and the MatRow matrix a part that begins at its index origin.
		template<typename Proxy, typename Tag>
		inline void pairs(const char *skeleton, const Proxy &p, Tag, size_t first_row, size_t rows, size_t cols)
		{
			if constexpr (std::is_same<Tag, ProxyTag::MatRow>::value)
			{
				const size_t has = p.indexOrigin() + extents(p)[0];
				if (first_row + rows > has)
					SKEPU_ERROR(skeleton << ": a MatRow argument has " << has << " rows, and the pairs go up to row " << first_row + rows);
			}
			else if constexpr (std::is_same<Tag, ProxyTag::MatCol>::value)
				if (cols > extents(p)[1])
					SKEPU_ERROR(skeleton << ": a MatCol argument has " << extents(p)[1] << " columns, and the pairs have " << cols);
		}

		// A proxy argument of a MapReduce: a MatRow is selected by the row of the index of the element, which is `rows` rows at most (the extent of the first axis of the
		// elements of the reduction; their number when the function has no index, as the element is then numbered in the sequence).
		template<typename Proxy, typename Tag>
		inline void mapreduce(const char *skeleton, const Proxy &p, Tag, size_t rows)
		{
			if constexpr (std::is_same<Tag, ProxyTag::MatRow>::value)
				if (rows > extents(p)[0])
					SKEPU_ERROR(skeleton << ": a MatRow argument has " << extents(p)[0] << " rows, and the reduction selects rows up to " << rows);
		}
	}
}
