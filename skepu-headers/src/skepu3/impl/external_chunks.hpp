#pragma once
#ifndef SKEPU_EXTERNAL_CHUNKS_HPP
#define SKEPU_EXTERNAL_CHUNKS_HPP 1

// skepu::external_chunks: host code that runs on every part, on the rows that the part owns (design/dnn-mpi/DESIGN.md, M4).
// It is called once for each box that the part owns: once, with all rows, on one node.

#include <array>
#include <cassert>
#include <string>
#include <tuple>
#include <vector>

#include "skepu3/impl/external.hpp"
#include "skepu3/vector.hpp"
#include "skepu3/matrix.hpp"
#include "skepu3/tensor.hpp"

namespace skepu
{
	/*!
	 *  A dense box of a container of rank N: a part of its leading axis and the whole of the other axes. The indices
	 *  of operator() are global, those of the container.
	 */
	template<typename T, size_t N>
	class Chunk
	{
		static_assert(N >= 1 && N <= 4, "a chunk has the rank of a Vector, Matrix, Tensor3 or Tensor4");

	public:
		Chunk(T *data, const std::array<size_t, N> &origin, const std::array<size_t, N> &size): m_data(data), m_origin(origin), m_size(size) {}

		// Dense, row-major over the extents of the box
		T *data() const { return this->m_data; }
		size_t size() const { size_t n = 1; for (size_t extent : this->m_size) n *= extent; return n; }

		size_t size_i() const { return this->m_size[0]; }
		size_t size_j() const { static_assert(N >= 2, "no second axis"); return this->m_size[N >= 2 ? 1 : 0]; }
		size_t size_k() const { static_assert(N >= 3, "no third axis"); return this->m_size[N >= 3 ? 2 : 0]; }
		size_t size_l() const { static_assert(N >= 4, "no fourth axis"); return this->m_size[N >= 4 ? 3 : 0]; }

		// The global index of the first element of the box along each axis
		size_t origin_i() const { return this->m_origin[0]; }
		size_t origin_j() const { static_assert(N >= 2, "no second axis"); return this->m_origin[N >= 2 ? 1 : 0]; }
		size_t origin_k() const { static_assert(N >= 3, "no third axis"); return this->m_origin[N >= 3 ? 2 : 0]; }
		size_t origin_l() const { static_assert(N >= 4, "no fourth axis"); return this->m_origin[N >= 4 ? 3 : 0]; }

		template<typename... Indices>
		T &operator()(Indices... indices) const
		{
			static_assert(sizeof...(Indices) == N, "one index for each axis of the chunk");
			const std::array<size_t, N> global{{(size_t)indices...}};
			size_t offset = 0;
			for (size_t axis = 0; axis < N; ++axis)
			{
				assert(global[axis] >= this->m_origin[axis] && global[axis] - this->m_origin[axis] < this->m_size[axis] && "index outside the chunk");
				offset = offset * this->m_size[axis] + (global[axis] - this->m_origin[axis]);
			}
			return this->m_data[offset];
		}

		T &operator[](size_t index) const
		{
			static_assert(N == 1, "operator[] is for a Chunk1D");
			return (*this)(index);
		}

	private:
		T *m_data;
		std::array<size_t, N> m_origin, m_size;
	};

	template<typename T> using Chunk1D = Chunk<T, 1>;
	template<typename T> using Chunk2D = Chunk<T, 2>;
	template<typename T> using Chunk3D = Chunk<T, 3>;
	template<typename T> using Chunk4D = Chunk<T, 4>;

	// The rank of a container, and of the tile of a distributed container
	template<typename Container> struct chunk_rank;
	template<typename T> struct chunk_rank<Vector<T>> : std::integral_constant<size_t, 1> {};
	template<typename T> struct chunk_rank<Matrix<T>> : std::integral_constant<size_t, 2> {};
	template<typename T> struct chunk_rank<Tensor3<T>> : std::integral_constant<size_t, 3> {};
	template<typename T> struct chunk_rank<Tensor4<T>> : std::integral_constant<size_t, 4> {};

	namespace chunk_detail
	{
		template<typename T> std::array<size_t, 1> extents(const Vector<T> &c) { return {{c.size()}}; }
		template<typename T> std::array<size_t, 2> extents(const Matrix<T> &c) { return {{c.size_i(), c.size_j()}}; }
		template<typename T> std::array<size_t, 3> extents(const Tensor3<T> &c) { return {{c.size_i(), c.size_j(), c.size_k()}}; }
		template<typename T> std::array<size_t, 4> extents(const Tensor4<T> &c) { return {{c.size_i(), c.size_j(), c.size_k(), c.size_l()}}; }
	}

	// The chunk of a node container (a whole container, or the tile of a part on MPI) whose first row is the global row origin_i.
	// The host data is current. A chunk for reading has const elements.
	template<bool Write, typename Container>
	auto node_chunk(Container &c, size_t origin_i)
	{
		constexpr size_t N = chunk_rank<std::remove_const_t<Container>>::value;
		using Element = std::remove_pointer_t<decltype(c.getAddress())>;
		using Pointee = std::conditional_t<Write, std::remove_const_t<Element>, const std::remove_const_t<Element>>;
		c.flush();
		std::array<size_t, N> origin{};
		origin[0] = origin_i;
		return Chunk<Pointee, N>(c.getAddress(), origin, chunk_detail::extents(c));
	}

	template<typename ReadTuple, typename WriteTuple, typename OP, size_t... RI, size_t... WI>
	void external_chunks_node(OP &&op, ReadTuple &cr, WriteTuple &cw, pack_indices<RI...>, pack_indices<WI...>)
	{
		// a container in the write list is current too: the code may update it in place
		auto chunks = std::make_tuple(node_chunk<false>(std::get<RI>(cr), 0)..., node_chunk<true>(std::get<WI>(cw), 0)...);
		// the rows of one container go with those of the others: the rule on MPI, where the rows are divided
		std::vector<size_t> rows;
		std::apply([&](auto &... chunk) { (rows.push_back(chunk.size_i()), ...); }, chunks);
		for (size_t extent : rows)
			if (extent != rows[0])
				SKEPU_ERROR("skepu::external_chunks: the containers must have the same number of rows");
		std::apply(op, chunks);
		complete_write(pack_indices<WI...>{}, cw);
	}

	template<typename OP, typename... ContW>
	void inline external_chunks(
		std::string label, OP &&op, std::tuple<label::write, ContW...> cw
		SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		std::tuple<label::read> no_reads{label::read{}};
		SKEPU_TRACE_START_EVENT(trace_handle);
		external_chunks_node(op, no_reads, cw, pack_indices<>{}, typename make_pack_indices<sizeof...(ContW) + 1, 1>::type{});
		SKEPU_TRACE_EXTERNAL(trace_handle, label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, tracing::get_all_addresses_tuple(cw), {});
	}

	template<typename... ContR, typename OP>
	void inline external_chunks(
		std::string label, std::tuple<label::read, ContR...> cr, OP &&op
		SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		std::tuple<label::write> no_writes{label::write{}};
		SKEPU_TRACE_START_EVENT(trace_handle);
		external_chunks_node(op, cr, no_writes, typename make_pack_indices<sizeof...(ContR) + 1, 1>::type{}, pack_indices<>{});
		SKEPU_TRACE_EXTERNAL(trace_handle, label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS, {}, tracing::get_all_addresses_tuple(cr));
	}

	template<typename... ContR, typename OP, typename... ContW>
	void inline external_chunks(
		std::string label, std::tuple<label::read, ContR...> cr, OP &&op, std::tuple<label::write, ContW...> cw
		SKEPU_EXTERNAL_SOURCE_LOCATION_PARAM)
	{
		SKEPU_TRACE_START_EVENT(trace_handle);
		external_chunks_node(op, cr, cw,
			typename make_pack_indices<sizeof...(ContR) + 1, 1>::type{}, typename make_pack_indices<sizeof...(ContW) + 1, 1>::type{});
		SKEPU_TRACE_EXTERNAL(trace_handle, label, SKEPU_EXTERNAL_SOURCE_LOCATION_ARGS,
			tracing::get_all_addresses_tuple(cw), tracing::get_all_addresses_tuple(cr));
	}
}

#endif // SKEPU_EXTERNAL_CHUNKS_HPP
