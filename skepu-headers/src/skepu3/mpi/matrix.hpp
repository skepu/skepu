#pragma once

#include <initializer_list>
#include <iostream>

#include "skepu3/mpi/container.hpp"

namespace skepu
{
	/*!
	 *  A matrix distributed over the processes of the program, by blocks of rows (see mpi::detail::Distributed). The
	 *  interface is that of the single-node matrix.
	 */
	template<typename T>
	class Matrix : public mpi::detail::Distributed<T, ::skepu_node::Matrix<T>>
	{
		using Core = mpi::detail::Distributed<T, ::skepu_node::Matrix<T>>;

	public:
		using typename Core::size_type;

		Matrix() = default;
		Matrix(std::string label) { this->setLabel(label); }

		Matrix(size_type rows, size_type cols) { this->init(rows, cols); }
		Matrix(size_type rows, size_type cols, std::string label) { this->setLabel(label); this->init(rows, cols); }
		// Legacy: use skepu::fill::value
		Matrix(size_type rows, size_type cols, const T &val) { this->init(rows, cols, val); }
		Matrix(size_type rows, size_type cols, std::string label, const T &val) { this->setLabel(label); this->init(rows, cols, val); }

		// A square matrix of the elements of the list, by rows (as in the single-node matrix). The same list on every process: the matrix is
		// replicated.
		Matrix(std::initializer_list<T> l)
		{
			size_type side = 0;
			while ((side + 1) * (side + 1) <= l.size())
				++side;
			if (side * side != l.size())
				SKEPU_ERROR("Matrix: the initializer list must have a square number of elements, not " << l.size());
			this->request_replicated();
			this->init(side, side);
			std::copy(l.begin() + this->held_offset(), l.begin() + this->held_offset() + this->held_size(), this->tile().getAddress());
			this->tile_written(); // the elements are not the value of the initialization
		}

		// The elements of the list, by rows: the size must be that of the matrix
		void operator=(std::initializer_list<T> l)
		{
			if (l.size() != this->size())
				SKEPU_ERROR("Matrix: Invalid initializer list size");
			std::copy(l.begin(), l.end(), this->write_access());
		}

		// The host data is the same on all processes. (The matrix does not take over the ownership of the data.)
		Matrix(T *const ptr, size_type rows, size_type cols, bool /*deallocEnabled*/ = true)
		{
			this->init(rows, cols);
			std::copy(ptr + this->held_offset(), ptr + this->held_offset() + this->held_size(), this->tile().getAddress());
			this->tile_written(); // the elements are not the value of the initialization
		}

		Matrix(const Matrix &) = default;
		Matrix(Matrix &&) noexcept = default;
		Matrix &operator=(const Matrix &) = default;
		Matrix &operator=(Matrix &&) noexcept = default;

		void swap(Matrix &other) noexcept { std::swap(*this, other); }

		void init(size_type rows, size_type cols) { this->init(rows, cols, T()); }

		void init(size_type rows, size_type cols, const T &val)
		{
			this->setup(rows, cols, {{rows, cols, 0, 0}});
			if (this->in_external_call())
				return this->init_in_external_call(val);
			if (this->held_size() > 0)
				this->tile().init(this->held_first_dimension(), cols, val);
			this->tile_ready();
			this->known_fill(val);
		}

	protected:
		void reshape_from_extents(const typename Core::Extents &e) override { this->init(e[0], e[1]); }
		void init_tile(size_type count) override { this->tile().init(count, this->unit_size(), T()); }
		const char *kind() const override { return "Matrix"; }

	public:
		size_type total_rows() const { return this->first_dimension(); }
		size_type total_cols() const { return this->unit_size(); }
		size_type size_i() const { return this->total_rows(); }
		size_type size_j() const { return this->total_cols(); }

		T &operator()(size_type row, size_type col) { return this->write_access()[row * this->total_cols() + col]; }
		const T &operator()(size_type row, size_type col) const { return this->read_access()[row * this->total_cols() + col]; }
		T &operator()(size_type index) { return this->write_access()[index]; }
		const T &operator()(size_type index) const { return this->read_access()[index]; }
		T &operator()(const Index2D index) { return (*this)(index.row, index.col); }
		T &operator[](size_type index) { return this->write_access()[index]; }
		const T &operator[](size_type index) const { return this->read_access()[index]; }

		void randomize(int = 0, int = RAND_MAX) { static_assert(sizeof(T) == 0, "Matrix::randomize is removed: use skepu::randomize::uniform (skepu-lib/randomize.hpp)"); }
		void randomizeReal(double = 0, double = 1) { static_assert(sizeof(T) == 0, "Matrix::randomizeReal is removed: use skepu::randomize::uniform (skepu-lib/randomize.hpp)"); }

		// The whole matrix, to be read, on every process (not a copy)
		::skepu_node::Matrix<T> replicated_view() const
		{
			return ::skepu_node::Matrix<T>(const_cast<T *>(this->replicated()), this->total_rows(), this->total_cols(), false);
		}

		friend std::ostream &operator<<(std::ostream &os, const Matrix &matrix)
		{
			const T *data = matrix.read_access();
			os << "Matrix[" << matrix.total_rows() << "×" << matrix.total_cols() << "]:\n";
			for (size_type i = 0; i < matrix.size(); i++)
			{
				os << data[i] << " ";
				if ((i + 1) % matrix.total_cols() == 0)
					os << "\n";
			}
			return os;
		}
	};

	template<typename T>
	struct is_distributed_matrix : std::false_type {};

	template<typename T>
	struct is_distributed_matrix<Matrix<T>> : std::true_type {};
}
