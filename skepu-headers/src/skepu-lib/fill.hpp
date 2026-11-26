#pragma once
#include <skepu>
#ifndef SKEPU_PRECOMPILED
[[maybe_unused]] static skepu::PrecompilerMarker startOfFillHPP;

#include <type_traits>

// skepu::fill: sets container elements with skeleton calls. A single stride and a range over a Matrix or Tensor follow memory order.

namespace skepu {

namespace fill {

	namespace detail
	{
		// the fillable containers
		template<typename C>
		struct shape {};

		template<typename T> struct shape<Vector<T>>  { using value_type = T; };
		template<typename T> struct shape<Matrix<T>>  { using value_type = T; };
		template<typename T> struct shape<Tensor3<T>> { using value_type = T; };
		template<typename T> struct shape<Tensor4<T>> { using value_type = T; };

		template<typename C>
		using value_of = typename shape<C>::value_type;

		// not deduced: the element type comes from the container
		template<typename T> struct same { using type = T; };
		template<typename T>
		using element = typename same<T>::type;

		template<typename T>
		using integers = std::enable_if_t<std::is_integral<T>::value, int>;

		template<typename T>
		using reals = std::enable_if_t<std::is_floating_point<T>::value, int>;

		template<typename... S>
		using numbers = std::enable_if_t<(std::is_arithmetic<S>::value && ...), int>;

		template<typename T>
		T fill_value_uf(T value)
		{
			return value;
		}

		template<typename T>
		T fill_strided_integer_uf(skepu::Index1D index, T start, T stride)
		{
			return start + (T)index.i * stride;
		}

		// Converted in 32-bit halves: Apple's OpenCL compiler fails on 64-bit integer to floating-point conversion
		template<typename T>
		T fill_strided_real_uf(skepu::Index1D index, T start, T stride)
		{
			T i = (T)(unsigned int)(index.i >> 32);
			i = i * (T)4294967296.0;
			i = i + (T)(unsigned int)index.i;
			return start + i * stride;
		}

		// assumes fewer than 2^32 elements per dimension

		template<typename T>
		T fill_strided2_uf(skepu::Index2D index, T start, T row_stride, T col_stride)
		{
			return start + (T)(unsigned int)index.row * row_stride + (T)(unsigned int)index.col * col_stride;
		}

		template<typename T>
		T fill_strided3_uf(skepu::Index3D index, T start, T stride_i, T stride_j, T stride_k)
		{
			return start + (T)(unsigned int)index.i * stride_i + (T)(unsigned int)index.j * stride_j + (T)(unsigned int)index.k * stride_k;
		}

		template<typename T>
		T fill_strided4_uf(skepu::Index4D index, T start, T stride_i, T stride_j, T stride_k, T stride_l)
		{
			return start + (T)(unsigned int)index.i * stride_i + (T)(unsigned int)index.j * stride_j + (T)(unsigned int)index.k * stride_k
				+ (T)(unsigned int)index.l * stride_l;
		}

		// two terms, to avoid overflow of the product
		template<typename T>
		T fill_range_integer_uf(skepu::Index1D index, T start, long width, long divisor)
		{
			long i = (long)index.i;
			long offset = width / divisor * i + width % divisor * i / divisor;
			return (T)((long)start + offset);
		}

		template<typename T>
		T fill_range2_integer_uf(skepu::Index2D index, T start, long width, long divisor, long cols)
		{
			long i = (long)index.row * cols + (long)index.col;
			long offset = width / divisor * i + width % divisor * i / divisor;
			return (T)((long)start + offset);
		}

		template<typename T>
		T fill_range3_integer_uf(skepu::Index3D index, T start, long width, long divisor, long size_j, long size_k)
		{
			long i = ((long)index.i * size_j + (long)index.j) * size_k + (long)index.k;
			long offset = width / divisor * i + width % divisor * i / divisor;
			return (T)((long)start + offset);
		}

		template<typename T>
		T fill_range4_integer_uf(skepu::Index4D index, T start, long width, long divisor, long size_j, long size_k, long size_l)
		{
			long i = (((long)index.i * size_j + (long)index.j) * size_k + (long)index.k) * size_l + (long)index.l;
			long offset = width / divisor * i + width % divisor * i / divisor;
			return (T)((long)start + offset);
		}

		// last: the index that gets end exactly in a closed range

		template<typename T>
		T fill_range_real_uf(skepu::Index1D index, T start, T end, T scale, long last)
		{
			long i = (long)index.i;
			T x = (T)(unsigned int)(i >> 32);
			x = x * (T)4294967296.0;
			x = x + (T)(unsigned int)i;
			T result = start + (end - start) * (x * scale);
			if (i == last)
				result = end;
			return result;
		}

		template<typename T>
		T fill_range2_real_uf(skepu::Index2D index, T start, T end, T scale, long last, long cols)
		{
			long i = (long)index.row * cols + (long)index.col;
			T x = (T)(unsigned int)(i >> 32);
			x = x * (T)4294967296.0;
			x = x + (T)(unsigned int)i;
			T result = start + (end - start) * (x * scale);
			if (i == last)
				result = end;
			return result;
		}

		template<typename T>
		T fill_range3_real_uf(skepu::Index3D index, T start, T end, T scale, long last, long size_j, long size_k)
		{
			long i = ((long)index.i * size_j + (long)index.j) * size_k + (long)index.k;
			T x = (T)(unsigned int)(i >> 32);
			x = x * (T)4294967296.0;
			x = x + (T)(unsigned int)i;
			T result = start + (end - start) * (x * scale);
			if (i == last)
				result = end;
			return result;
		}

		template<typename T>
		T fill_range4_real_uf(skepu::Index4D index, T start, T end, T scale, long last, long size_j, long size_k, long size_l)
		{
			long i = (((long)index.i * size_j + (long)index.j) * size_k + (long)index.k) * size_l + (long)index.l;
			T x = (T)(unsigned int)(i >> 32);
			x = x * (T)4294967296.0;
			x = x + (T)(unsigned int)i;
			T result = start + (end - start) * (x * scale);
			if (i == last)
				result = end;
			return result;
		}

		template<typename T>
		T fill_identity_uf(skepu::Index2D index, T value)
		{
			T result = 0;
			if (index.row == index.col)
				result = value;
			return result;
		}

		inline long range_divisor(size_t size, bool closed)
		{
			return !closed ? (long)size : size > 1 ? (long)size - 1 : 1;
		}

		inline long range_last(size_t size, bool closed)
		{
			return closed && size > 1 ? (long)size - 1 : (long)size;
		}
	}

	template<typename C>
	void value(C &container, detail::value_of<C> value SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.value");
		auto skel = skepu::Map<0>(detail::fill_value_uf<detail::value_of<C>>);
		skel.setLabel("fill::value");
		skel(container, value);
	}

	template<typename T, detail::integers<T> Enable = 0>
	void strided(Vector<T> &vector, detail::element<T> start, detail::element<T> stride SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.strided");
		auto skel = skepu::Map<0>(detail::fill_strided_integer_uf<T>);
		skel.setLabel("fill::strided");
		skel(vector, start, stride);
	}

	template<typename T, detail::reals<T> Enable = 0>
	void strided(Vector<T> &vector, detail::element<T> start, detail::element<T> stride SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.strided");
		auto skel = skepu::Map<0>(detail::fill_strided_real_uf<T>);
		skel.setLabel("fill::strided");
		skel(vector, start, stride);
	}

	template<typename T, detail::numbers<T> Enable = 0>
	void strided(Matrix<T> &matrix, detail::element<T> start, detail::element<T> stride SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.strided");
		auto skel = skepu::Map<0>(detail::fill_strided2_uf<T>);
		skel.setLabel("fill::strided");
		skel(matrix, start, (T)(stride * (T)matrix.size_j()), stride);
	}

	template<typename T, detail::numbers<T> Enable = 0>
	void strided(Tensor3<T> &tensor, detail::element<T> start, detail::element<T> stride SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.strided");
		const T stride_j = (T)(stride * (T)tensor.size_k());
		auto skel = skepu::Map<0>(detail::fill_strided3_uf<T>);
		skel.setLabel("fill::strided");
		skel(tensor, start, (T)(stride_j * (T)tensor.size_j()), stride_j, stride);
	}

	template<typename T, detail::numbers<T> Enable = 0>
	void strided(Tensor4<T> &tensor, detail::element<T> start, detail::element<T> stride SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.strided");
		const T stride_k = (T)(stride * (T)tensor.size_l());
		const T stride_j = (T)(stride_k * (T)tensor.size_k());
		auto skel = skepu::Map<0>(detail::fill_strided4_uf<T>);
		skel.setLabel("fill::strided");
		skel(tensor, start, (T)(stride_j * (T)tensor.size_j()), stride_j, stride_k, stride);
	}

	// The strides have separate types, so that a literal 0 does not match the call site parameters of the one-stride form

	template<typename T, typename S1, typename S2, detail::numbers<T, S1, S2> Enable = 0>
	void strided(Matrix<T> &matrix, detail::element<T> start, S1 row_stride, S2 col_stride SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.strided");
		auto skel = skepu::Map<0>(detail::fill_strided2_uf<T>);
		skel.setLabel("fill::strided");
		skel(matrix, start, (T)row_stride, (T)col_stride);
	}

	template<typename T, typename S1, typename S2, typename S3, detail::numbers<T, S1, S2, S3> Enable = 0>
	void strided(Tensor3<T> &tensor, detail::element<T> start, S1 stride_i, S2 stride_j, S3 stride_k SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.strided");
		auto skel = skepu::Map<0>(detail::fill_strided3_uf<T>);
		skel.setLabel("fill::strided");
		skel(tensor, start, (T)stride_i, (T)stride_j, (T)stride_k);
	}

	template<typename T, typename S1, typename S2, typename S3, typename S4, detail::numbers<T, S1, S2, S3, S4> Enable = 0>
	void strided(Tensor4<T> &tensor, detail::element<T> start, S1 stride_i, S2 stride_j, S3 stride_k, S4 stride_l SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.strided");
		auto skel = skepu::Map<0>(detail::fill_strided4_uf<T>);
		skel.setLabel("fill::strided");
		skel(tensor, start, (T)stride_i, (T)stride_j, (T)stride_k, (T)stride_l);
	}

	// closed: end is included. Integral elements are truncated towards start.

	template<typename T, detail::integers<T> Enable = 0>
	void range(Vector<T> &vector, detail::element<T> start, detail::element<T> end, bool closed = false SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.range");
		auto skel = skepu::Map<0>(detail::fill_range_integer_uf<T>);
		skel.setLabel("fill::range");
		skel(vector, start, (long)end - (long)start, detail::range_divisor(vector.size(), closed));
	}

	template<typename T, detail::reals<T> Enable = 0>
	void range(Vector<T> &vector, detail::element<T> start, detail::element<T> end, bool closed = false SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.range");
		auto skel = skepu::Map<0>(detail::fill_range_real_uf<T>);
		skel.setLabel("fill::range");
		skel(vector, start, end, (T)1 / (T)detail::range_divisor(vector.size(), closed), detail::range_last(vector.size(), closed));
	}

	template<typename T, detail::integers<T> Enable = 0>
	void range(Matrix<T> &matrix, detail::element<T> start, detail::element<T> end, bool closed = false SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.range");
		auto skel = skepu::Map<0>(detail::fill_range2_integer_uf<T>);
		skel.setLabel("fill::range");
		skel(matrix, start, (long)end - (long)start, detail::range_divisor(matrix.size(), closed), (long)matrix.size_j());
	}

	template<typename T, detail::reals<T> Enable = 0>
	void range(Matrix<T> &matrix, detail::element<T> start, detail::element<T> end, bool closed = false SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.range");
		auto skel = skepu::Map<0>(detail::fill_range2_real_uf<T>);
		skel.setLabel("fill::range");
		skel(matrix, start, end, (T)1 / (T)detail::range_divisor(matrix.size(), closed), detail::range_last(matrix.size(), closed), (long)matrix.size_j());
	}

	template<typename T, detail::integers<T> Enable = 0>
	void range(Tensor3<T> &tensor, detail::element<T> start, detail::element<T> end, bool closed = false SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.range");
		auto skel = skepu::Map<0>(detail::fill_range3_integer_uf<T>);
		skel.setLabel("fill::range");
		skel(tensor, start, (long)end - (long)start, detail::range_divisor(tensor.size(), closed), (long)tensor.size_j(), (long)tensor.size_k());
	}

	template<typename T, detail::reals<T> Enable = 0>
	void range(Tensor3<T> &tensor, detail::element<T> start, detail::element<T> end, bool closed = false SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.range");
		auto skel = skepu::Map<0>(detail::fill_range3_real_uf<T>);
		skel.setLabel("fill::range");
		skel(tensor, start, end, (T)1 / (T)detail::range_divisor(tensor.size(), closed), detail::range_last(tensor.size(), closed), (long)tensor.size_j(), (long)tensor.size_k());
	}

	template<typename T, detail::integers<T> Enable = 0>
	void range(Tensor4<T> &tensor, detail::element<T> start, detail::element<T> end, bool closed = false SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.range");
		auto skel = skepu::Map<0>(detail::fill_range4_integer_uf<T>);
		skel.setLabel("fill::range");
		skel(tensor, start, (long)end - (long)start, detail::range_divisor(tensor.size(), closed), (long)tensor.size_j(), (long)tensor.size_k(), (long)tensor.size_l());
	}

	template<typename T, detail::reals<T> Enable = 0>
	void range(Tensor4<T> &tensor, detail::element<T> start, detail::element<T> end, bool closed = false SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.range");
		auto skel = skepu::Map<0>(detail::fill_range4_real_uf<T>);
		skel.setLabel("fill::range");
		skel(tensor, start, end, (T)1 / (T)detail::range_divisor(tensor.size(), closed), detail::range_last(tensor.size(), closed), (long)tensor.size_j(), (long)tensor.size_k(), (long)tensor.size_l());
	}

	template<typename T, detail::numbers<T> Enable = 0>
	void identity(Matrix<T> &matrix, detail::element<T> value = 1 SKEPU_CALL_SITE_PARAM)
	{
		SKEPU_TRACE_API("fill.identity");
		auto skel = skepu::Map<0>(detail::fill_identity_uf<T>);
		skel.setLabel("fill::identity");
		skel(matrix, value);
	}

}}

[[maybe_unused]] static skepu::PrecompilerMarker endOfFillHPP;
#endif // SKEPU_PRECOMPILED
