#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <skepu-lib/randomize.hpp>
#include <test_helper_automatic_setup.hpp>

// ======== proxy_bounds ========
namespace proxy_bounds
{
// A slice, a MatRow or a MatCol of a Map is selected by the index of the output element: a container with too few slices, rows or columns is refused where the call is
// made (impl/proxy_bounds.hpp), not read outside its memory.

float row_pick(skepu::Index2D o, skepu::Slice1D<float> row) { return row(o.col); }
float with_row(float x, skepu::MatRow<float> r) { return x + r[0]; }
float with_col(float x, skepu::MatCol<float> c) { return x + c[0]; }

auto row_pick_map = skepu::Map<0>(row_pick);
auto with_row_map = skepu::Map<1>(with_row);
auto with_col_map = skepu::Map<1>(with_col);

TEST_CASE("proxy_bounds: Map refuses a slice argument that has fewer slices than the output has rows", "[skip-hybrid]")
{
	skepu::Matrix<float> out(4, 5), few(3, 5), enough(4, 5), more(6, 5);
	REQUIRE_THROWS_WITH(row_pick_map(out, few), Catch::Contains("a slice argument has 3 slices along its leading axes"));
	CHECK_NOTHROW(row_pick_map(out, enough));
	CHECK_NOTHROW(row_pick_map(out, more));
}

TEST_CASE("proxy_bounds: Map refuses a MatRow with fewer rows than the output has elements, and a MatCol with fewer columns", "[skip-hybrid]")
{
	skepu::Vector<float> in(6), out(6);
	skepu::Matrix<float> few_rows(4, 8), enough_rows(6, 2), few_cols(8, 4), enough_cols(2, 6);
	REQUIRE_THROWS_WITH(with_row_map(out, in, few_rows), Catch::Contains("a MatRow argument has 4 rows"));
	CHECK_NOTHROW(with_row_map(out, in, enough_rows));
	REQUIRE_THROWS_WITH(with_col_map(out, in, few_cols), Catch::Contains("a MatCol argument has 4 columns"));
	CHECK_NOTHROW(with_col_map(out, in, enough_cols));
}
}

// ======== variants ========
namespace variants
{

// ======== map_in_place ========

namespace map_in_place_part
{
int update_map(int value, int increment)
{
	return value + increment;
}

auto instance = skepu::Map<1>(update_map);

TEST_CASE("variants: map_in_place: Map in place")
{
	const size_t size{100};

	skepu::Vector<int> values(size), expected(size);
	for (size_t i = 0; i < size; ++i)
		expected(i) = values(i) = int(i % 10);

	instance(values, values, 1);

	values.flush();
	for (size_t i = 0; i < size; ++i)
		CHECK(values(i) == expected(i) + 1);
}
}

// ======== map_index ========

namespace map_index_part
{
int uf_1d_a(skepu::Index1D index)
{
	return index.i;
}

int uf_1d_b(skepu::Index1D index, int val)
{
	return index.i;
}

auto skel_1d_a = skepu::Map(uf_1d_a);
auto skel_1d_b = skepu::Map(uf_1d_b);
auto skel_1d_c = skepu::Map<0>(uf_1d_b);

TEST_CASE("variants: map_index: Map, indexed 1D")
{
	constexpr size_t size{1000};
	
	skepu::Vector<int> v(size), ra(size), rb(size);
	
	skel_1d_a(ra);
  skepu::external(skepu::read(ra), [&]
	{
		for (size_t i = 0; i < size; ++i)
			CHECK(ra(i) == int(i));
	});
	
	skel_1d_b(rb, v);
	skepu::external(skepu::read(rb), [&]
	{
		for (size_t i = 0; i < size; ++i)
			CHECK(rb(i) == int(i));
	});
	
	skel_1d_c(rb, 590); // just check that it runs correctly
}

int uf_2d_a(skepu::Index2D index)
{
	return index.row + index.col;
}

int uf_2d_b(skepu::Index2D index, int val)
{
	return index.row + index.col;
}

auto skel_2d_a = skepu::Map(uf_2d_a);
auto skel_2d_b = skepu::Map(uf_2d_b);
auto skel_2d_c = skepu::Map<0>(uf_2d_b);

TEST_CASE("variants: map_index: Map, indexed 2D")
{
	constexpr size_t size_i{99}, size_j{78};
	
	skepu::Matrix<int> m(size_i, size_j), ra(size_i, size_j), rb(size_i, size_j);
	
	skel_2d_a(ra);
  skepu::external(skepu::read(ra), [&]
	{
		for (size_t i = 0; i < size_i; ++i)
			for (size_t j = 0; j < size_j; ++j)
				CHECK(ra(i, j) == int(i + j));
	});
	
	skel_2d_b(rb, m);
	skepu::external(skepu::read(rb), [&]
	{
		for (size_t i = 0; i < size_i; ++i)
			for (size_t j = 0; j < size_j; ++j)
				CHECK(rb(i, j) == int(i + j));
	});
	
	skel_2d_c(rb, 590); // just check that it runs correctly
}

int uf_3d_a(skepu::Index3D index)
{
	return index.i + index.j + index.k;
}

int uf_3d_b(skepu::Index3D index, int val)
{
	return index.i + index.j + index.k;
}

auto skel_3d_a = skepu::Map(uf_3d_a);
auto skel_3d_b = skepu::Map(uf_3d_b);
auto skel_3d_c = skepu::Map<0>(uf_3d_b);

TEST_CASE("variants: map_index: Map, indexed 3D")
{
	constexpr size_t size_i{13}, size_j{7}, size_k{23};
	
	skepu::Tensor3<int> t3(size_i, size_j, size_k), ra(size_i, size_j, size_k), rb(size_i, size_j, size_k);
	
	skel_3d_a(ra);
  skepu::external(skepu::read(ra), [&]
	{
		for (size_t i = 0; i < size_i; ++i)
			for (size_t j = 0; j < size_j; ++j)
				for (size_t k = 0; k < size_k; ++k)
					CHECK(ra(i, j, k) == int(i + j + k));
	});
	
	skel_3d_b(rb, t3);
	skepu::external(skepu::read(rb), [&]
	{
		for (size_t i = 0; i < size_i; ++i)
			for (size_t j = 0; j < size_j; ++j)
				for (size_t k = 0; k < size_k; ++k)
					CHECK(rb(i, j, k) == int(i + j + k));
	});
	
	skel_3d_c(rb, 590); // just check that it runs correctly
}

int uf_4d_a(skepu::Index4D index)
{
	return index.i + index.j + index.k + index.l;
}

int uf_4d_b(skepu::Index4D index, int val)
{
	return index.i + index.j + index.k + index.l;
}

auto skel_4d_a = skepu::Map(uf_4d_a);
auto skel_4d_b = skepu::Map(uf_4d_b);
auto skel_4d_c = skepu::Map<0>(uf_4d_b);

TEST_CASE("variants: map_index: Map, indexed 4D")
{
	constexpr size_t size_i{3}, size_j{7}, size_k{5}, size_l{13};
	
	skepu::Tensor4<int> t4(size_i, size_j, size_k, size_l), ra(size_i, size_j, size_k, size_l), rb(size_i, size_j, size_k, size_l);
	
	skel_4d_a(ra);
  skepu::external(skepu::read(ra), [&]
	{
		for (size_t i = 0; i < size_i; ++i)
			for (size_t j = 0; j < size_j; ++j)
				for (size_t k = 0; k < size_k; ++k)
					for (size_t l = 0; l < size_l; ++l)
						CHECK(ra(i, j, k, l) == int(i + j + k + l));
	});
	
	skel_4d_b(rb, t4);
	skepu::external(skepu::read(rb), [&]
	{
		for (size_t i = 0; i < size_i; ++i)
			for (size_t j = 0; j < size_j; ++j)
				for (size_t k = 0; k < size_k; ++k)
					for (size_t l = 0; l < size_l; ++l)
						CHECK(rb(i, j, k, l) == int(i + j + k + l));
	});
	
	skel_4d_c(rb, 590); // just check that it runs correctly
}
}

// ======== map_tuple ========

namespace map_tuple_part
{
skepu::multiple<int, float>
test1_f(skepu::Index1D index, int a, int b, skepu::Vec<float> c, int d)
{
	return skepu::ret(a * b, (float)a / b);
}

skepu::multiple<int, float>
test2_f(skepu::Index1D index, skepu::Vec<float> c)
{
	return skepu::ret(c[1], c[1] + 0.5);
}

int test_single_f(int a, int b, skepu::Vec<float> c, int d)
{
	return a * b * 10;
}

template<typename T>
T test_row_1_f(const skepu::MatRow<T> mr, const skepu::Vec<T> v)
{
	T res = 0;
	for (size_t i = 0; i < v.size; ++i)
		res += mr.data[i] * v.data[i];
	return res;
}

template<typename T>
T test_row_2_f(skepu::Index1D row, T a, T b, const skepu::MatRow<T> mr, const skepu::Mat<T> m, const skepu::Vec<T> v, T c)
{
	T res = a + b + c;
	for (size_t i = 0; i < v.size; ++i)
		res += mr.data[i] * v.data[i];
	return res;
}

auto test1 = skepu::Map(test1_f);
auto test2 = skepu::Map(test2_f);
auto test_row_1 = skepu::Map(test_row_1_f<int>);
auto test_single = skepu::Map(test_single_f);
auto test_row_2 = skepu::Map(test_row_2_f<int>);

TEST_CASE("variants: map_tuple: Map with variadic return")
{
	constexpr size_t size{100};
	
	skepu::Vector<int> v1(size), v2(size), r1(size);
	skepu::Vector<float> r2(size);
	skepu::Vector<float> e = {2, 7};

	v1.flush();
	v2.flush();
	for (size_t i = 0; i < size; ++i)
	{
		v1(i) = i;
		v2(i) = 5;
	}

	test1(r1, r2, v1, v2, e, 10);
	r1.flush();
	r2.flush();
	for (size_t i = 0; i < size; ++i)
	{
		CHECK(r1(i) == int(i) * 5);
		CHECK(r2(i) == float(i) / 5);
	}

	test2(r1, r2, e);
	r1.flush();
	r2.flush();
	for (size_t i = 0; i < size; ++i)
	{
		CHECK(r1(i) == 7);
		CHECK(r2(i) == 7.5f);
	}

	test_single(r1, v1, v2, e, 10);
	r1.flush();
	for (size_t i = 0; i < size; ++i)
		CHECK(r1(i) == int(i) * 50);

	skepu::Matrix<int> m(size, size, 1);

	test_row_1(r1, m, v1);
	r1.flush();
	for (size_t i = 0; i < size; ++i)
		CHECK(r1(i) == 4950);

	test_row_2(r1, v1, v2, m, m, v1, 1);
	r1.flush();
	for (size_t i = 0; i < size; ++i)
		CHECK(r1(i) == int(i) + 5 + 1 + 4950);
}

}

// ======== mvmult ========

namespace mvmult_part
{
template<typename T>
T arr(skepu::Index1D row, const skepu::Mat<T> m, const skepu::Vec<T> v)
{
	T res = 0;
	for (size_t i = 0; i < v.size; ++i)
		res += m.data[row.i * m.cols + i] * v.data[i];
	return res;
}

// A helper function to calculate dense matrix-vector product. Used to verify that the SkePU output is correct.
template<typename T>
void directMV(skepu::Vector<T> &v, skepu::Matrix<T> &m, skepu::Vector<T> &res)
{
	int rows = m.size_i();
	int cols = m.size_j();

	for (int r = 0; r < rows; ++r)
	{
		T sum = T();
		for (int i = 0; i < cols; ++i)
		{
			sum += m(r,i) * v(i);
		}
		res(r) = sum;
	}
}

// TODO: Move global to within the test case when code gen bug is fixed
auto mvprod = skepu::Map<0>(arr<float>);
TEST_CASE("variants: mvmult: Matrix vector multiplication")
{
	size_t constexpr N{1000};

	skepu::Matrix<float> m(N,N);
	skepu::Vector<float> v(N), res(N), expected(N);

	skepu::randomize::uniform(m, 0.f, 1.f);
	skepu::randomize::uniform(v, 0.f, 1.f);
	m.flush();   // directMV reads the elements on the host
	v.flush();

	directMV(v, m, expected);
	REQUIRE_NOTHROW(mvprod(res, m, v));

	skepu::external(skepu::read(res, expected), [&]{
		for(size_t i = 0; i < N; ++i)
			REQUIRE(res(i) == Approx(expected(i)).epsilon(1E-3));
	});
}
}
}

// ======== stride ========
namespace stride
{
int add(int a, int b)
{
	return a + b;
}

skepu::multiple<int, int> multi(int a, int b)
{
	return skepu::ret(a + b, a - b);
}

auto addr = skepu::Map(add);
auto addrsum = skepu::MapReduce(add, add);
auto multiple = skepu::Map(multi);

TEST_CASE("stride: Map with stride access", "[skip-hybrid]")
{
	constexpr size_t N{8};
	skepu::Vector<int> v1(N*4), v2(N*3), r(N*2, -1), r2(N, -1);
	skepu::Vector<int> rb = r, rc = r;
	skepu::external([&]
	{ 
		for (size_t i = 0; i < v1.size(); ++i) v1(i) = i * 100;
		for (size_t i = 0; i < v2.size(); ++i) v2(i) = i;
	}, skepu::write(v1, v2));
	
	addr.setStride(2, 4, 3);
	addr(r, v1, v2);
	
	
	r.flush();
	for (size_t i = 0; i < N; ++i)
		CHECK(r(i*2) == int(i*4*100 + i*3));
	
	
	addrsum.setStride(4, 3);
	int res = addrsum(v1, v2);
	
	
	int expected = 0;
	for (size_t i = 0; i < N; ++i)
		expected += (i*4*100 + i*3);
	CHECK(expected == res);
	
	
	multiple.setStride(2, 1, 4, 3);
	multiple(rb, r2, v1, v2);
	
	
	rb.flush();
	r2.flush();
	for (size_t i = 0; i < N; ++i)
	{
		CHECK(rb(i*2) == int(i*4*100 + i*3));
		CHECK(r2(i) == int(i*4*100 - i*3));
	}
	
	
	addr.setStride(2, -4, -3);
	addr(rc, v1, v2);
	
	
	rc.flush();
	for (size_t i = 0; i < N; ++i)
		CHECK(rc(i*2) == int((N-i-1)*4*100 + (N-i-1)*3));
	
}

TEST_CASE("stride: Preserve non-accessed data in output containers", "[skip-hybrid]")
{
	constexpr size_t N{8};
	skepu::Vector<int> v1(N*4), v2(N*3), r(N*2, -1);
	skepu::external([&]
	{ 
		for (size_t i = 0; i < r.size(); ++i) r(i) = i*7+3;
	}, skepu::write(r));
	
	addr.setStride(2, 4, 3);
	addr(r, v1, v2);
	
	r.flush();
	for (size_t i = 0; i < N; ++i)
		CHECK(r(i*2+1) == int((i*2+1)*7+3));
}
}

// ======== stride_index ========
namespace stride_index
{
// The index of an element of a strided Map is its number in the strided sequence, on all
// backends (not its position in the vector).
int index_f(skepu::Index1D index, int x)
{
	return index.i * 10 + x;
}

auto strided_index = skepu::Map<1>(index_f);

TEST_CASE("stride_index: Index of a strided Map", "[skip-hybrid]")
{
	const size_t n{7};
	for (int stride : {1, 2, 3})
	{
		skepu::Vector<int> in(n * stride), out(n * stride);
		for (size_t i = 0; i < n * stride; ++i)
		{
			in[i] = 1;
			out[i] = -1;
		}
		strided_index.setStride(stride, stride);
		strided_index(out, in);
		out.updateHost();
		for (size_t i = 0; i < n * stride; ++i)
			REQUIRE(out(i) == ((i % stride == 0) ? (int)(i / stride) * 10 + 1 : -1));
	}
}
}

// ======== slices ========
namespace slices
{
// Slice proxies in Map: the slice of an argument is selected by the first components of the index of the output element: one for a slice along one leading axis,
// two for two, three for three. The argument is not gathered whole by the function (a parallel backend gives each element only its slice).

// the dense layer: the sample is a slice (its leading axis is selected by the batch index of the output)
float dense(skepu::Index4D o, skepu::Slice3D<float> in, skepu::Vec<float> bias, skepu::Mat<float> weights)
{
	float res = bias(o.l);
	for (size_t f = 0; f < weights.rows; ++f)
		res += weights(f, o.l) * in(0, 0, f);
	return res;
}

// a per-sample result in a vector: the output has one axis, the slice consumes one
float sample_max(skepu::Slice3D<float> y)
{
	float m = y(0, 0, 0);
	for (size_t l = 1; l < y.size_k; ++l)
		m = y(0, 0, l) > m ? y(0, 0, l) : m;
	return m;
}

// slices of different element types and shapes, selected by the same sample
float pick(skepu::Index4D o, skepu::Slice3D<float> values, skepu::Slice3D<char> flags)
{
	return flags(o.j % flags.size_i, o.k % flags.size_j, o.l) ? values(o.j % values.size_i, o.k % values.size_j, o.l) : -1.f;
}

// the slice consumes three axes: selected by the first three components of the index
float channel(skepu::Index4D o, skepu::Slice1D<float> pixel) { return pixel(o.l) * 2; }

// a permutation of the axes inside the sample
float chw_to_hwc(skepu::Index4D o, skepu::Slice3D<float> src) { return src(o.l, o.j, o.k); }

// a row of a matrix, selected by the row of the output
float row_scale(skepu::Index2D o, skepu::Slice1D<float> row, float s) { return row(o.col) * s; }

// skeleton instances are named and global: the precompiler does not take an anonymous instance
// elementwise, without an index: the slice of each element is the one at the element's leading axis
float minus_sample_max(float x, skepu::Slice3D<float> m) { return x - m(0, 0, 0); }
auto minus_map = skepu::Map<1>(minus_sample_max);
auto dense_map = skepu::Map<0>(dense);
auto sample_max_map = skepu::Map<0>(sample_max);
auto pick_map = skepu::Map<0>(pick);
auto channel_map = skepu::Map<0>(channel);
auto chw_map = skepu::Map<0>(chw_to_hwc);
auto row_scale_map = skepu::Map<0>(row_scale);

template<typename C>
static void fill(C &c, int seed)
{
	for (size_t i = 0; i < c.size(); ++i)
		c.getAddress()[i] = (float)((long long)((i * 5 + seed * 3) % 13) - 6);
}

TEST_CASE("slices: Map with a slice of a tensor", "[skip-hybrid]")
{
	const size_t B = 5, F = 4, O = 3;
	skepu::Tensor4<float> x(B, 1, 1, F), out(B, 1, 1, O);
	skepu::Matrix<float> w(F, O);
	skepu::Vector<float> bias(O);
	fill(x, 1);
	fill(w, 2);
	fill(bias, 3);
	dense_map(out, x, bias, w);
	out.flush();
	for (size_t b = 0; b < B; ++b)
		for (size_t o = 0; o < O; ++o)
		{
			float expected = bias(o);
			for (size_t f = 0; f < F; ++f)
				expected += w(f, o) * x(b, 0, 0, f);
			CHECK(out(b, 0, 0, o) == expected);
		}
}

TEST_CASE("slices: Map with a slice into a vector", "[skip-hybrid]")
{
	skepu::Tensor4<float> y(6, 1, 1, 4);
	fill(y, 4);
	skepu::Vector<float> m(6);
	sample_max_map(m, y);
	m.flush();
	for (size_t b = 0; b < 6; ++b)
	{
		float expected = y(b, 0, 0, 0);
		for (size_t l = 1; l < 4; ++l)
			expected = std::max(expected, y(b, 0, 0, l));
		CHECK(m(b) == expected);
	}
}

TEST_CASE("slices: Map with slices of different types and shapes", "[skip-hybrid]")
{
	skepu::Tensor4<float> values(4, 2, 2, 3), out(4, 3, 3, 3);
	skepu::Tensor4<char> flags(4, 3, 2, 3);
	fill(values, 5);
	for (size_t i = 0; i < flags.size(); ++i)
		flags.getAddress()[i] = (char)(i % 3 != 0);
	pick_map(out, values, flags);
	out.flush();
	for (size_t b = 0; b < 4; ++b)
		for (size_t j = 0; j < 3; ++j)
			for (size_t k = 0; k < 3; ++k)
				for (size_t l = 0; l < 3; ++l)
				{
					bool on = flags(b, j % 3, k % 2, l);
					CHECK(out(b, j, k, l) == (on ? values(b, j % 2, k % 2, l) : -1.f));
				}
}

TEST_CASE("slices: Map with a slice that consumes three axes, and a permutation inside the sample", "[skip-hybrid]")
{
	skepu::Tensor4<float> image(3, 2, 2, 4), out(3, 2, 2, 4), chw(3, 4, 2, 2), hwc(3, 2, 2, 4);
	fill(image, 6);
	fill(chw, 7);
	channel_map(out, image);
	out.flush();
	chw_map(hwc, chw);
	hwc.flush();
	for (size_t n = 0; n < 3; ++n)
		for (size_t j = 0; j < 2; ++j)
			for (size_t k = 0; k < 2; ++k)
				for (size_t l = 0; l < 4; ++l)
				{
					CHECK(out(n, j, k, l) == image(n, j, k, l) * 2);
					CHECK(hwc(n, j, k, l) == chw(n, l, j, k));
				}
}

TEST_CASE("slices: Map with a row of a matrix as a slice", "[skip-hybrid]")
{
	skepu::Matrix<float> a(4, 5), out(4, 5);
	fill(a, 8);
	row_scale_map(out, a, 3.f);
	out.flush();
	for (size_t i = 0; i < 4; ++i)
		for (size_t j = 0; j < 5; ++j)
			CHECK(out(i, j) == a(i, j) * 3.f);
}

TEST_CASE("slices: Map over the elements with a slice of each sample, without an index", "[skip-hybrid]")
{
	const size_t B = 5, O = 7;
	skepu::Tensor4<float> scores(B, 1, 1, O), out(B, 1, 1, O), maxes(B, 1, 1, 1);
	fill(scores, 9);
	fill(maxes, 10);
	minus_map(out, scores, maxes);
	out.flush();
	for (size_t b = 0; b < B; ++b)
		for (size_t o = 0; o < O; ++o)
			CHECK(out(b, 0, 0, o) == scores(b, 0, 0, o) - maxes(b, 0, 0, 0));
}
}

// ======== arguments ========
namespace arguments
{
// Uniform arguments of other types than the parameters, four element-wise arguments, and an index that is the position in the container on a range

float axpb(float x, float a, float b) { return a * x + b; }
int scale_shift(int x, int s, unsigned m) { return (int)((unsigned)(x * s) % m); }
float four(float a, float b, float c, float d) { return a + 2 * b + 3 * c + 4 * d; }
float generate(skepu::Index1D index) { return index.i * 0.5f; }

auto m_axpb = skepu::Map<1>(axpb);
auto m_scale_shift = skepu::Map<1>(scale_shift);
auto m_four = skepu::Map<4>(four);
auto m_generate = skepu::Map<0>(generate);

TEST_CASE("arguments: Uniform arguments are converted to the types of the parameters")
{
	const size_t n = 5000;
	skepu::Vector<float> x(n), y(n);
	for (size_t i = 0; i < n; ++i)
		x(i) = (float)((i * 37) % 101) / 10.0f;

	m_axpb(y, x, 2.5f, -1.0f);
	y.updateHost();
	CHECK(y(1) == 2.5f * x(1) - 1.0f);

	// an int and a double for the float parameters, the result in the argument
	int factor = 3;
	m_axpb(x, x, factor, 0.5);
	x.updateHost();
	CHECK(x(1) == 3 * (float)((1 * 37) % 101) / 10.0f + 0.5f);

	skepu::Vector<int> a(n), b(n);
	for (size_t i = 0; i < n; ++i)
		a(i) = (int)(i % 13);
	m_scale_shift(b, a, 7, 11u);
	b.updateHost();
	bool ok = true;
	for (size_t i = 0; i < n; ++i)
		ok &= b(i) == (int)((unsigned)(a(i) * 7) % 11u);
	CHECK(ok);
}

TEST_CASE("arguments: Four element-wise arguments, and the index of a part of a vector")
{
	const size_t n = 4096 + 5;
	skepu::Vector<float> a(n), b(n), c(n), d(n), out(n);
	for (size_t i = 0; i < n; ++i)
	{
		a(i) = (float)(i % 7);
		b(i) = (float)(i % 5);
		c(i) = 0.5f * (float)(i % 3);
		d(i) = 0.25f * (float)(i % 11);
	}
	m_four(out, a, b, c, d);
	out.updateHost();
	bool ok = true;
	for (size_t i = 0; i < n; ++i)
		ok &= out(i) == a(i) + 2 * b(i) + 3 * c(i) + 4 * d(i);
	CHECK(ok);

	skepu::Vector<float> part(n, -1.0f);
	m_generate(part.begin() + 100, part.begin() + 200);
	part.updateHost();
	CHECK((part(99) == -1.0f && part(100) == 50.0f && part(101) == 50.5f && part(199) == 99.5f && part(200) == -1.0f));
}
}
