#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <math.h>
#include <test_helper_automatic_setup.hpp>

// ======== basic ========
namespace basic
{
int test1(skepu::Index1D in, int a)
{
	return a * 2 + in.i;
}

int test2(skepu::Index2D in, int a)
{
	return a * 2 + in.row + in.col;
}

int test3(skepu::Index3D in, int a)
{
	return a * 2 + in.k;
}

int test4(skepu::Index4D in, int a)
{
	return a * 2 + in.l;
}

int test1_ver2(skepu::Index1D in, int a)
{
	return a * 2 + in.i;
}

int test2_ver2(skepu::Index2D in, int a)
{
	return a * 2 + in.row + in.col;
}

int test3_ver2(skepu::Index3D in, int a)
{
	return a * 2 + in.k;
}

int test4_ver2(skepu::Index4D in, int a)
{
	return a * 2 + in.l;
}

int redfn(int lhs, int rhs)
{
	return lhs + rhs;
}

auto mapred1 = skepu::MapReduce(test1, redfn);
auto mapred2 = skepu::MapReduce(test2, redfn);
auto mapred3 = skepu::MapReduce(test3, redfn);
auto mapred4 = skepu::MapReduce(test4, redfn);

auto mapred0_1 = skepu::MapReduce<0>(test1_ver2, redfn);
auto mapred0_2 = skepu::MapReduce<0>(test2_ver2, redfn);
auto mapred0_3 = skepu::MapReduce<0>(test3_ver2, redfn);
auto mapred0_4 = skepu::MapReduce<0>(test4_ver2, redfn);

TEST_CASE("basic: MapReduce fundamentals")
{
	const size_t size{20};
	
	skepu::Vector<int> vec(size);
	skepu::Matrix<int> mat(size, size+1);
	skepu::Tensor3<int> ten3(size, size+1, size+2);
	skepu::Tensor4<int> ten4(size, size+1, size+2, size+3);
	
	for (size_t i = 0; i < vec.size(); ++i)
		vec(i) = i;
	
	for (size_t i = 0; i < mat.total_rows(); ++i)
		for (size_t j = 0; j < mat.total_cols(); ++j)
			mat(i, j) = i * mat.total_cols() + j;
	
	for (size_t i = 0; i < ten3.size_i(); ++i)
		for (size_t j = 0; j < ten3.size_j(); ++j)
			for (size_t k = 0; k < ten3.size_k(); ++k)
				ten3(i, j, k) = i * size*size + j * size + k;
	
	for (size_t i = 0; i < ten4.size_i(); ++i)
		for (size_t j = 0; j < ten4.size_j(); ++j)
			for (size_t k = 0; k < ten4.size_k(); ++k)
				for (size_t l = 0; l < ten4.size_l(); ++l)
					ten4(i, j, k, l) = i * size*size*size + j * size*size + k * size + l;
	
	
	// Test MapReduce: the sums are made on the host (modulo 2^32: the 4D sum does not fit an int)
	
	unsigned long long expected1{0}, expected2{0}, expected3{0}, expected4{0};
	
	for (size_t i = 0; i < vec.size(); ++i)
		expected1 += 2ull * vec(i) + i;
	
	for (size_t i = 0; i < mat.total_rows(); ++i)
		for (size_t j = 0; j < mat.total_cols(); ++j)
			expected2 += 2ull * mat(i, j) + i + j;
	
	for (size_t i = 0; i < ten3.size_i(); ++i)
		for (size_t j = 0; j < ten3.size_j(); ++j)
			for (size_t k = 0; k < ten3.size_k(); ++k)
				expected3 += 2ull * ten3(i, j, k) + k;
	
	for (size_t i = 0; i < ten4.size_i(); ++i)
		for (size_t j = 0; j < ten4.size_j(); ++j)
			for (size_t k = 0; k < ten4.size_k(); ++k)
				for (size_t l = 0; l < ten4.size_l(); ++l)
					expected4 += 2ull * ten4(i, j, k, l) + l;
	
	int res1 = mapred1(vec);
	int res2 = mapred2(mat);
	int res3 = mapred3(ten3);
	int res4 = mapred4(ten4);
	
	CHECK(res1 == (int)(uint32_t)expected1);
	CHECK(res2 == (int)(uint32_t)expected2);
	CHECK(res3 == (int)(uint32_t)expected3);
	CHECK(res4 == (int)(uint32_t)expected4);
	
	// MapReduce over an index space: the elements are made from the indices and a uniform argument
	
	mapred0_1.setDefaultSize(2);
	mapred0_2.setDefaultSize(2, 4);
	mapred0_3.setDefaultSize(2, 4, 6);
	mapred0_4.setDefaultSize(2, 4, 6, 8);
	
	res1 = mapred0_1(1);
	res2 = mapred0_2(1);
	res3 = mapred0_3(1);
	res4 = mapred0_4(1);
	
	int index1{0}, index2{0}, index3{0}, index4{0};
	for (int i = 0; i < 2; ++i)
		index1 += 2 + i;
	for (int i = 0; i < 2; ++i)
		for (int j = 0; j < 4; ++j)
			index2 += 2 + i + j;
	for (int i = 0; i < 2; ++i)
		for (int j = 0; j < 4; ++j)
			for (int k = 0; k < 6; ++k)
				index3 += 2 + k;
	for (int i = 0; i < 2; ++i)
		for (int j = 0; j < 4; ++j)
			for (int k = 0; k < 6; ++k)
				for (int l = 0; l < 8; ++l)
					index4 += 2 + l;
	
	CHECK(res1 == index1);
	CHECK(res2 == index2);
	CHECK(res3 == index3);
	CHECK(res4 == index4);
}
}

// ======== multiple ========
namespace multiple
{
// each returned value is reduced separately; the result is a tuple. The reduction starts from 0.

skepu::multiple<float, int> value_and_double(float a)
{
	return skepu::ret(a, (int)a * 2);
}

skepu::multiple<float, float, float> three_values(float a, float scale)
{
	return skepu::ret(a, a * scale, a * a);
}

float plus(float a, float b) { return a + b; }
float larger(float a, float b) { return a > b ? a : b; }

auto largest = skepu::MapReduce<1>(value_and_double, larger);
auto sums = skepu::MapReduce<1>(three_values, plus);

TEST_CASE("multiple: MapReduce with several values, several blocks")
{
	const size_t n = 100000;
	skepu::Vector<float> v(n);
	for (size_t i = 0; i < n; ++i)
		v(i) = static_cast<float>(i % 10);

	auto result = largest(v);
	CHECK(static_cast<float>(std::get<0>(result)) == 9.f);
	CHECK(static_cast<int>(std::get<1>(result)) == 18);

	auto s = sums(v, 2.f);
	CHECK(static_cast<float>(std::get<0>(s)) == 450000.f);
	CHECK(static_cast<float>(std::get<1>(s)) == 900000.f);
	CHECK(static_cast<float>(std::get<2>(s)) == 2850000.f);
}

TEST_CASE("multiple: MapReduce with several values, fewer elements than threads")
{
	skepu::Vector<float> v(5);
	for (size_t i = 0; i < 5; ++i)
		v(i) = static_cast<float>(i + 1);

	auto result = largest(v);
	CHECK(static_cast<float>(std::get<0>(result)) == 5.f);
	CHECK(static_cast<int>(std::get<1>(result)) == 10);
}

TEST_CASE("multiple: MapReduce with several values, results below the start value of the threads without elements")
{
	// threads that have no element must not take part: the largest value is negative, as is the start value of the reduction
	skepu::Vector<float> v(77);
	for (size_t i = 0; i < 77; ++i)
		v(i) = -static_cast<float>(i % 10 + 1);

	largest.setStartValue(skepu::multiple<float, int>(-1000.f, -1000));
	auto result = largest(v);
	CHECK(static_cast<float>(std::get<0>(result)) == -1.f);
	CHECK(static_cast<int>(std::get<1>(result)) == -2);
}
}

// ======== proxy_bounds ========
namespace proxy_bounds
{
// A MatRow of a MapReduce is selected by the element of the reduction: a matrix with fewer rows than the reduction has elements is refused where the call is made
// (impl/proxy_bounds.hpp), not read outside its memory.

float weighted(float a, skepu::MatRow<float> r) { return a * r[0]; }
float add(float a, float b) { return a + b; }

float at(skepu::Index2D i, skepu::MatRow<float> r) { return r[i.col]; }

auto weighted_sum = skepu::MapReduce<1>(weighted, add);
auto indexed_sum = skepu::MapReduce<0>(at, add);

TEST_CASE("proxy_bounds: MapReduce refuses a MatRow with fewer rows than the reduction has elements", "[skip-hybrid]")
{
	skepu::Vector<float> in(6);
	skepu::Matrix<float> few(4, 3), enough(6, 3), more(9, 3);
	for (size_t i = 0; i < in.size(); ++i) in(i) = 1;
	REQUIRE_THROWS_WITH(weighted_sum(in, few), Catch::Contains("a MatRow argument has 4 rows"));
	CHECK_NOTHROW(weighted_sum(in, enough));
	CHECK_NOTHROW(weighted_sum(in, more));
}

TEST_CASE("proxy_bounds: MapReduce without element-wise containers selects a MatRow by the row of a two-dimensional index", "[skip-hybrid]")
{
	skepu::Matrix<float> few(5, 4, 1), enough(6, 4, 1);
	indexed_sum.setDefaultSize(6, 4);
	REQUIRE_THROWS_WITH(indexed_sum(few), Catch::Contains("a MatRow argument has 5 rows"));
	CHECK((float)indexed_sum(enough) == 24.f);
}
}

// ======== slices ========
namespace slices
{
// Slice proxies in MapReduce: the reduction over the slices of the slice arguments, into containers (a partial reduction) or into one value. The leading axes of the
// containers are the reduction axes; the function is called once for each (element of the output, slice) and the results are combined in the order of the slices.

float plus(float a, float b) { return a + b; }
float plus_converting(float a, float b) { return a + b; }
int element_of_ints(skepu::Index1D o, skepu::Slice1D<int> row) { return row(o.i); }
bool positive(skepu::Index1D o, skepu::Slice1D<int> row) { return row(o.i) > 0; }
bool either(bool a, bool b) { return a || b; }
int plus_int(int a, int b) { return a + b; }

// the dense layer's weight gradient and bias gradient: x^T g / B and the mean of g
float dw(skepu::Index2D o, skepu::Slice3D<float> x, skepu::Slice3D<float> g, float inv_b) { return inv_b * x(0, 0, o.row) * g(0, 0, o.col); }
float db(skepu::Index1D o, skepu::Slice3D<float> g, float inv_b) { return inv_b * g(0, 0, o.i); }

// the same reduction over only the first axis, with the loop over the others inside
float channel_sum_loop(skepu::Index1D c, skepu::Slice3D<float> image)
{
	float sum = 0;
	for (size_t j = 0; j < image.size_i; ++j)
		for (size_t k = 0; k < image.size_j; ++k)
			sum += image(j, k, c.i);
	return sum;
}

// a matrix of samples: the row is a Slice1D; and a Tensor3 of samples: a matrix is a Slice2D
float row_dot(skepu::Index1D o, skepu::Slice1D<float> a, skepu::Slice1D<float> b) { return a(o.i) * b(o.i); }
float matrix_trace_part(skepu::Index1D, skepu::Slice2D<float> m) { return m(0, 0) + m(m.size_i - 1, m.size_j - 1); }

// scalar results: no output container in the call
float dot(skepu::Slice1D<float> a, skepu::Slice1D<float> b)
{
	float sum = 0;
	for (size_t i = 0; i < a.size; ++i)
		sum += a(i) * b(i);
	return sum;
}
int positive_rows(skepu::Slice1D<float> a) { return a(0) > 0 ? 1 : 0; }
// the index of the function is the number of the slice
float weighted_first(skepu::Index1D index, skepu::Slice1D<float> a, size_t skip) { return index.i < skip ? 0.f : (float)(index.i + 1) * a(0); }

// skeleton instances are named and global: the precompiler does not take an anonymous instance (a temporary, or one in a macro such as CHECK)
auto weight_gradient = skepu::MapReduce(dw, plus);
// the reduction has a type other than that of the function and the output
auto int_sums = skepu::MapReduce(element_of_ints, plus_converting);
auto any_positive = skepu::MapReduce(positive, either);
auto bias_gradient = skepu::MapReduce(db, plus);
auto channel_loop = skepu::MapReduce(channel_sum_loop, plus);
auto row_products = skepu::MapReduce(row_dot, plus);
auto corner_sum = skepu::MapReduce(matrix_trace_part, plus);
auto dot_sum = skepu::MapReduce(dot, plus);
auto positive_count = skepu::MapReduce(positive_rows, plus_int);
auto weighted_sum = skepu::MapReduce(weighted_first, plus);

template<typename C>
static void fill(C &c, int seed)
{
	for (size_t i = 0; i < c.size(); ++i)
		c.getAddress()[i] = (float)((long long)((i * 7 + seed * 3) % 11) - 5);
}

TEST_CASE("slices: MapReduce into containers over the samples of a tensor", "[skip-hybrid]")
{
	const size_t B = 6, F = 3, O = 2;
	skepu::Tensor4<float> x(B, 1, 1, F), g(B, 1, 1, O);
	fill(x, 1);
	fill(g, 2);
	skepu::Matrix<float> dW(F, O);
	skepu::Vector<float> dB(O);

	weight_gradient(dW, x, g, 1.0f / B);
	dW.flush();
	bias_gradient(dB, g, 1.0f / B);
	dB.flush();

	for (size_t f = 0; f < F; ++f)
		for (size_t o = 0; o < O; ++o)
		{
			float sum = 0;
			for (size_t b = 0; b < B; ++b)
				sum += x(b, 0, 0, f) * g(b, 0, 0, o);
			CHECK(dW(f, o) == Approx(sum / B));
		}
	for (size_t o = 0; o < O; ++o)
	{
		float sum = 0;
		for (size_t b = 0; b < B; ++b)
			sum += g(b, 0, 0, o);
		CHECK(dB(o) == Approx(sum / B));
	}
}

TEST_CASE("slices: MapReduce into containers over three axes, and over the first axis with the loop inside", "[skip-hybrid]")
{
	const size_t N = 4, H = 3, W = 2, C = 3;
	skepu::Tensor4<float> image(N, H, W, C);
	fill(image, 3);
	skepu::Vector<float> loop_sums(C);
	channel_loop(loop_sums, image);
	loop_sums.flush();
	for (size_t c = 0; c < C; ++c)
	{
		float sum = 0;
		for (size_t n = 0; n < N; ++n)
			for (size_t j = 0; j < H; ++j)
				for (size_t k = 0; k < W; ++k)
					sum += image(n, j, k, c);
		CHECK(loop_sums(c) == sum);
	}
}

TEST_CASE("slices: MapReduce over the rows of a matrix and over the matrices of a tensor", "[skip-hybrid]")
{
	skepu::Matrix<float> a(5, 4), b(5, 4);
	fill(a, 4);
	fill(b, 5);
	skepu::Vector<float> products(4);
	row_products(products, a, b);
	products.flush();
	for (size_t j = 0; j < 4; ++j)
	{
		float sum = 0;
		for (size_t i = 0; i < 5; ++i)
			sum += a(i, j) * b(i, j);
		CHECK(products(j) == sum);
	}

	skepu::Tensor3<float> t(3, 2, 2);
	fill(t, 6);
	skepu::Vector<float> corner(1);
	corner_sum(corner, t);
	corner.flush();
	float expected = 0;
	for (size_t i = 0; i < 3; ++i)
		expected += t(i, 0, 0) + t(i, 1, 1);
	CHECK(corner(0) == expected);
}

// few outputs and many slices: the OpenMP backend splits the slices between the threads (the sums are in another order: equal to rounding)
float db_long(skepu::Index1D o, skepu::Slice1D<float> g) { return g(o.i); }
auto bias_long = skepu::MapReduce(db_long, plus);

TEST_CASE("slices: MapReduce into a few containers elements over many slices", "[skip-hybrid]")
{
	const size_t N = 5000, O = 3;
	skepu::Matrix<float> g(N, O);
	for (size_t i = 0; i < g.size(); ++i)
		g.getAddress()[i] = (float)((long long)((i * 7 + 3) % 17) - 8) * 0.37f;
	skepu::Vector<float> out(O);
	bias_long(out, g);
	out.flush();
	for (size_t o = 0; o < O; ++o)
	{
		double expected = 0;
		for (size_t i = 0; i < N; ++i)
			expected += g(i, o);
		CHECK(out(o) == Approx(expected).margin(1e-2));
	}
}

TEST_CASE("slices: MapReduce over slices into one value", "[skip-hybrid]")
{
	skepu::Matrix<float> a(7, 3), b(7, 3);
	fill(a, 7);
	fill(b, 8);
	float expected = 0;
	int positive = 0;
	for (size_t i = 0; i < 7; ++i)
	{
		for (size_t j = 0; j < 3; ++j)
			expected += a(i, j) * b(i, j);
		positive += a(i, 0) > 0 ? 1 : 0;
	}
	const float dotted = dot_sum(a, b);
	const int counted = positive_count(a);
	CHECK(dotted == expected);
	CHECK(counted == positive);
}

TEST_CASE("slices: MapReduce over slices into one value: the index is the number of the slice", "[skip-hybrid]")
{
	const size_t N = 37;
	skepu::Matrix<float> a(N, 3);
	for (size_t i = 0; i < N; ++i)
		for (size_t j = 0; j < 3; ++j)
			a(i, j) = (float)((i * 5 + j) % 7) - 3;
	for (size_t skip : {(size_t)0, (size_t)1, (size_t)20, N})
	{
		float expected = 0;
		for (size_t i = skip; i < N; ++i)
			expected += (float)(i + 1) * a(i, 0);
		const float sum = weighted_sum(a, skip);
		CHECK(sum == expected);
	}
}

TEST_CASE("slices: MapReduce over slices: the numbers of slices must agree", "[skip-hybrid]")
{
	skepu::Matrix<float> a(7, 3), b(6, 3);
	skepu::Vector<float> out(3);
	CHECK_THROWS(dot_sum(a, b));
	CHECK_THROWS(row_products(out, a, b));
}

TEST_CASE("slices: MapReduce into containers with a reduction of another type than the output", "[skip-hybrid]")
{
	skepu::Matrix<int> rows(500, 4, 3);
	skepu::Vector<int> out(4);
	int_sums.setStartValue(10);
	int_sums(out, rows);
	out.flush();
	for (size_t i = 0; i < 4; ++i)
		CHECK(out(i) == 1510);
}

TEST_CASE("slices: MapReduce into containers of bool", "[skip-hybrid]")
{
	skepu::Matrix<int> rows(500, 4, 0);
	rows(300, 2) = 1;
	skepu::Vector<bool> out(4);
	any_positive.setStartValue(false);
	any_positive(out, rows);
	out.flush();
	CHECK((!out(0) && !out(1) && out(2) && !out(3)));
}
}

// ======== slices_multiple ========
namespace slices_multiple
{
// Two outputs from the partial MapReduce: a combine function for both.

float plus_float(float a, float b) { return a + b; }

skepu::multiple<float, float> channel_stats(skepu::Index1D c, skepu::Slice1D<float> pixel)
{
	float v = pixel(c.i);
	return skepu::ret(v, v * v);
}

auto stats = skepu::MapReduce(channel_stats, plus_float);

TEST_CASE("slices_multiple: MapReduce into containers over three axes, with two outputs", "[skip-hybrid]")
{
	const size_t N = 4, H = 3, W = 2, C = 3;
	skepu::Tensor4<float> image(N, H, W, C);
	for (size_t i = 0; i < image.size(); ++i)
		image.getAddress()[i] = (float)((long long)((i * 7 + 9) % 11) - 5);
	skepu::Vector<float> sums(C), squares(C);
	stats(sums, squares, image);
	sums.flush();
	squares.flush();
	for (size_t c = 0; c < C; ++c)
	{
		float s = 0, q = 0;
		for (size_t n = 0; n < N; ++n)
			for (size_t j = 0; j < H; ++j)
				for (size_t k = 0; k < W; ++k)
				{
					float v = image(n, j, k, c);
					s += v;
					q += v * v;
				}
		CHECK(sums(c) == s);
		CHECK(squares(c) == q);
	}
}
}
