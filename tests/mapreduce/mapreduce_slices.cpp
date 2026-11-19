#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

// Slice proxies in MapReduce: the reduction over the slices of the slice arguments, into containers (a partial reduction) or into one value. The leading axes of the
// containers are the reduction axes; the function is called once for each (element of the output, slice) and the results are combined in the order of the slices.

float plus(float a, float b) { return a + b; }
double plus_double(double a, double b) { return a + b; }
int plus_int(int a, int b) { return a + b; }

// the dense layer's weight gradient and bias gradient: x^T g / B and the mean of g
float dw(skepu::Index2D o, skepu::Slice3D<float> x, skepu::Slice3D<float> g, float inv_b) { return inv_b * x(0, 0, o.row) * g(0, 0, o.col); }
float db(skepu::Index1D o, skepu::Slice3D<float> g, float inv_b) { return inv_b * g(0, 0, o.i); }

// reduction over three leading axes at once, and two values
skepu::multiple<double, double> channel_stats(skepu::Index1D c, skepu::Slice1D<float> pixel)
{
	double v = pixel(c.i);
	return skepu::ret(v, v * v);
}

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

// skeleton instances are named and global: the precompiler does not take an anonymous instance (a temporary, or one in a macro such as CHECK)
auto weight_gradient = skepu::MapReduce(dw, plus);
auto bias_gradient = skepu::MapReduce(db, plus);
auto stats = skepu::MapReduce(channel_stats, plus_double);
auto channel_loop = skepu::MapReduce(channel_sum_loop, plus);
auto row_products = skepu::MapReduce(row_dot, plus);
auto corner_sum = skepu::MapReduce(matrix_trace_part, plus);
auto dot_sum = skepu::MapReduce(dot, plus);
auto positive_count = skepu::MapReduce(positive_rows, plus_int);

template<typename C>
static void fill(C &c, int seed)
{
	for (size_t i = 0; i < c.size(); ++i)
		c.getAddress()[i] = (float)((long long)((i * 7 + seed * 3) % 11) - 5);
}

TEST_CASE("MapReduce into containers over the samples of a tensor")
{
	const size_t B = 6, F = 3, O = 2;
	skepu::Tensor4<float> x(B, 1, 1, F), g(B, 1, 1, O);
	fill(x, 1);
	fill(g, 2);
	skepu::Matrix<float> dW(F, O);
	skepu::Vector<float> dB(O);

	weight_gradient(dW, x, g, 1.0f / B);
	bias_gradient(dB, g, 1.0f / B);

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

TEST_CASE("MapReduce into containers over three axes, with two outputs")
{
	const size_t N = 4, H = 3, W = 2, C = 3;
	skepu::Tensor4<float> image(N, H, W, C);
	fill(image, 3);
	skepu::Vector<double> sums(C), squares(C);
	stats(sums, squares, image);
	for (size_t c = 0; c < C; ++c)
	{
		double s = 0, q = 0;
		for (size_t n = 0; n < N; ++n)
			for (size_t j = 0; j < H; ++j)
				for (size_t k = 0; k < W; ++k)
				{
					double v = image(n, j, k, c);
					s += v;
					q += v * v;
				}
		CHECK(sums(c) == s);
		CHECK(squares(c) == q);
	}

	// the same sums over the first axis only, with the loop over the image inside: the same values
	skepu::Vector<float> loop_sums(C);
	channel_loop(loop_sums, image);
	for (size_t c = 0; c < C; ++c)
		CHECK(loop_sums(c) == (float)sums(c));
}

TEST_CASE("MapReduce over the rows of a matrix and over the matrices of a tensor")
{
	skepu::Matrix<float> a(5, 4), b(5, 4);
	fill(a, 4);
	fill(b, 5);
	skepu::Vector<float> products(4);
	row_products(products, a, b);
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
	float expected = 0;
	for (size_t i = 0; i < 3; ++i)
		expected += t(i, 0, 0) + t(i, 1, 1);
	CHECK(corner(0) == expected);
}

TEST_CASE("MapReduce over slices into one value")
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

TEST_CASE("MapReduce over slices: the numbers of slices must agree")
{
	skepu::Matrix<float> a(7, 3), b(6, 3);
	skepu::Vector<float> out(3);
	CHECK_THROWS(dot_sum(a, b));
	CHECK_THROWS(row_products(out, a, b));
}
