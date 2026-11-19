#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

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

TEST_CASE("Map with a slice of a tensor")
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

TEST_CASE("Map with a slice into a vector")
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

TEST_CASE("Map with slices of different types and shapes")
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

TEST_CASE("Map with a slice that consumes three axes, and a permutation inside the sample")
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

TEST_CASE("Map with a row of a matrix as a slice")
{
	skepu::Matrix<float> a(4, 5), out(4, 5);
	fill(a, 8);
	row_scale_map(out, a, 3.f);
	out.flush();
	for (size_t i = 0; i < 4; ++i)
		for (size_t j = 0; j < 5; ++j)
			CHECK(out(i, j) == a(i, j) * 3.f);
}

TEST_CASE("Map over the elements with a slice of each sample, without an index")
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
