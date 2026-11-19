#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

// Two outputs from the partial MapReduce: a combine function for both.

float plus_float(float a, float b) { return a + b; }

skepu::multiple<float, float> channel_stats(skepu::Index1D c, skepu::Slice1D<float> pixel)
{
	float v = pixel(c.i);
	return skepu::ret(v, v * v);
}

auto stats = skepu::MapReduce(channel_stats, plus_float);

TEST_CASE("MapReduce into containers over three axes, with two outputs")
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
