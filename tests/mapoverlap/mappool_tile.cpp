#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

// Pools whose window exceeds the stride in a dimension run on a shared-memory tile on the OpenCL and CUDA backends. A tile sized with the other dimension's
// overlap and stride, or short by the rounding of a division, made windows at block borders read the next row (B0016). Output extents with a prime factor above 71 (73, 89)
// could not be split into blocks (B0017).

float last_2x3(skepu::Pool2D<float> p) { return p(1, 2); }
float last_3x2(skepu::Pool2D<float> p) { return p(2, 1); }
float last_2x2(skepu::Pool2D<float> p) { return p(1, 1); }
float last_4d(skepu::Pool4D<float> p) { return p(1, 1, 1, 1); }
float last_4d_1(skepu::Pool4D<float> p) { return p(0, 0, 0, 0); }

auto pool_2x3 = skepu::MapPool(last_2x3);
auto pool_3x2 = skepu::MapPool(last_3x2);
auto pool_2x2 = skepu::MapPool(last_2x2);
auto pool_4d = skepu::MapPool(last_4d);

template<typename Skel>
static void run(Skel &skel, size_t py, size_t px, size_t sy, size_t sx, size_t rows = 32, size_t cols = 32)
{
	const size_t orows = 1 + (rows - py) / sy, ocols = 1 + (cols - px) / sx;
	skepu::Matrix<float> in(rows, cols), out(orows, ocols);
	for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < cols; ++j) in(i, j) = 1000.f * i + j;
	skel.setPoolSize(py, px);
	skel.setStride(sy, sx);
	skel(out, in);
	out.flush();
	for (size_t i = 0; i < orows; ++i)
		for (size_t j = 0; j < ocols; ++j)
			REQUIRE(out(i, j) == in(i * sy + py - 1, j * sx + px - 1));
}

TEST_CASE("MapPool of two dimensions with a window larger than the stride")
{
	run(pool_2x3, 2, 3, 1, 1);
	run(pool_2x3, 2, 3, 3, 1);
	run(pool_3x2, 3, 2, 1, 1);
	run(pool_3x2, 3, 2, 1, 3);
	run(pool_2x2, 2, 2, 1, 3);
	run(pool_2x2, 2, 2, 3, 1);

	run(pool_2x2, 2, 2, 1, 1, 74, 90);      // outputs of 73 x 89 elements
	run(pool_3x2, 3, 2, 1, 1, 75, 91);
	run(pool_2x2, 2, 2, 2, 2, 148, 180);   // no tile: non-overlapping windows
}

TEST_CASE("MapPool of four dimensions with output extents that have large prime factors")
{
	skepu::Tensor4<float> in(3, 3, 74, 90, "in", 0.f), out(2, 2, 73, 89);
	for (size_t i = 0; i < 3; ++i) for (size_t j = 0; j < 3; ++j) for (size_t k = 0; k < 74; ++k) for (size_t l = 0; l < 90; ++l) in(i, j, k, l) = 1e6f * i + 1e5f * j + 1e3f * k + l;
	pool_4d.setPoolSize(2, 2, 2, 2);
	pool_4d.setStride(1, 1, 1, 1);
	pool_4d(out, in);
	out.flush();
	for (size_t i = 0; i < 2; ++i) for (size_t j = 0; j < 2; ++j) for (size_t k = 0; k < 73; ++k) for (size_t l = 0; l < 89; ++l)
		REQUIRE(out(i, j, k, l) == in(i + 1, j + 1, k + 1, l + 1));
}

TEST_CASE("MapPool of four dimensions with an innermost output extent above the work-group size")
{
	skepu::Tensor4<float> in(2, 2, 2, 600, "in", 0.f), out(2, 2, 2, 600);
	for (size_t i = 0; i < 2; ++i) for (size_t j = 0; j < 2; ++j) for (size_t k = 0; k < 2; ++k) for (size_t l = 0; l < 600; ++l) in(i, j, k, l) = 1e4f * i + 1e3f * j + 1e2f * k + l;
	auto copy = skepu::MapPool(last_4d_1);
	copy.setPoolSize(1, 1, 1, 1);
	copy.setStride(1, 1, 1, 1);
	copy(out, in);
	out.flush();
	for (size_t i = 0; i < 2; ++i) for (size_t j = 0; j < 2; ++j) for (size_t k = 0; k < 2; ++k) for (size_t l = 0; l < 600; ++l)
		REQUIRE(out(i, j, k, l) == in(i, j, k, l));
}
