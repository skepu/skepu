#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

// A MapPool of any dimension with a random-access (proxy) argument that its function reads: the OpenCL kernels of the pools of two to four dimensions declared the
// proxy after the fast path that uses it (the kernel did not build).

float pool_1d(skepu::Pool1D<float> p, skepu::Vec<float> v) { return p(0) + v(1); }
float pool_2d(skepu::Pool2D<float> p, skepu::Vec<float> v) { return p(0, 0) + v(1); }
float pool_3d(skepu::Pool3D<float> p, skepu::Vec<float> v) { return p(0, 0, 0) + v(1); }
float pool_4d(skepu::Pool4D<float> p, skepu::Vec<float> v) { return p(0, 0, 0, 0) + v(1); }

auto map_1d = skepu::MapPool(pool_1d);
auto map_2d = skepu::MapPool(pool_2d);
auto map_3d = skepu::MapPool(pool_3d);
auto map_4d = skepu::MapPool(pool_4d);

static skepu::Vector<float> offsets()
{
	skepu::Vector<float> v(3);
	for (size_t i = 0; i < 3; ++i) v(i) = 10.f * i;
	return v;
}

TEST_CASE("MapPool of one to four dimensions reads a proxy argument")
{
	const auto v = offsets();      // v(1) = 10: each result is the first element of its window, 1, plus 10

	skepu::Vector<float> in1(8, 1.f), out1(4);
	map_1d.setPoolSizeAndStride(2);
	map_1d(out1, in1, v);
	out1.flush();
	for (size_t i = 0; i < out1.size(); ++i) CHECK(out1(i) == 11.f);

	skepu::Matrix<float> in2(4, 4, 1.f), out2(2, 2);
	map_2d.setPoolSize(2, 2);
	map_2d.setStride(2, 2);
	map_2d(out2, in2, v);
	out2.flush();
	for (size_t i = 0; i < 2; ++i) for (size_t j = 0; j < 2; ++j) CHECK(out2(i, j) == 11.f);

	skepu::Tensor3<float> in3(4, 4, 4, "in3", 1.f), out3(2, 2, 2);
	map_3d.setPoolSize(2, 2, 2);
	map_3d.setStride(2, 2, 2);
	map_3d(out3, in3, v);
	out3.flush();
	for (size_t i = 0; i < 2; ++i) for (size_t j = 0; j < 2; ++j) for (size_t k = 0; k < 2; ++k) CHECK(out3(i, j, k) == 11.f);

	skepu::Tensor4<float> in4(4, 4, 4, 4, "in4", 1.f), out4(2, 2, 2, 2);
	map_4d.setPoolSize(2, 2, 2, 2);
	map_4d.setStride(2, 2, 2, 2);
	map_4d(out4, in4, v);
	out4.flush();
	for (size_t i = 0; i < 2; ++i) for (size_t j = 0; j < 2; ++j) for (size_t k = 0; k < 2; ++k) for (size_t l = 0; l < 2; ++l) CHECK(out4(i, j, k, l) == 11.f);
}
