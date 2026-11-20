#include "../../external/catch2/catch.hpp"
#include <skepu>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

// A Region is a proxy too: read-only, whether the parameter is declared const or not, and it reads a const container
float sum1_plain(skepu::Region1D<float> r, float k) { return r(-1) + r(0) + r(1) + k; }
float sum1_const(const skepu::Region1D<float> r, float k) { return r(-1) + r(0) + r(1) + k; }
float sum2_plain(skepu::Region2D<float> r) { return r(-1, 0) + r(0, 0) + r(1, 0); }
float sum2_const(const skepu::Region2D<float> r) { return r(-1, 0) + r(0, 0) + r(1, 0); }

float sum3_plain(skepu::Region3D<float> r) { return r(-1, 0, 0) + r(0, 0, 0) + r(1, 0, 0) + r(0, 1, 1); }
float sum3_const(const skepu::Region3D<float> r) { return r(-1, 0, 0) + r(0, 0, 0) + r(1, 0, 0) + r(0, 1, 1); }
float sum4_plain(skepu::Region4D<float> r) { return r(-1, 0, 0, 0) + r(0, 0, 0, 0) + r(1, 0, 0, 0) + r(0, 1, 1, 1); }
float sum4_const(const skepu::Region4D<float> r) { return r(-1, 0, 0, 0) + r(0, 0, 0, 0) + r(1, 0, 0, 0) + r(0, 1, 1, 1); }

TEST_CASE("Region1D, declared const or not, over a const Vector")
{
	const skepu::Vector<float> in(10, 1);
	skepu::Vector<float> a(10), b(10);
	auto plain = skepu::MapOverlap(sum1_plain);
	auto with_const = skepu::MapOverlap(sum1_const);
	plain.setOverlap(1);
	with_const.setOverlap(1);
	plain(a, in, 2.f);
	with_const(b, in, 2.f);
	a.flush();
	b.flush();
	CHECK(a(5) == 5);
	CHECK(b(5) == 5);
	CHECK(in(5) == 1);
}

TEST_CASE("Region2D, declared const or not, over a const Matrix")
{
	const skepu::Matrix<float> in(4, 4, 1);
	skepu::Matrix<float> a(4, 4), b(4, 4);
	auto plain = skepu::MapOverlap(sum2_plain);
	auto with_const = skepu::MapOverlap(sum2_const);
	plain.setOverlap(1, 1);
	with_const.setOverlap(1, 1);
	plain(a, in);
	with_const(b, in);
	a.flush();
	b.flush();
	CHECK(a(2, 2) == 3);
	CHECK(b(2, 2) == 3);
	CHECK(in(2, 2) == 1);
}

TEST_CASE("Region3D, declared const or not, over a const Tensor3")
{
	const skepu::Tensor3<float> in(5, 5, 5, "", 1);
	skepu::Tensor3<float> a(5, 5, 5), b(5, 5, 5);
	auto plain = skepu::MapOverlap(sum3_plain);
	auto with_const = skepu::MapOverlap(sum3_const);
	plain.setOverlap(1, 1, 1);
	with_const.setOverlap(1, 1, 1);
	plain(a, in);
	with_const(b, in);
	a.flush();
	b.flush();
	CHECK(a(2, 2, 2) == 4);
	CHECK(b(2, 2, 2) == 4);
	CHECK(in(2, 2, 2) == 1);
}

TEST_CASE("Region4D, declared const or not, over a const Tensor4")
{
	const skepu::Tensor4<float> in(5, 5, 5, 5, "", 1);
	skepu::Tensor4<float> a(5, 5, 5, 5), b(5, 5, 5, 5);
	auto plain = skepu::MapOverlap(sum4_plain);
	auto with_const = skepu::MapOverlap(sum4_const);
	plain.setOverlap(1, 1, 1, 1);
	with_const.setOverlap(1, 1, 1, 1);
	plain(a, in);
	with_const(b, in);
	a.flush();
	b.flush();
	CHECK(a(2, 2, 2, 2) == 4);
	CHECK(b(2, 2, 2, 2) == 4);
	CHECK(in(2, 2, 2, 2) == 1);
}

} // namespace
