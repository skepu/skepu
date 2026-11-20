#include "../../external/catch2/catch.hpp"
#include <skepu>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

// A const container as an input of every skeleton, element-wise and as a proxy. Results are checked against the input being unchanged.
float plus_f(float a, float b) { return a + b; }
float mul_f(float a, float b) { return a * b; }

float stencil_1d(skepu::Region1D<float> r) { return r(-1) + r(0) + r(1); }
float stencil_2d(skepu::Region2D<float> r) { return r(-1, 0) + r(1, 0); }
float stencil_with_proxy(skepu::Region1D<float> r, const skepu::Vec<float> v) { return r(0) + v(0); }
float pool_plain(skepu::Pool2D<float> p) { return p(0, 0) + p(1, 1); }
float pool_const(const skepu::Pool2D<float> p) { return p(0, 0) + p(1, 1); }

float index_sum(skepu::Index1D i, float a, const skepu::Vec<float> v) { return a + v(i.i); }

float pair_f(float a, float b) { return a * b; }
float pair_with_proxy(skepu::Index2D i, float a, float b, const skepu::Vec<float> p) { return a * b + p(i.row); }

auto overlap_1d = skepu::MapOverlap(stencil_1d);
auto overlap_2d = skepu::MapOverlap(stencil_2d);
auto overlap_proxy = skepu::MapOverlap(stencil_with_proxy);
auto pool_a = skepu::MapPool(pool_plain);
auto pool_b = skepu::MapPool(pool_const);
auto dot = skepu::MapReduce<2>(mul_f, plus_f);
auto indexed_sum = skepu::MapReduce<1>(index_sum, plus_f);
auto pairs = skepu::MapPairs<1, 1>(pair_f);
auto pairs_proxy = skepu::MapPairs<1, 1>(pair_with_proxy);
auto pairs_sum = skepu::MapPairsReduce<1, 1>(pair_f, plus_f);
auto sum = skepu::Reduce(plus_f);
auto sum_2d = skepu::Reduce(plus_f, plus_f);
auto prefix_sum = skepu::Scan(plus_f);

TEST_CASE("MapOverlap over a const container")
{
	const skepu::Vector<float> in(10, 1);
	skepu::Vector<float> out(10), with_proxy(10);
	overlap_1d.setOverlap(1);
	overlap_1d(out, in);
	overlap_proxy.setOverlap(1);
	const skepu::Vector<float> v(10, 3);
	overlap_proxy(with_proxy, in, v);
	out.flush();
	with_proxy.flush();
	CHECK(out(5) == 3);
	CHECK(with_proxy(5) == 4);

	const skepu::Matrix<float> in2(4, 4, 1);
	skepu::Matrix<float> out2(4, 4);
	overlap_2d.setOverlap(1, 1);
	overlap_2d(out2, in2);
	out2.flush();
	CHECK(out2(2, 2) == 2);
	CHECK(in2(2, 2) == 1);
}

TEST_CASE("MapPool over a const Matrix, Pool2D declared const or not")
{
	const skepu::Matrix<float> in(4, 4, 1);
	skepu::Matrix<float> a(2, 2), b(2, 2);
	pool_a.setPoolSizeAndStride(2, 2);
	pool_b.setPoolSizeAndStride(2, 2);
	pool_a(a, in);
	pool_b(b, in);
	a.flush();
	b.flush();
	CHECK(a(1, 1) == 2);
	CHECK(b(1, 1) == 2);
}

TEST_CASE("MapReduce over const containers")
{
	const skepu::Vector<float> a(10, 1), b(10, 2);
	const float dotted = dot(a, b), summed = indexed_sum(a, b);
	CHECK(dotted == 20);
	CHECK(summed == 30);

	const skepu::Matrix<float> m1(4, 4, 1), m2(4, 4, 2);
	const float matrix_dot = dot(m1, m2);
	CHECK(matrix_dot == 32);
}

TEST_CASE("MapPairs and MapPairsReduce over const containers")
{
	const skepu::Vector<float> v(4, 1), h(5, 2), p(4, 3);
	skepu::Matrix<float> out(4, 5), with_proxy(4, 5);
	pairs(out, v, h);
	pairs_proxy(with_proxy, v, h, p);
	out.flush();
	with_proxy.flush();
	CHECK(out(3, 4) == 2);
	CHECK(with_proxy(3, 4) == 5);

	skepu::Vector<float> sums(4);
	pairs_sum(sums, v, h);
	sums.flush();
	CHECK(sums(2) == 10);
}

TEST_CASE("Reduce over const containers")
{
	const skepu::Vector<float> v(10, 1);
	const float total = sum(v);
	CHECK(total == 10);

	const skepu::Matrix<float> m(4, 4, 1);
	CHECK(sum_2d(m) == 16);
	CHECK(sum_2d(v) == 10);

	skepu::Vector<float> rows(4);
	sum(rows, m);
	rows.flush();
	CHECK(rows(3) == 4);
}

TEST_CASE("Scan over const containers")
{
	const skepu::Vector<float> in(10, 1);
	skepu::Vector<float> out(10);
	prefix_sum(out, in);
	out.flush();
	CHECK(out(9) == 10);
	CHECK(in(9) == 1);

	const skepu::Matrix<float> in2(4, 4, 1);
	skepu::Matrix<float> out2(4, 4);
	prefix_sum(out2, in2);
	out2.flush();
	CHECK(out2(3, 3) == 16);
}

} // namespace
