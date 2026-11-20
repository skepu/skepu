#include "../../external/catch2/catch.hpp"
#include <skepu>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

// Slices in a MapReduce are proxies too: read-only, declared const or not, over const containers
float plus(float a, float b) { return a + b; }
float row_dot_plain(skepu::Index1D o, skepu::Slice1D<float> a, skepu::Slice1D<float> b) { return a(o.i) * b(o.i); }
float row_dot_const(skepu::Index1D o, const skepu::Slice1D<float> a, const skepu::Slice1D<float> b) { return a(o.i) * b(o.i); }
float dot_plain(skepu::Slice1D<float> a, skepu::Slice1D<float> b)
{
	float sum = 0;
	for (size_t i = 0; i < a.size; ++i)
		sum += a(i) * b(i);
	return sum;
}

auto products_plain = skepu::MapReduce(row_dot_plain, plus);
auto products_const = skepu::MapReduce(row_dot_const, plus);
auto dot_sum = skepu::MapReduce(dot_plain, plus);

TEST_CASE("The rows of const matrices: into a container, declared const or not")
{
	const skepu::Matrix<float> a(5, 4, 2), b(5, 4, 3);
	skepu::Vector<float> plain(4), with_const(4);
	products_plain(plain, a, b);
	products_const(with_const, a, b);
	plain.flush();
	with_const.flush();
	CHECK(plain(3) == 30);
	CHECK(with_const(3) == 30);
	CHECK(a(0, 0) == 2);
}

TEST_CASE("The rows of const matrices: into one value")
{
	const skepu::Matrix<float> a(5, 4, 2), b(5, 4, 3);
	CHECK(dot_sum(a, b) == 120);
}

} // namespace
