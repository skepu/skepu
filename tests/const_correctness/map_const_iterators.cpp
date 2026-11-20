#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <utility>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

float add1_f(float a) { return a + 1; }
float add2_f(float a, float b) { return a + b; }

auto add1 = skepu::Map<1>(add1_f);
auto add2 = skepu::Map<2>(add2_f);

TEST_CASE("Output iterators, a const container as the input")
{
	const skepu::Vector<float> in(100, 3);
	skepu::Vector<float> out(100);
	add1(out.begin(), out.end(), in);
	out.flush();
	CHECK(out(99) == 4);
}

TEST_CASE("The iterators of a const container as the inputs")
{
	const skepu::Vector<float> a(100, 1), b(100, 2);
	skepu::Vector<float> out(100);
	add2(out.begin(), out.end(), a.begin(), b.begin());
	out.flush();
	CHECK(out(0) == 3);
	CHECK(std::is_same_v<decltype(a.begin()), skepu::Vector<float>::const_iterator>);
}

TEST_CASE("The iterators of a container that is made const")
{
	skepu::Vector<float> in(100, 3), out(100);
	add1(out.begin(), out.end(), std::as_const(in).begin());
	out.flush();
	CHECK(out(50) == 4);
}

TEST_CASE("cbegin and cend")
{
	skepu::Vector<float> in(100, 3), out(100);
	add1(out.begin(), out.end(), in.cbegin());
	out.flush();
	CHECK(out(50) == 4);
	CHECK(in.cend() - in.cbegin() == 100);
}

} // namespace
