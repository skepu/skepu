#include "../../external/catch2/catch.hpp"
#include <skepu>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

float add1_f(float a) { return a + 1; }
float add2_f(float a, float b) { return a + b; }

auto add1 = skepu::Map<1>(add1_f);
auto add2 = skepu::Map<2>(add2_f);

// The interface of a library: inputs by const reference
void add_one(const skepu::Vector<float> &x, skepu::Vector<float> &y)
{
	add1(y, x);
}

void add_both(const skepu::Matrix<float> &a, const skepu::Matrix<float> &b, skepu::Matrix<float> &c)
{
	add2(c, a, b);
}

TEST_CASE("A const Vector as the input of a Map")
{
	const skepu::Vector<float> in(100, 3);
	skepu::Vector<float> out(100);
	add1(out, in);
	out.flush();
	CHECK(out(0) == 4);
	CHECK(out(99) == 4);
	CHECK(in(0) == 3);
}

TEST_CASE("Const and non-const inputs together")
{
	const skepu::Vector<float> a(100, 1);
	skepu::Vector<float> b(100, 2), out(100);
	add2(out, a, b);
	out.flush();
	CHECK(out(50) == 3);
	add2(out, b, a);
	out.flush();
	CHECK(out(50) == 3);
}

TEST_CASE("Only const inputs")
{
	const skepu::Vector<float> a(100, 1), b(100, 2);
	skepu::Vector<float> out(100);
	add2(out, a, b);
	out.flush();
	CHECK(out(7) == 3);
}

TEST_CASE("Inputs by const reference in a function")
{
	skepu::Vector<float> x(100, 5), y(100);
	add_one(x, y);
	y.flush();
	CHECK(y(1) == 6);

	skepu::Matrix<float> a(10, 10, 1), b(10, 10, 2), c(10, 10);
	add_both(a, b, c);
	c.flush();
	CHECK(c(3, 4) == 3);
}

TEST_CASE("A const Matrix as the input of a Map")
{
	const skepu::Matrix<float> in(10, 20, 3);
	skepu::Matrix<float> out(10, 20);
	add1(out, in);
	out.flush();
	CHECK(out(9, 19) == 4);
}

TEST_CASE("A const input with a stride")
{
	const skepu::Vector<float> in(100, 3);
	skepu::Vector<float> out(50);
	auto strided = skepu::Map<1>(add1_f);
	strided.setStride(1, 2);
	strided(out, in);
	out.flush();
	CHECK(out(49) == 4);
}

TEST_CASE("The input is not changed, and not marked as changed")
{
	const skepu::Vector<float> in(100, 3);
	skepu::Vector<float> out(100);
	add1(out, in);
	add1(out, in);
	CHECK(in(0) == 3);
	CHECK(in(99) == 3);
}

} // namespace
