#include "../../external/catch2/catch.hpp"
#include <skepu>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

float add1_f(float a) { return a + 1; }
float add2_f(float a, float b) { return a + b; }
float scale_f(const float a, const float &k) { return a * k; }
float read_vec_f(skepu::Index1D i, float a, const skepu::Vec<float> v) { return a + v(i.i); }

auto add1 = skepu::Map<1>(add1_f);
auto add2 = skepu::Map<2>(add2_f);
auto scale = skepu::Map<1>(scale_f);
auto read_vec = skepu::Map<1>(read_vec_f);

TEST_CASE("A const uniform argument and const parameters of the user function")
{
	skepu::Vector<float> in(10, 2), out(10);
	const float k = 3;
	scale(out, in, k);
	out.flush();
	CHECK(out(0) == 6);
}

TEST_CASE("A temporary container as an input")
{
	skepu::Vector<float> out(10);
	add1(out, skepu::Vector<float>(10, 1));
	out.flush();
	CHECK(out(9) == 2);
}

TEST_CASE("The output container as an input")
{
	skepu::Vector<float> v(10, 1);
	add2(v, v, v);
	v.flush();
	CHECK(v(3) == 2);
}

TEST_CASE("A const parameter of the user function reads a container that is not const")
{
	skepu::Vector<float> in(10, 1), v(10, 5), out(10);
	read_vec(out, in, v);
	out.flush();
	CHECK(out(4) == 6);
}

} // namespace
