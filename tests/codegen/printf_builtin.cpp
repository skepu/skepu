#include "../../external/catch2/catch.hpp"
#include <cstdio>
#include <skepu>
#include <test_helper_automatic_setup.hpp>

float greet(float value)
{
	printf("Hello, world!");
	return value;
}

auto skepu_printf = skepu::Map<1>(greet);

TEST_CASE("printf in a user function")
{
	skepu::Vector<float> in(4, 2.f), out(4);
	REQUIRE_NOTHROW(skepu_printf(out, in));
	out.flush();
	CHECK(out(3) == 2.f);
}
