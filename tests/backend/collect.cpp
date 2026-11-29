#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <test_helper_automatic_setup.hpp>

int add_one(int a)
{
	return a + 1;
}

int add(int a, int b)
{
	return a + b;
}

skepu::multiple<int, int> value_and_double(int a)
{
	return skepu::ret(a, 2 * a);
}

TEST_CASE("skepu::backend::collect")
{
	constexpr size_t size{1000};
	const int n = static_cast<int>(size);
	skepu::Vector<int> in(size, 1), out(size, 0), other(size, 0);
	auto map = skepu::Map(add_one);
	auto sum = skepu::Reduce(add);
	auto sums = skepu::MapReduce<1>(value_and_double, add);

	// the raw host memory has the results, without an access that would fetch them
	map(out, in);
	map(other, out);
	skepu::backend::collect(out, other);
	for (size_t i = 0; i < size; ++i)
	{
		REQUIRE(out.data()[i] == 2);
		REQUIRE(other.data()[i] == 3);
	}

	// Scalars, alone and in a skepu::multiple, mixed with containers
	map(out, other);
	auto total = sum(out);
	auto pair = sums(other);
	skepu::backend::collect(total, out, pair);
	CHECK(int(total) == 4 * n);
	CHECK(int(std::get<0>(pair)) == 3 * n);
	CHECK(int(std::get<1>(pair)) == 6 * n);
	for (size_t i = 0; i < size; ++i)
		REQUIRE(out.data()[i] == 4);

	// a temporary Scalar, only Scalars, and nothing
	skepu::backend::collect(sum(in));
	skepu::backend::collect(total, pair);
	skepu::backend::collect();
}
