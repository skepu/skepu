#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

#include <string>
#include <vector>

struct Pair
{
	int a;
	float b;
};

struct Defaulted
{
	int a = 7;
	float b = 0.5f;
};

template<typename C>
size_t count_other(C const &container, typename C::value_type value)
{
	size_t other = 0;
	for (size_t i = 0; i < container.size(); ++i)
		if (container.data()[i] != value)
			++other;
	return other;
}

// memory of the sizes below that is not zero, free for the next allocations
void dirty_heap()
{
	for (size_t bytes : {400u, 4000u, 400000u})
	{
		std::vector<std::vector<unsigned char>> blocks;
		for (int i = 0; i < 8; ++i)
			blocks.emplace_back(bytes, 0xAB);
	}
}

TEST_CASE("a container of numbers is zero from its construction")
{
	for (size_t n : {100u, 1000u, 100000u})
	{
		dirty_heap();
		skepu::Vector<float> v(n);
		skepu::Matrix<int> m(n / 10, 10);
		skepu::Tensor3<float> t3(n / 100, 10, 10);
		skepu::Tensor4<int> t4(n / 100, 5, 5, 4, "t4");
		CHECK(count_other(v, 0.0f) == 0);
		CHECK(count_other(m, 0) == 0);
		CHECK(count_other(t3, 0.0f) == 0);
		CHECK(count_other(t4, 0) == 0);
	}
}

TEST_CASE("elements of other types are value-initialized")
{
	dirty_heap();
	skepu::Vector<Pair> pairs(100);
	skepu::Vector<Defaulted> defaulted(100);
	for (size_t i = 0; i < 100; ++i)
	{
		CHECK(pairs.data()[i].a == 0);
		CHECK(pairs.data()[i].b == 0.0f);
		CHECK(defaulted.data()[i].a == 7);
	}
#ifndef SKEPU_OPENCL // with OpenCL, these containers need an OpenCL name for the element type
	skepu::Matrix<Defaulted> grid(5, 20);
	CHECK(grid.data()[99].b == 0.5f);
	skepu::Vector<std::string> strings(10);
	for (size_t i = 0; i < 10; ++i)
		CHECK(strings.data()[i].empty());
#endif
}

TEST_CASE("the legacy constructors with a value")
{
	dirty_heap();
	skepu::Vector<float> zero(1000, 0.0f), negative_zero(1000, -0.0f), three(1000, "three", 3.0f);
	skepu::Matrix<int> m(10, 100, 5);
	skepu::Tensor3<int> t3(10, 10, 10, "t3", 2);
	skepu::Tensor4<int> t4(5, 5, 5, 8, "t4", 4);
	skepu::Vector<Defaulted> defaulted(10, Defaulted{1, 2.0f});
	CHECK(count_other(zero, 0.0f) == 0);
	CHECK(std::signbit(negative_zero.data()[999]));
	CHECK(count_other(three, 3.0f) == 0);
	CHECK(count_other(m, 5) == 0);
	CHECK(count_other(t3, 2) == 0);
	CHECK(count_other(t4, 4) == 0);
	CHECK(defaulted.data()[9].a == 1);
}

// each memory is freed by the function that matches its allocation (checked by the address sanitizer, or a crash of the allocator)
TEST_CASE("memory of the program that a container wraps and owns")
{
	for (int i = 0; i < 10; ++i)
	{
		skepu::Vector<float> own(1000);
		skepu::Vector<float> wrapped(new float[500](), 500, true);
		own.swap(wrapped);
		skepu::Matrix<float> m(10, 100);
		skepu::Matrix<float> wrapped_m(new float[500](), 5, 100, true);
		m.swap(wrapped_m);
		skepu::Vector<float> assigned(new float[3](), 3, true);
		assigned = own;
		CHECK(assigned.size() == 500);
		wrapped_m = skepu::Matrix<float>(4, 4);
	}
}
