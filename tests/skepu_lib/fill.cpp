#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <test_helper_automatic_setup.hpp>

// before fill.hpp: the precompiled code of the fills is placed at the include
struct Pair
{
	int a;
	float b;
};

#include <skepu-lib/fill.hpp>

#include <climits>

namespace fill = skepu::fill;

// the elements that are not expected(i)
template<typename C, typename F>
size_t wrong(C &container, F expected)
{
	container.flush();
	size_t count = 0;
	for (size_t i = 0; i < container.size(); ++i)
		if (container.data()[i] != (typename C::value_type)expected(i))
			++count;
	return count;
}

TEST_CASE("value: every element of every container")
{
	skepu::Vector<float> v(1000);
	skepu::Matrix<int> m(20, 30);
	skepu::Tensor3<float> t3(10, 11, 12);
	skepu::Tensor4<unsigned char> t4(5, 6, 7, 8);

	fill::value(v, 2.5f);
	fill::value(m, -3);
	fill::value(t3, 1);
	fill::value(t4, 200);
	CHECK(wrong(v, [](size_t) { return 2.5f; }) == 0);
	CHECK(wrong(m, [](size_t) { return -3; }) == 0);
	CHECK(wrong(t3, [](size_t) { return 1.0f; }) == 0);
	CHECK(wrong(t4, [](size_t) { return 200; }) == 0);

	// over data of a call that the host has not read
	fill::value(v, 4);
	fill::value(v, 0);
	CHECK(wrong(v, [](size_t) { return 0.0f; }) == 0);
}

TEST_CASE("strided: the elements in the order of the memory")
{
	skepu::Vector<int> v(1000);
	skepu::Vector<float> f(1000);
	skepu::Matrix<int> m(20, 30);
	skepu::Tensor4<float> t4(5, 6, 7, 8);
	skepu::Vector<unsigned int> down(10);

	fill::strided(v, 10, -3);
	fill::strided(f, 0.5f, 0.25f);
	fill::strided(m, 0, 1);
	fill::strided(t4, 1, 2);
	fill::strided(down, 100u, (unsigned int)-1);
	CHECK(wrong(v, [](size_t i) { return 10 - 3 * (int)i; }) == 0);
	CHECK(wrong(f, [](size_t i) { return 0.5f + 0.25f * (float)i; }) == 0);
	CHECK(wrong(m, [](size_t i) { return (int)i; }) == 0);
	CHECK(wrong(t4, [](size_t i) { return 1.0f + 2.0f * (float)i; }) == 0);
	CHECK(wrong(down, [](size_t i) { return 100u - (unsigned int)i; }) == 0);
}

TEST_CASE("strided: a stride for each dimension")
{
	skepu::Matrix<int> m(20, 30);
	skepu::Matrix<float> columns(7, 9);
	skepu::Tensor3<int> t3(4, 5, 6);
	skepu::Tensor4<float> t4(3, 4, 5, 6);

	fill::strided(m, 5, 100, 1);
	CHECK(wrong(m, [](size_t i) { return 5 + 100 * (i / 30) + i % 30; }) == 0);
	fill::strided(m, 0, 1, 0);
	CHECK(wrong(m, [](size_t i) { return i / 30; }) == 0);
	// a literal 0 and strides of other types
	fill::strided(columns, 0.f, 0, 0.5);
	CHECK(wrong(columns, [](size_t i) { return 0.5f * (float)(i % 9); }) == 0);

	fill::strided(t3, 0, 100, 10, 1);
	CHECK(wrong(t3, [](size_t i) { return 100 * (i / 30) + 10 * (i / 6 % 5) + i % 6; }) == 0);
	fill::strided(t3, 0, 1, 0, 0);
	CHECK(wrong(t3, [](size_t i) { return i / 30; }) == 0);

	fill::strided(t4, 1.f, 1000.f, 100.f, 10.f, 1.f);
	CHECK(wrong(t4, [](size_t i) { return 1 + 1000 * (i / 120) + 100 * (i / 30 % 4) + 10 * (i / 6 % 5) + i % 6; }) == 0);
}

TEST_CASE("range of integers")
{
	skepu::Vector<int> open(10), closed(11), down(4), one(1), one_open(1), wide(1000);
	skepu::Vector<unsigned int> down_unsigned(5);
	skepu::Matrix<long> big(10, 10);

	fill::range(open, 0, 10);
	fill::range(closed, 0, 10, true);
	fill::range(down, 10, 0);
	fill::range(one, 3, 9, true);
	fill::range(one_open, 3, 9);
	fill::range(wide, INT_MIN, INT_MAX, true);
	fill::range(down_unsigned, 10u, 0u);
	fill::range(big, 0L, 4000000000000000000L);
	CHECK(wrong(open, [](size_t i) { return i; }) == 0);
	CHECK(wrong(closed, [](size_t i) { return i; }) == 0);
	const int expected_down[] = {10, 8, 5, 3};
	CHECK(wrong(down, [&](size_t i) { return expected_down[i]; }) == 0);
	CHECK(wrong(one, [](size_t) { return 3; }) == 0);
	CHECK(wrong(one_open, [](size_t) { return 3; }) == 0);
	CHECK(wrong(wide, [](size_t i) { return (long)INT_MIN + 4294967295L * (long)i / 999; }) == 0);
	CHECK(wrong(down_unsigned, [](size_t i) { return 10 - 2 * i; }) == 0);
	CHECK(wrong(big, [](size_t i) { return 40000000000000000L * (long)i; }) == 0);
}

TEST_CASE("range of floating-point numbers")
{
	skepu::Vector<float> open(8), closed(9), awkward(7), one(1), down(5);

	fill::range(open, 0.f, 1.f);
	fill::range(closed, 0, 1, true);
	fill::range(awkward, 0.1f, 0.3f, true);
	fill::range(one, 2.f, 5.f, true);
	fill::range(down, 1.f, -1.f, true);
	CHECK(wrong(open, [](size_t i) { return (float)i / 8; }) == 0);
	CHECK(wrong(closed, [](size_t i) { return (float)i / 8; }) == 0);
	CHECK(wrong(one, [](size_t) { return 2.f; }) == 0);
	CHECK(wrong(down, [](size_t i) { return 1.f - 0.5f * (float)i; }) == 0);
	awkward.flush();
	CHECK(awkward.data()[0] == 0.1f);
	CHECK(awkward.data()[6] == 0.3f); // the end of a closed range is exact
	for (size_t i = 0; i < 7; ++i)
		CHECK(awkward.data()[i] == Approx(0.1 + 0.2 * (double)i / 6));
}

TEST_CASE("identity")
{
	skepu::Matrix<float> square(20, 20), wide(5, 12);
	skepu::Matrix<int> tall(12, 5);

	fill::value(square, 7.f);
	fill::identity(square);
	fill::identity(wide, 2.5f);
	fill::identity(tall, -1);
	CHECK(wrong(square, [](size_t i) { return i / 20 == i % 20 ? 1 : 0; }) == 0);
	CHECK(wrong(wide, [](size_t i) { return i / 12 == i % 12 ? 2.5f : 0.f; }) == 0);
	CHECK(wrong(tall, [](size_t i) { return i / 5 == i % 5 ? -1 : 0; }) == 0);
}

TEST_CASE("value of a struct")
{
	skepu::Vector<Pair> pairs(100);
	fill::value(pairs, Pair{3, 1.5f});
	pairs.flush();
	size_t other = 0;
	for (size_t i = 0; i < 100; ++i)
		if (pairs.data()[i].a != 3 || pairs.data()[i].b != 1.5f)
			++other;
	CHECK(other == 0);
}
