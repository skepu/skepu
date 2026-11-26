#define SKEPU_ENABLE_EXCEPTIONS

#include "../../external/catch2/catch.hpp"

#include <iostream>
#include <skepu>
#include <test_helper_automatic_setup.hpp>

TEST_CASE("Vector swap")
{
	skepu::Vector<float> v1(100);
	skepu::Vector<float> v2(313);
	
	v1.swap(v2);
	
	CHECK(v1.size() == 313);
	CHECK(v2.size() == 100);
	
}

TEST_CASE("Matrix swap")
{
	skepu::Matrix<float> m1(10, 12);
	skepu::Matrix<float> m2(13, 15);
	
	m1.swap(m2);
	
	CHECK(m1.size() == 13*15);
	CHECK(m2.size() == 10*12);
	
	CHECK(m1.size_i() == 13);
	CHECK(m1.size_j() == 15);
	
	CHECK(m2.size_i() == 10);
	CHECK(m2.size_j() == 12);
}


TEST_CASE("Tensor3 swap")
{
	skepu::Tensor3<float> t1(10, 12, 3);
	skepu::Tensor3<float> t2(13, 15, 5);
	
	t1.swap(t2);
	
	CHECK(t1.size() == 13*15*5);
	CHECK(t2.size() == 10*12*3);
	
	CHECK(t1.size_i() == 13);
	CHECK(t1.size_j() == 15);
	CHECK(t1.size_k() == 5);
	
	CHECK(t2.size_i() == 10);
	CHECK(t2.size_j() == 12);
	CHECK(t2.size_k() == 3);
}


TEST_CASE("Tensor4 swap")
{
	skepu::Tensor4<float> t1(10, 12, 3, 2);
	skepu::Tensor4<float> t2(13, 15, 5, 1);
	
	t1.swap(t2);
	
	CHECK(t1.size() == 13*15*5*1);
	CHECK(t2.size() == 10*12*3*2);
	
	CHECK(t1.size_i() == 13);
	CHECK(t1.size_j() == 15);
	CHECK(t1.size_k() == 5);
	CHECK(t1.size_l() == 1);
	
	CHECK(t2.size_i() == 10);
	CHECK(t2.size_j() == 12);
	CHECK(t2.size_k() == 3);
	CHECK(t2.size_l() == 2);
}


TEST_CASE("Index origin: swap and move")
{
	skepu::Matrix<float> m1(4, 3), m2(5, 3);
	m1.setIndexOrigin(7);
	m1.swap(m2);
	CHECK(m1.indexOrigin() == 0);
	CHECK(m2.indexOrigin() == 7);
	skepu::Matrix<float> moved(std::move(m2));
	CHECK(moved.indexOrigin() == 7);
	CHECK(moved.size_i() == 4);

	skepu::Vector<float> v1(4), v2(5);
	v1.setIndexOrigin(9);
	v1.swap(v2);
	CHECK(v2.indexOrigin() == 9);
	skepu::Vector<float> vmoved(std::move(v2));
	CHECK(vmoved.indexOrigin() == 9);
}


static float add_one(float x) { return x + 1.0f; }
static float sum(float a, float b) { return a + b; }

// A swap exchanges the containers as they are: the copies on the devices go with the data, and nothing is brought to the host
TEMPLATE_TEST_CASE("a swap keeps the copies of the containers", "", skepu::Vector<float>, skepu::Matrix<float>)
{
	auto inc = skepu::Map<1>(add_one);
	TestType a, b, c;
	if constexpr (std::is_same_v<TestType, skepu::Vector<float>>)
	{
		a.init(1000, 1.0f); b.init(1000, 0.0f); c.init(300, 7.0f);
	}
	else
	{
		a.init(20, 50, 1.0f); b.init(20, 50, 0.0f); c.init(10, 30, 7.0f);
	}

	inc(b, a); // b: 2, written where the backend runs
	const bool a_valid = a.isHostValid(), b_valid = b.isHostValid();
	a.swap(b);
	CHECK(a.isHostValid() == b_valid);
	CHECK(b.isHostValid() == a_valid);

	// the two take turns, as the buffers of a stencil do
	for (int i = 0; i < 4; ++i)
	{
		inc(b, a);
		std::swap(a, b);
	}

	// containers of different sizes, one with its data on the device
	inc(c, c); // c: 8
	c.swap(a);
	CHECK(c.size() == 1000);
	CHECK(a.size() == 300);
	inc(a, a); // 9
	inc(c, c); // 7

	// a move takes the copies too
	TestType d(std::move(c));
	inc(d, d); // 8

	a.flush();
	b.flush();
	d.flush();
	for (size_t i = 0; i < a.size(); ++i)
		REQUIRE(a(i) == 9.0f);
	for (size_t i = 0; i < b.size(); ++i)
		REQUIRE(b(i) == 5.0f);
	for (size_t i = 0; i < d.size(); ++i)
		REQUIRE(d(i) == 8.0f);
}

// A reduction of columns reads a transpose that the matrix keeps: it goes with the data, and is made again after a swap
TEST_CASE("the sums of the columns of swapped matrices")
{
	auto columns = skepu::Reduce(sum);
	columns.setReduceMode(skepu::ReduceMode::ColWise);
	auto inc = skepu::Map<1>(add_one);
	skepu::Matrix<float> a(100, 40, 1.0f), b(100, 40, 3.0f);
	skepu::Vector<float> sa(40), sb(40);

	columns(sa, a);
	columns(sb, b);
	a.swap(b);
	columns(sa, a);
	columns(sb, b);
	sa.flush();
	sb.flush();
	CHECK(sa(0) == 300.0f);
	CHECK(sb(39) == 100.0f);

	inc(a, a); // 4
	a.swap(b);
	columns(sa, a);
	columns(sb, b);
	sa.flush();
	sb.flush();
	CHECK(sa(0) == 100.0f);
	CHECK(sb(39) == 400.0f);
}
