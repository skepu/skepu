#define SKEPU_ENABLE_EXCEPTIONS
#include "../../external/catch2/catch.hpp"

#include <array>
#include <string>
#include <skepu>

// Containers that calls on the CPU, OpenCL and Metal backends use in turn: each call sees what the ones before it wrote, in every order.

float inc(float a) { return a + 1; }
float weigh(float a, const skepu::Vec<float> v) { return a + v.data[0]; }
float add(float a, float b) { return a + b; }
float spread(skepu::Region2D<float> r) { return r(0, 0) + 1; }

auto add_one = skepu::Map<1>(inc);
auto add_first = skepu::Map<1>(weigh);
auto total = skepu::Reduce(add);
auto dot = skepu::MapReduce<1>(inc, add);
auto overlapped = skepu::MapOverlap(spread);

namespace
{
	const std::array<const char *, 3> backends{"cpu", "opencl", "metal"};
	const size_t n = 4096;

	template<typename Skeleton>
	Skeleton &on(Skeleton &skeleton, const char *backend)
	{
		skeleton.setBackend(skepu::BackendSpec{std::string(backend)});
		return skeleton;
	}

	// every sequence of three backends, repeats included
	template<typename Run>
	void each_order(Run run)
	{
		for (const char *a : backends)
			for (const char *b : backends)
				for (const char *c : backends)
				{
					INFO(a << " then " << b << " then " << c);
					run(a, b, c);
				}
	}
}

TEST_CASE("a chain of Maps from one vector to another and back")
{
	each_order([](const char *a, const char *b, const char *c)
	{
		skepu::Vector<float> v(n, 0.f), w(n);
		on(add_one, a)(w, v);
		on(add_one, b)(v, w);
		on(add_one, c)(w, v);
		w.flush();
		v.flush();
		CHECK((w(0) == 3.f && w(n - 1) == 3.f && v(n - 1) == 2.f));
	});
}

TEST_CASE("a Map in place, with a host write between the calls")
{
	each_order([](const char *a, const char *b, const char *c)
	{
		skepu::Vector<float> v(n, 0.f);
		on(add_one, a)(v, v);
		on(add_one, b)(v, v);
		v.flush();
		CHECK(v(n - 1) == 2.f);
		v[0] = 10.f;
		on(add_one, c)(v, v);
		v.flush();
		CHECK((v(0) == 11.f && v(n - 1) == 3.f));
	});
}

TEST_CASE("a vector of random access, and the results of reductions")
{
	each_order([](const char *a, const char *b, const char *c)
	{
		skepu::Vector<float> v(n, 1.f), w(n, 0.f), out(n);
		on(add_one, a)(w, v);                  // 2
		on(add_first, b)(out, v, w);           // 3
		CHECK(static_cast<float>(on(total, c)(out)) == 3.f * n);
		on(add_one, b)(w, out);                // 4
		CHECK(static_cast<float>(on(dot, a)(w)) == 5.f * n);
		on(add_one, c)(out, w);                // 5
		CHECK(static_cast<float>(on(total, b)(out)) == 5.f * n);
	});
}

TEST_CASE("parts of a vector")
{
	each_order([](const char *a, const char *b, const char *c)
	{
		skepu::Vector<float> v(n, 0.f);
		on(add_one, a)(v.begin(), v.end(), v.begin());
		on(add_one, b)(v.begin() + n / 2, v.end(), v.begin() + n / 2);
		on(add_one, c)(v.begin(), v.begin() + n / 4, v.begin());
		v.flush();
		CHECK((v(0) == 2.f && v(n / 4) == 1.f && v(n / 2 - 1) == 1.f && v(n / 2) == 2.f && v(n - 1) == 2.f));
	});
}

TEST_CASE("a matrix through MapOverlap")
{
	overlapped.setOverlap(1, 1);
	overlapped.setEdgeMode(skepu::Edge::Duplicate);
	each_order([](const char *a, const char *b, const char *c)
	{
		skepu::Matrix<float> m(64, 64, 0.f), r(64, 64);
		on(overlapped, a)(r, m);
		on(overlapped, b)(m, r);
		on(overlapped, c)(r, m);
		r.flush();
		CHECK((r(0, 0) == 3.f && r(63, 63) == 3.f));
	});
}
