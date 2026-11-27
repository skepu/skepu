#define SKEPU_ENABLE_EXCEPTIONS
#include "../../external/catch2/catch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>
#include <skepu>
#include <test_helper_automatic_setup.hpp>

// Map and Reduce of vectors on Metal, on the memory of the containers: the host waits when it accesses a container. Calls that the backend does not handle are
// errors; double precision falls back, unless SKEPU_STRICT_BACKEND is set.

float affine(float x) { return x * 2.0f + 1.0f; }
float root(float x) { return sqrt(x); }
float combine(float a, float b) { return a * b - 0.5f; }
float plus(float a, float b) { return a + b; }
float neighbours(skepu::Region1D<float> r) { return r(-1) + r(0) + r(1); }
int isq(int x) { return x * x; }
int iadd(int a, int b) { return a + b; }
int imax(int a, int b) { return a > b ? a : b; }
float axpb(float x, float a, float b) { return a * x + b; }
float jumps(float x) { if (x > 0) goto positive; return -x; positive: return x; }
double dsq(double x) { return x * x; }                               // double precision: Metal has none
float element(skepu::Index1D i, const skepu::Vec<float> v) { return v[i.i]; }

auto m_affine = skepu::Map<1>(affine);
auto m_affine_cpu = skepu::Map<1>(affine);
auto m_unsupported = skepu::Map<1>(jumps);                           // Metal has no goto
auto m_root = skepu::Map<1>(root);
auto m_root_cpu = skepu::Map<1>(root);
auto m_combine = skepu::Map<2>(combine);
auto m_isq = skepu::Map<1>(isq);
auto m_axpb = skepu::Map<1>(axpb);
auto m_dsq = skepu::Map<1>(dsq);
auto r_plus = skepu::Reduce(plus);
auto r_iadd = skepu::Reduce(iadd);
auto r_imax = skepu::Reduce(imax);
auto m_overlap = skepu::MapOverlap(neighbours);                       // MapOverlap of a vector
auto m_element = skepu::Map<0>(element);
auto s_plus = skepu::Scan(plus);

namespace
{
	template<typename S, typename = void> struct has_selected_spec: std::false_type {};
	template<typename S> struct has_selected_spec<S, std::void_t<decltype(std::declval<S &>().m_selected_spec)>>: std::true_type {};

	// the backend of the last call; the skeleton that the precompiler parses has no such member
	template<typename S>
	skepu::Backend::Type used(S &skeleton)
	{
		if constexpr (has_selected_spec<S>::value)
			return skeleton.m_selected_spec->type();
		else
			return skepu::Backend::Type::Metal;
	}

	const skepu::BackendSpec metal{"metal"};
	const skepu::BackendSpec cpu{"cpu"};

	float f_affine(float x) { return x * 2.0f + 1.0f; }

	bool near(float a, float b) { return std::fabs(a - b) <= 1e-5f * std::fabs(b) + 1e-6f; }

	void chain()
	{
		const size_t n = 100000;
		skepu::Vector<float> x(n), t1(n), t2(n), t3(n);
		for (size_t i = 0; i < n; ++i) x(i) = (i % 1000) * 0.001f;
		m_affine.setBackend(metal); m_root.setBackend(metal); m_combine.setBackend(metal); r_plus.setBackend(metal);
		m_affine(t1, x);
		m_root(t2, t1);
		m_combine(t3, t2, t1);
		const float sum = r_plus(t3);
		CHECK(used(m_affine) == skepu::Backend::Type::Metal);
		CHECK(used(m_combine) == skepu::Backend::Type::Metal);
		CHECK(used(r_plus) == skepu::Backend::Type::Metal);
		double expected = 0;
		for (size_t i = 0; i < n; ++i) { const double u = ((i % 1000) * 0.001f) * 2.0f + 1.0f; expected += std::sqrt(u) * u - 0.5; }
		CHECK(std::fabs(sum - expected) < 1e-4 * std::fabs(expected));
		t3.updateHost();
		bool ok = true;
		for (size_t i = 0; i < n; i += 997) { const float u = f_affine(x(i)); ok &= near(t3(i), std::sqrt(u) * u - 0.5f); }
		CHECK(ok);
	}

	void host_access_after_asynchronous_calls()
	{
		const size_t n = 50000;
		skepu::Vector<float> x(n, 1.0f), y(n);
		m_affine.setBackend(metal);
		for (int round = 0; round < 5; ++round)
		{
			m_affine(y, x);            // no wait
			y.updateHost();            // waits
			CHECK(y(7) == 3.0f + 2 * round * 0);
			x.updateHostAndInvalidateDevice(); // waits for the device before the host writes
			x(7) = 10.0f + round;
			m_affine(y, x);
			y.updateHost();
			CHECK(y(7) == 2 * (10.0f + round) + 1);
			CHECK(y(8) == 3.0f);
			x.updateHostAndInvalidateDevice();
			x(7) = 1.0f;
		}
		skepu::Vector<float> copy(y);       // a copy waits too
		CHECK((copy(7) == y(7) && copy(100) == 3.0f));
	}

	void sub_ranges()
	{
		const size_t n = 1000;
		skepu::Vector<float> x(n), y(n, -1.0f);
		for (size_t i = 0; i < n; ++i) x(i) = (float)i;
		m_affine.setBackend(metal);
		m_affine(y.begin() + 10, y.begin() + 110, x.begin() + 20);
		CHECK(used(m_affine) == skepu::Backend::Type::Metal);
		y.updateHost();
		bool ok = true;
		for (size_t i = 0; i < n; ++i)
			ok &= (i >= 10 && i < 110) ? (y(i) == 2.0f * (i - 10 + 20) + 1) : (y(i) == -1.0f);
		CHECK(ok);
	}

	void sizes_of_reductions()
	{
		r_iadd.setBackend(metal);
		for (size_t n : {1, 2, 3, 255, 256, 257, 511, 1000, 4096, 65537, 300000, 1000000})
		{
			skepu::Vector<int> v(n);
			for (size_t i = 0; i < n; ++i) v(i) = (int)(i % 7) + 1;
			long expected = 0;
			for (size_t i = 0; i < n; ++i) expected += (long)(i % 7) + 1;
			const int got = (int)r_iadd(v);
			if (got != expected) std::printf("  n = %zu: %d instead of %ld\n", n, got, expected);
			CHECK(got == expected);
			CHECK(used(r_iadd) == skepu::Backend::Type::Metal);
		}
		r_iadd.setStartValue(5);
		skepu::Vector<int> v(1000, 1);
		CHECK((int)r_iadd(v) == 1005);
		r_iadd.setStartValue(0);
	}

	// a thread without an element must not contribute a zero
	void maximum_of_negative_numbers()
	{
		r_imax.setBackend(metal);
		r_imax.setStartValue(-2000000000);      // the default start value, 0, would be the maximum
		for (size_t n : {1, 2, 3, 100, 255, 256, 257, 300, 1000, 65537, 300000})
		{
			skepu::Vector<int> v(n);
			int expected = -1000000000;
			for (size_t i = 0; i < n; ++i) { v(i) = -1 - (int)((i * 7919) % 100003); expected = std::max(expected, v(i)); }
			const int got = (int)r_imax(v);
			if (got != expected) std::printf("  n = %zu: %d instead of %d\n", n, got, expected);
			CHECK(got == expected);
			CHECK(used(r_imax) == skepu::Backend::Type::Metal);
		}
	}

	void int_map()
	{
		const size_t n = 12345;
		skepu::Vector<int> v(n), s(n);
		for (size_t i = 0; i < n; ++i) v(i) = (int)(i % 100);
		m_isq.setBackend(metal);
		m_isq(s, v);
		s.updateHost();
		bool ok = true;
		for (size_t i = 0; i < n; ++i) ok &= s(i) == (int)((i % 100) * (i % 100));
		CHECK(ok);
		CHECK(used(m_isq) == skepu::Backend::Type::Metal);
	}

	void memory_that_the_vector_does_not_own()
	{
		std::vector<float> raw(1003);
		for (size_t i = 0; i < raw.size(); ++i) raw[i] = (float)i;
		skepu::Vector<float> wrapped(raw.data() + 3, 1000, false);      // unaligned
		skepu::Vector<float> out(1000);
		m_affine.setBackend(metal);
		m_affine(out, wrapped);
		CHECK(used(m_affine) == skepu::Backend::Type::Metal);
		out.updateHost();
		CHECK((out(0) == 2.0f * 3 + 1 && out(999) == 2.0f * 1002 + 1));
		m_affine(wrapped, out);                                          // into memory that is not the vector's
		wrapped.updateHost();
		CHECK((raw[3] == 2.0f * (2.0f * 3 + 1) + 1 && raw[0] == 0.0f && raw[2] == 2.0f));
	}

	void mixing_with_other_backends()
	{
		const size_t n = 20000;
		skepu::Vector<float> x(n), t1(n), t2(n), t3(n);
		for (size_t i = 0; i < n; ++i) x(i) = (float)(i % 50);
		m_affine.setBackend(metal);
		m_root_cpu.setBackend(cpu);
		m_combine.setBackend(metal);
		m_affine(t1, x);          // the device
		m_root_cpu(t2, t1);       // the host, which must wait for the device
		m_combine(t3, t2, t1);    // the device again, on what the host wrote
		t3.updateHost();
		bool ok = true;
		for (size_t i = 0; i < n; i += 13) { const float u = f_affine((float)(i % 50)); ok &= near(t3(i), std::sqrt(u) * u - 0.5f); }
		CHECK(ok);
		CHECK(used(m_root_cpu) == skepu::Backend::Type::CPU);
		CHECK(used(m_combine) == skepu::Backend::Type::Metal);
		// and the result is the one of the CPU backend
		m_affine_cpu.setBackend(cpu);
		skepu::Vector<float> c(n);
		m_affine_cpu(c, x);
		skepu::Vector<float> d(n);
		m_affine(d, x);
		d.updateHost();
		ok = true;
		for (size_t i = 0; i < n; ++i) ok &= c(i) == d(i);
		CHECK(ok);
	}

	void moving_and_swapping()
	{
		const size_t n = 5000;
		skepu::Vector<float> a(n, 1.0f), b(n, 2.0f), ra(n), rb(n);
		m_affine.setBackend(metal);
		m_affine(ra, a);
		m_affine(rb, b);
		std::swap(ra, rb);
		ra.flush();
		rb.flush();
		CHECK((ra(0) == 5.0f && rb(0) == 3.0f));
		m_affine(ra, a);               // into a vector that was swapped
		ra.updateHost();
		CHECK(ra(10) == 3.0f);
		skepu::Vector<float> moved(std::move(rb));
		moved.flush();
		CHECK(moved(0) == 3.0f);
		m_affine(moved, moved);        // in place
		moved.updateHost();
		CHECK(moved(5) == 7.0f);
		a = skepu::Vector<float>(2 * n, 4.0f);   // the memory changes
		skepu::Vector<float> big(2 * n);
		m_affine(big, a);
		big.updateHost();
		CHECK((big(1) == 9.0f && big(2 * n - 1) == 9.0f));
	}

	void calls_the_backend_does_not_handle()
	{
		const size_t n = 3000;
		skepu::Vector<float> x(n, 2.0f), y(n);
		skepu::Vector<double> dx(n, 3.0), dy(n);
		skepu::Vector<float> sy(n);

		m_unsupported.setBackend(metal);
		CHECK_THROWS(m_unsupported(y, x));
		CHECK_THROWS(m_unsupported(y, x));   // again: the error is not a state of the instance

		unsetenv("SKEPU_STRICT_BACKEND");
		m_dsq.setBackend(metal);
		m_dsq(dy, dx);
		dy.updateHost();
		CHECK(dy(5) == 9.0);
		CHECK(used(m_dsq) != skepu::Backend::Type::Metal);

		m_overlap.setBackend(metal);
		m_overlap.setOverlap(1);
		skepu::Vector<float> ones(n, 1.0f);
		m_overlap(sy, ones);
		sy.updateHost();
		CHECK(sy(5) == 3.0f);
		CHECK(used(m_overlap) == skepu::Backend::Type::Metal);

		// the strict mode makes the fallback an error
		setenv("SKEPU_STRICT_BACKEND", "1", 1);
		CHECK_THROWS(m_dsq(dy, dx));
		CHECK_NOTHROW(m_affine(y, x));
		unsetenv("SKEPU_STRICT_BACKEND");
	}
}

TEST_CASE("A chain of Map and Reduce calls on the device")
{
	chain();
}

TEST_CASE("The host waits for the device when it reads or writes a container")
{
	host_access_after_asynchronous_calls();
}

TEST_CASE("Calls on parts of vectors, by iterators")
{
	sub_ranges();
}

TEST_CASE("Reductions of vectors of any size")
{
	sizes_of_reductions();
}

TEST_CASE("A reduction where the threads without elements must not contribute")
{
	maximum_of_negative_numbers();
}

TEST_CASE("A Map of integers")
{
	int_map();
}

TEST_CASE("Vectors on memory that is not theirs, unaligned")
{
	memory_that_the_vector_does_not_own();
}

TEST_CASE("Calls on the device and on the host in the same chain")
{
	mixing_with_other_backends();
}

TEST_CASE("Containers that are moved, swapped and reallocated after device calls")
{
	moving_and_swapping();
}

TEST_CASE("Calls that the backend does not handle are errors, except in double precision")
{
	calls_the_backend_does_not_handle();
}

// a copy that a launch only read is not newer than its memory: a wait must not overwrite what the host wrote
TEST_CASE("The host writes a container that a finished launch has read")
{
	const size_t n = 1000;
	skepu::Vector<float> x(n, 1.0f), y(n);
	m_affine.setBackend(metal); m_element.setBackend(metal); m_overlap.setBackend(metal); s_plus.setBackend(metal); r_plus.setBackend(metal);
	m_overlap.setOverlap(1);

	// without a flush of x, which would wait for the launch and clear its state
	auto written = [&](float value)
	{
		x.getAddress()[7] = value;
		x.invalidateDeviceData();
		return x(7) == value;
	};
	m_affine(y, x);   y.flush(); CHECK(written(2.0f));
	m_element(y, x);  y.flush(); CHECK(y(7) == 2.0f); CHECK(written(4.0f));
	m_overlap(y, x);  y.flush(); CHECK(y(7) == 6.0f); CHECK(written(5.0f));
	s_plus(y, x);     y.flush(); CHECK(y(7) == 12.0f); CHECK(written(6.0f));
	CHECK((float)r_plus(x) == (float)(n + 5)); CHECK(written(8.0f));
	m_affine(y, x);   y.flush(); CHECK(y(7) == 17.0f);

	CHECK(used(m_element) == skepu::Backend::Type::Metal);
	CHECK(used(m_overlap) == skepu::Backend::Type::Metal);
	CHECK(used(s_plus) == skepu::Backend::Type::Metal);
}

