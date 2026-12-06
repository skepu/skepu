#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <skepu-lib/complex.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <scoped_env.hpp>
#include <test_helper_automatic_setup.hpp>
#include <vector>

// ======== backend ========
namespace backend
{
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

		{
			ScopedEnv lenient("SKEPU_STRICT_BACKEND", nullptr);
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
		}

		// the strict mode makes the fallback an error
		ScopedEnv strict("SKEPU_STRICT_BACKEND", "1");
		CHECK_THROWS(m_dsq(dy, dx));
		CHECK_NOTHROW(m_affine(y, x));
	}
}

TEST_CASE("backend: A chain of Map and Reduce calls on the device")
{
	chain();
}

TEST_CASE("backend: The host waits for the device when it reads or writes a container")
{
	host_access_after_asynchronous_calls();
}

TEST_CASE("backend: Calls on parts of vectors, by iterators")
{
	sub_ranges();
}

TEST_CASE("backend: Reductions of vectors of any size")
{
	sizes_of_reductions();
}

TEST_CASE("backend: A reduction where the threads without elements must not contribute")
{
	maximum_of_negative_numbers();
}

TEST_CASE("backend: A Map of integers")
{
	int_map();
}

TEST_CASE("backend: Vectors on memory that is not theirs, unaligned")
{
	memory_that_the_vector_does_not_own();
}

TEST_CASE("backend: Calls on the device and on the host in the same chain")
{
	mixing_with_other_backends();
}

TEST_CASE("backend: Containers that are moved, swapped and reallocated after device calls")
{
	moving_and_swapping();
}

TEST_CASE("backend: Calls that the backend does not handle are errors, except in double precision")
{
	calls_the_backend_does_not_handle();
}

// a copy that a launch only read is not newer than its memory: a wait must not overwrite what the host wrote
TEST_CASE("backend: The host writes a container that a finished launch has read")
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
}

// ======== extended ========
namespace extended
{
// Scan at the sizes around the block sizes of the kernels, operators of complex numbers (the OpenCL code has none), and math functions that the Metal library
// lacks; compared with the CPU backend

int iadd(int a, int b) { return a + b; }

using Complex = skepu::complex::complex<float>;

Complex complex_mix(Complex a, Complex b, float s)
{
	Complex r = a * b + a - b * s;
	r += a / (b + 1.f);
	r -= s * b;
	if (r == a || r != r)
		r = r + 2.f;
	return skepu::complex::conj(r);
}

auto m_complex = skepu::Map<2>(complex_mix);
auto m_complex_cpu = skepu::Map<2>(complex_mix);

void no_result() {}

float added_math(float x)
{
	no_result();
	const float none = nan("");
	return erf(x) + exp2f(x) + copysignf(2.f, x) + (none != none ? 1.f : 0.f);
}

auto m_math = skepu::Map<1>(added_math);
auto m_math_cpu = skepu::Map<1>(added_math);
auto s_iadd = skepu::Scan(iadd);
auto s_iadd_cpu = skepu::Scan(iadd);

namespace
{
	template<typename S, typename = void> struct has_selected_spec: std::false_type {};
	template<typename S> struct has_selected_spec<S, std::void_t<decltype(std::declval<S &>().m_selected_spec)>>: std::true_type {};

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

	template<typename S, typename T> void on_device(S &device, T &host) { device.setBackend(metal); host.setBackend(cpu); }

	bool near(float a, float b) { return std::fabs(a - b) <= 2e-5f * std::fabs(b) + 1e-6f; }

	template<typename T> bool same(skepu::Vector<T> &a, skepu::Vector<T> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.size() == b.size();
		for (size_t i = 0; ok && i < a.size(); ++i)
			ok = a(i) == b(i);
		return ok;
	}

	bool same_floats(skepu::Vector<float> &a, skepu::Vector<float> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.size() == b.size();
		for (size_t i = 0; ok && i < a.size(); ++i)
			ok = near(a(i), b(i));
		return ok;
	}
}

TEST_CASE("extended: Metal: Scan")
{
	on_device(s_iadd, s_iadd_cpu);
	for (size_t n : {1, 2, 3, 255, 256, 257, 1000, 65535, 65536, 65537, 70001, 300000})
	{
		skepu::Vector<int> x(n), y(n), y_cpu(n);
		for (size_t i = 0; i < n; ++i) x(i) = (int)(i % 11) - 4;
		s_iadd.setScanMode(skepu::ScanMode::Inclusive);
		s_iadd_cpu.setScanMode(skepu::ScanMode::Inclusive);
		s_iadd(y, x);
		s_iadd_cpu(y_cpu, x);
		const bool inclusive = same(y, y_cpu);
		if (!inclusive) std::printf("  inclusive scan, n = %zu\n", n);
		CHECK(inclusive);
		CHECK(used(s_iadd) == skepu::Backend::Type::Metal);

		s_iadd.setScanMode(skepu::ScanMode::Exclusive);
		s_iadd_cpu.setScanMode(skepu::ScanMode::Exclusive);
		s_iadd.setStartValue(100);
		s_iadd_cpu.setStartValue(100);
		s_iadd(y, x);
		s_iadd_cpu(y_cpu, x);
		const bool exclusive = same(y, y_cpu);
		if (!exclusive) std::printf("  exclusive scan, n = %zu\n", n);
		CHECK(exclusive);
		s_iadd.setStartValue(0);
		s_iadd_cpu.setStartValue(0);
	}
}

TEST_CASE("extended: Metal: operators of complex numbers")
{
	const size_t n = 4000;
	skepu::Vector<Complex> a(n), b(n), c(n), c_cpu(n);
	for (size_t i = 0; i < n; ++i)
	{
		a(i) = Complex{(float)(i % 9), (float)(i % 4) - 2.f};
		b(i) = Complex{(float)(i % 5) + 1.f, (float)(i % 13)};
	}
	on_device(m_complex, m_complex_cpu);
	m_complex(c, a, b, 0.5f);
	m_complex_cpu(c_cpu, a, b, 0.5f);
	CHECK(used(m_complex) == skepu::Backend::Type::Metal);
	c.updateHost(); c_cpu.updateHost();
	bool ok = true;
	for (size_t i = 0; i < n; ++i)
		ok &= std::fabs(c(i).re - c_cpu(i).re) <= 1e-4f * std::fabs(c_cpu(i).re) + 1e-4f
			&& std::fabs(c(i).im - c_cpu(i).im) <= 1e-4f * std::fabs(c_cpu(i).im) + 1e-4f;
	CHECK(ok);
}

TEST_CASE("extended: Metal: math functions that the Metal library lacks")
{
	const size_t n = 4001;
	skepu::Vector<float> x(n), y(n), y_cpu(n);
	for (size_t i = 0; i < n; ++i)
		x(i) = ((float)i - 2000.f) / 400.f;
	on_device(m_math, m_math_cpu);
	m_math(y, x);
	m_math_cpu(y_cpu, x);
	CHECK(used(m_math) == skepu::Backend::Type::Metal);
	CHECK(same_floats(y, y_cpu));
}
}

// ======== overlap ========
namespace overlap
{
// The tiled kernel of MapOverlap 2D, forced also where it would not be chosen; compared with the CPU backend, integers exactly

struct Cell { int a; float b; };

int weighted(skepu::Region2D<int> r)
{
	int sum = 0;
	for (int i = -r.oi; i <= r.oi; ++i)
		for (int j = -r.oj; j <= r.oj; ++j)
			sum += (i + 4) * (j + 7) * r(i, j);
	return sum;
}
int five_point(skepu::Region2D<int> r) { return (r(-1, 0) + r(1, 0) + r(0, -1) + r(0, 1) + 3 * r(0, 0)) % 1000; }
float scaled_sum(skepu::Region2D<float> r, float scale, int shift) { return scale * (r(-1, -1) + r(0, 0) + r(1, 1)) + shift; }
int with_index_and_table(skepu::Index2D index, skepu::Region2D<int> r, const skepu::Mat<int> table) { return r(0, 0) + r(0, 1) + table(index.row % table.rows, index.col % table.cols) + (int)(index.row * 3 + index.col); }
skepu::multiple<int, float> two_results(skepu::Region2D<int> r) { return skepu::ret(r(-1, 0) - r(1, 0), 0.5f * r(0, -1)); }
int with_random(skepu::Random<1> random, skepu::Region2D<int> r) { return (int)(random.get() % 100) + r(0, 0); }
Cell cells(skepu::Region2D<Cell> r) { Cell c; c.a = r(-1, 0).a + r(1, 0).a; c.b = 2.0f * r(0, 0).b; return c; }


auto o_weighted = skepu::MapOverlap(weighted);
auto o_weighted_cpu = skepu::MapOverlap(weighted);
auto o_five = skepu::MapOverlap(five_point);
auto o_five_cpu = skepu::MapOverlap(five_point);
auto o_scaled = skepu::MapOverlap(scaled_sum);
auto o_scaled_cpu = skepu::MapOverlap(scaled_sum);
auto o_index = skepu::MapOverlap(with_index_and_table);
auto o_index_cpu = skepu::MapOverlap(with_index_and_table);
auto o_two = skepu::MapOverlap(two_results);
auto o_two_cpu = skepu::MapOverlap(two_results);
auto o_random = skepu::MapOverlap(with_random);
auto o_random_cpu = skepu::MapOverlap(with_random);
auto o_cells = skepu::MapOverlap(cells);
auto o_cells_cpu = skepu::MapOverlap(cells);

namespace
{
	template<typename S, typename = void> struct has_selected_spec: std::false_type {};
	template<typename S> struct has_selected_spec<S, std::void_t<decltype(std::declval<S &>().m_selected_spec)>>: std::true_type {};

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

	template<typename S, typename T> void on_device(S &device, T &host) { device.setBackend(metal); host.setBackend(cpu); }

	// The same settings for the instance of the device and the one of the CPU backend
	template<typename S, typename T, typename F> void both(S &device, T &host, F settings) { settings(device); settings(host); }

	bool near(float a, float b) { return std::fabs(a - b) <= 2e-5f * std::fabs(b) + 1e-6f; }

	template<typename T> bool same(skepu::Matrix<T> &a, skepu::Matrix<T> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.total_rows() == b.total_rows() && a.total_cols() == b.total_cols();
		for (size_t i = 0; ok && i < a.total_rows(); ++i)
			for (size_t j = 0; ok && j < a.total_cols(); ++j)
				ok = a(i, j) == b(i, j);
		return ok;
	}

	bool near_matrices(skepu::Matrix<float> &a, skepu::Matrix<float> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.total_rows() == b.total_rows() && a.total_cols() == b.total_cols();
		for (size_t i = 0; ok && i < a.total_rows(); ++i)
			for (size_t j = 0; ok && j < a.total_cols(); ++j)
				ok = near(a(i, j), b(i, j));
		return ok;
	}

	void fill(skepu::Matrix<int> &m) { for (size_t i = 0; i < m.total_rows(); ++i) for (size_t j = 0; j < m.total_cols(); ++j) m(i, j) = (int)((i * 13 + j * 7 + i * j) % 31) - 9; }
	void fill(skepu::Matrix<float> &m) { for (size_t i = 0; i < m.total_rows(); ++i) for (size_t j = 0; j < m.total_cols(); ++j) m(i, j) = (float)((i * 13 + j * 7 + i * j) % 31) * 0.25f; }

	const char *name(skepu::Edge edge)
	{
		switch (edge) { case skepu::Edge::None: return "None"; case skepu::Edge::Cyclic: return "Cyclic"; case skepu::Edge::Duplicate: return "Duplicate"; default: return "Pad"; }
	}
}

// the tiled kernel, forced also where it would not be chosen
TEST_CASE("overlap: Metal: MapOverlap 2D, the tiled kernel")
{
	ScopedEnv tiled("SKEPU_METAL_TILE", "1");
	on_device(o_weighted, o_weighted_cpu);
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad, skepu::Edge::None})
		for (std::pair<int, int> overlap : {std::pair<int, int>{1, 1}, {2, 3}, {4, 1}, {7, 7}, {12, 10}})
			for (std::pair<size_t, size_t> size : {std::pair<size_t, size_t>{31, 37}, {64, 32}, {5, 70}, {100, 9}})
			{
				const size_t rows = size.first, cols = size.second;
				const size_t extra_rows = edge == skepu::Edge::None ? 2 * overlap.first : 0, extra_cols = edge == skepu::Edge::None ? 2 * overlap.second : 0;
				skepu::Matrix<int> in(rows + extra_rows, cols + extra_cols), out(rows, cols), out_cpu(rows, cols);
				fill(in);
				both(o_weighted, o_weighted_cpu, [&](auto &s) { s.setOverlap(overlap.first, overlap.second); s.setEdgeMode(edge); s.setPad(7); });
				o_weighted(out, in);
				o_weighted_cpu(out_cpu, in);
				const bool ok = used(o_weighted) == skepu::Backend::Type::Metal && same(out, out_cpu);
				if (!ok) std::printf("  tiled: edge %s, overlap %d x %d, size %zu x %zu\n", name(edge), overlap.first, overlap.second, rows, cols);
				CHECK(ok);
			}

	// the mirror mode, and an input that is smaller than the result
	both(o_weighted, o_weighted_cpu, [&](auto &s) { s.setOverlap(3, 2); s.setEdgeMode(skepu::Edge::None); });
	{
		skepu::Matrix<int> in(45, 41), out(45, 41, -1), out_cpu(45, 41, -1);
		fill(in);
		o_weighted(out, in);
		o_weighted_cpu(out_cpu, in);
		CHECK(same(out, out_cpu));
	}
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::Cyclic, skepu::Edge::Pad})
	{
		both(o_weighted, o_weighted_cpu, [&](auto &s) { s.setOverlap(2, 2); s.setEdgeMode(edge); });
		skepu::Matrix<int> small(4, 6), big(40, 50), big_cpu(40, 50);
		fill(small);
		o_weighted(big, small);
		o_weighted_cpu(big_cpu, small);
		CHECK(same(big, big_cpu));
	}

	// the update modes, the index with a container, two results, floats with a uniform, random numbers, a user type
	on_device(o_five, o_five_cpu);
	both(o_five, o_five_cpu, [&](auto &s) { s.setOverlap(2, 2); s.setEdgeMode(skepu::Edge::Pad); s.setPad(1); s.setUpdateMode(skepu::UpdateMode::RedBlack); });
	{
		skepu::Matrix<int> grid(37, 41), grid_cpu(37, 41);
		fill(grid);
		for (size_t i = 0; i < 37; ++i) for (size_t j = 0; j < 41; ++j) grid_cpu(i, j) = grid(i, j);
		o_five(grid, grid);
		o_five_cpu(grid_cpu, grid_cpu);
		CHECK(same(grid, grid_cpu));
	}
	both(o_five, o_five_cpu, [&](auto &s) { s.setUpdateMode(skepu::UpdateMode::Normal); });

	on_device(o_index, o_index_cpu);
	both(o_index, o_index_cpu, [&](auto &s) { s.setOverlap(1, 2); s.setEdgeMode(skepu::Edge::Cyclic); });
	{
		skepu::Matrix<int> in(33, 35), table(4, 5), out(33, 35), out_cpu(33, 35);
		fill(in); fill(table);
		o_index(out, in, table);
		o_index_cpu(out_cpu, in, table);
		CHECK(same(out, out_cpu));
	}
	on_device(o_two, o_two_cpu);
	both(o_two, o_two_cpu, [&](auto &s) { s.setOverlap(1, 1); s.setEdgeMode(skepu::Edge::Duplicate); });
	{
		skepu::Matrix<int> in(40, 33), a(40, 33), a_cpu(40, 33);
		skepu::Matrix<float> b(40, 33), b_cpu(40, 33);
		fill(in);
		o_two(a, b, in);
		o_two_cpu(a_cpu, b_cpu, in);
		CHECK(same(a, a_cpu));
		CHECK(near_matrices(b, b_cpu));
	}
	on_device(o_scaled, o_scaled_cpu);
	both(o_scaled, o_scaled_cpu, [&](auto &s) { s.setOverlap(1, 1); s.setEdgeMode(skepu::Edge::Pad); s.setPad(2.5f); });
	{
		skepu::Matrix<float> in(34, 36), out(34, 36), out_cpu(34, 36);
		fill(in);
		o_scaled(out, in, 0.5f, 3);
		o_scaled_cpu(out_cpu, in, 0.5f, 3);
		CHECK(near_matrices(out, out_cpu));
	}
	on_device(o_cells, o_cells_cpu);
	both(o_cells, o_cells_cpu, [&](auto &s) { s.setOverlap(1, 1); s.setEdgeMode(skepu::Edge::Duplicate); });
	{
		skepu::Matrix<Cell> in(30, 33), out(30, 33), out_cpu(30, 33);
		for (size_t i = 0; i < 30; ++i) for (size_t j = 0; j < 33; ++j) in(i, j) = Cell{(int)(i * 3 + j), 0.5f * (float)(i + j)};
		o_cells(out, in);
		o_cells_cpu(out_cpu, in);
		out.updateHost(); out_cpu.updateHost();
		bool ok = true;
		for (size_t i = 0; i < 30; ++i) for (size_t j = 0; j < 33; ++j) ok = ok && out(i, j).a == out_cpu(i, j).a && near(out(i, j).b, out_cpu(i, j).b);
		CHECK(ok);
	}
	skepu::PRNG prng_device(23), prng_host(23);
	o_random.setPRNG(prng_device);
	o_random_cpu.setPRNG(prng_host);
	on_device(o_random, o_random_cpu);
	for (skepu::Edge edge : {skepu::Edge::Duplicate, skepu::Edge::None})
	{
		both(o_random, o_random_cpu, [&](auto &s) { s.setOverlap(2, 3); s.setEdgeMode(edge); });
		skepu::Matrix<int> in(40, 38), out(40, 38, -1), out_cpu(40, 38, -1);
		fill(in);
		o_random(out, in);
		o_random_cpu(out_cpu, in);
		CHECK(same(out, out_cpu));
	}
}
}
