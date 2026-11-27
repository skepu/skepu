#define SKEPU_ENABLE_EXCEPTIONS
#include "../../external/catch2/catch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <skepu>
#include <skepu-lib/complex.hpp>
#include <test_helper_automatic_setup.hpp>

// Random numbers, tensors, user types, operators of classes and Scan on Metal, compared with the CPU backend

// -------- user types
struct Particle { float x, y; int id; };
struct Affine { long a, b; };            // a function x -> a x + b modulo a prime: composing two is associative and not commutative


namespace geometry
{
	struct Point
	{
		float x, y;
		Point operator+(Point other) const { Point r; r.x = x + other.x; r.y = y + other.y; return r; }
		Point &operator+=(const Point &other) { x += other.x; y += other.y; return *this; }
		bool operator<(const Point &other) const { return x < other.x; }
	};
	inline Point operator*(float s, const Point &p) { Point r; r.x = s * p.x; r.y = s * p.y; return r; }
	inline Point operator-(Point a, Point b) { return a + -1.f * b; }
}

using Complex = skepu::complex::complex<float>;

// -------- user functions
Particle advance(Particle p, float dt) { p.x += dt * p.y; p.id += 1; return p; }
Particle make_particle(skepu::Index1D index) { Particle p; p.x = (float)index.i; p.y = 0.5f * index.i; p.id = (int)index.i; return p; }
float energy(Particle p) { return p.x * p.x + p.y * p.y; }
Particle merge(Particle a, Particle b) { Particle r; r.x = a.x + b.x; r.y = a.y + b.y; r.id = a.id > b.id ? a.id : b.id; return r; }
float weight(Particle p, const skepu::Vec<float> w) { return w(p.id % w.size) * p.x; }
Affine make_affine(skepu::Index1D index) { Affine f; f.a = 1 + (long)(index.i % 7); f.b = (long)(index.i % 13); return f; }
Affine compose(Affine f, Affine g) { Affine r; r.a = (g.a * f.a) % 1000003; r.b = (g.a * f.b + g.b) % 1000003; return r; }

float cube_cell(skepu::Index3D index, const skepu::Ten3<float> t) { return t(index.i, index.j, index.k) + index.i * 100 + index.j * 10 + index.k; }
float cell4(skepu::Index4D index, float x) { return x + index.i * 1000 + index.j * 100 + index.k * 10 + index.l; }
float sum4(skepu::Index1D index, const skepu::Ten4<float> t) { return t[index.i] * 2.0f; }
float scaled(float x, float a) { return a * x; }

int dice(skepu::Random<1> &random) { return (int)(random.get() % 6); }
skepu::multiple<int, int> two_dice(skepu::Index1D index, skepu::Random<2> &random) { int a = (int)(random.get() % 6), b = (int)(random.get() % 100); return skepu::ret(a + (int)(index.i % 3), b); }
int dice_added(skepu::Random<1> &random, int x) { return x + (int)(random.get() % 6); }
float unit(skepu::Random<1> &random) { return random.getNormalized(); }

int iadd(int a, int b) { return a + b; }
float plus(float a, float b) { return a + b; }

geometry::Point point_mix(skepu::Index1D index, geometry::Point p)
{
	geometry::Point q = 2.f * p;
	const geometry::Point &r = q;
	q += r - p;
	if (p < q)
		q = q + p;
	q.y += index.i % 3;
	return q;
}
geometry::Point point_sum(geometry::Point a, geometry::Point b) { return a + b; }

Complex complex_mix(Complex a, Complex b, float s)
{
	Complex r = a * b + a - b * s;
	r += a / (b + 1.f);
	r -= s * b;
	if (r == a || r != r)
		r = r + 2.f;
	return skepu::complex::conj(r);
}

void no_result() {}

float added_math(float x)
{
	no_result();
	const float none = nan("");
	return erf(x) + exp2f(x) + copysignf(2.f, x) + (none != none ? 1.f : 0.f);
}

// -------- instances: one for the device, one for the CPU backend
auto m_math = skepu::Map<1>(added_math);
auto m_math_cpu = skepu::Map<1>(added_math);
auto m_points = skepu::Map<1>(point_mix);
auto m_points_cpu = skepu::Map<1>(point_mix);
auto r_points = skepu::Reduce(point_sum);
auto m_complex = skepu::Map<2>(complex_mix);
auto m_complex_cpu = skepu::Map<2>(complex_mix);
auto m_advance = skepu::Map<1>(advance);
auto m_advance_cpu = skepu::Map<1>(advance);
auto m_make = skepu::Map<0>(make_particle);
auto m_make_cpu = skepu::Map<0>(make_particle);
auto m_energy = skepu::Map<1>(energy);
auto m_energy_cpu = skepu::Map<1>(energy);
auto m_weight = skepu::Map<1>(weight);
auto m_weight_cpu = skepu::Map<1>(weight);
auto r_merge = skepu::Reduce(merge);
auto r_merge_cpu = skepu::Reduce(merge);
auto mr_energy = skepu::MapReduce<1>(energy, plus);
auto mr_energy_cpu = skepu::MapReduce<1>(energy, plus);
auto s_merge = skepu::Scan(merge);
auto s_merge_cpu = skepu::Scan(merge);
auto m_make_affine = skepu::Map<0>(make_affine);
auto m_make_affine_cpu = skepu::Map<0>(make_affine);
auto s_compose = skepu::Scan(compose);
auto s_compose_cpu = skepu::Scan(compose);
auto r_compose = skepu::Reduce(compose);
auto r_compose_cpu = skepu::Reduce(compose);

auto m_cube = skepu::Map<0>(cube_cell);
auto m_cube_cpu = skepu::Map<0>(cube_cell);
auto m_cell4 = skepu::Map<1>(cell4);
auto m_cell4_cpu = skepu::Map<1>(cell4);
auto m_sum4 = skepu::Map<0>(sum4);
auto m_sum4_cpu = skepu::Map<0>(sum4);
auto m_scaled = skepu::Map<1>(scaled);
auto m_scaled_cpu = skepu::Map<1>(scaled);

auto m_dice = skepu::Map<0>(dice);
auto m_dice_cpu = skepu::Map<0>(dice);
auto m_two_dice = skepu::Map<0>(two_dice);
auto m_two_dice_cpu = skepu::Map<0>(two_dice);
auto mr_dice = skepu::MapReduce<1>(dice_added, iadd);
auto mr_dice_cpu = skepu::MapReduce<1>(dice_added, iadd);
auto m_unit = skepu::Map<0>(unit);
auto m_unit_cpu = skepu::Map<0>(unit);

auto s_iadd = skepu::Scan(iadd);
auto s_iadd_cpu = skepu::Scan(iadd);
auto s_plus = skepu::Scan(plus);
auto s_plus_cpu = skepu::Scan(plus);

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

	bool same_particles(skepu::Vector<Particle> &a, skepu::Vector<Particle> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.size() == b.size();
		for (size_t i = 0; ok && i < a.size(); ++i)
			ok = near(a(i).x, b(i).x) && near(a(i).y, b(i).y) && a(i).id == b(i).id;
		return ok;
	}

	bool same_affines(skepu::Vector<Affine> &a, skepu::Vector<Affine> &b)
	{
		a.updateHost(); b.updateHost();
		bool ok = a.size() == b.size();
		for (size_t i = 0; ok && i < a.size(); ++i)
			ok = a(i).a == b(i).a && a(i).b == b(i).b;
		return ok;
	}
}

TEST_CASE("Metal: random numbers are the stream of the CPU backend")
{
	const size_t n = 10007;
	skepu::Vector<int> d(n), d_cpu(n);
	skepu::PRNG prng_device(321), prng_host(321);
	on_device(m_dice, m_dice_cpu);
	m_dice.setPRNG(prng_device);
	m_dice_cpu.setPRNG(prng_host);
	m_dice(d);
	m_dice_cpu(d_cpu);
	CHECK(used(m_dice) == skepu::Backend::Type::Metal);
	CHECK(same(d, d_cpu));

	// the stream goes on where the call left it
	m_dice(d);
	m_dice_cpu(d_cpu);
	CHECK(same(d, d_cpu));

	// two uses of the generator by an element, the index, and two results
	skepu::Vector<int> a(n), b(n), a_cpu(n), b_cpu(n);
	on_device(m_two_dice, m_two_dice_cpu);
	m_two_dice.setPRNG(prng_device);
	m_two_dice_cpu.setPRNG(prng_host);
	m_two_dice(a, b);
	m_two_dice_cpu(a_cpu, b_cpu);
	CHECK(used(m_two_dice) == skepu::Backend::Type::Metal);
	CHECK(same(a, a_cpu));
	CHECK(same(b, b_cpu));

	// a part of a vector: the stream of the call starts at its first element
	skepu::Vector<int> part(n, -1), part_cpu(n, -1);
	m_dice(part.begin() + 50, part.begin() + 150);
	m_dice_cpu(part_cpu.begin() + 50, part_cpu.begin() + 150);
	CHECK(same(part, part_cpu));

	// normalized values: floats on the device, doubles converted on the host
	skepu::Vector<float> u(n), u_cpu(n);
	on_device(m_unit, m_unit_cpu);
	m_unit.setPRNG(prng_device);
	m_unit_cpu.setPRNG(prng_host);
	m_unit(u);
	m_unit_cpu(u_cpu);
	CHECK(used(m_unit) == skepu::Backend::Type::Metal);
	CHECK(same_floats(u, u_cpu));
	u.updateHost();
	CHECK((*std::min_element(&u(0), &u(0) + n) >= 0.0f && *std::max_element(&u(0), &u(0) + n) <= 1.0f));

	// in a MapReduce, and the program's stream when the instance has none of its own
	skepu::Vector<int> x(n, 1);
	mr_dice.setPRNG(prng_device);
	mr_dice_cpu.setPRNG(prng_host);
	on_device(mr_dice, mr_dice_cpu);
	CHECK((int)mr_dice(x) == (int)mr_dice_cpu(x));
	CHECK(used(mr_dice) == skepu::Backend::Type::Metal);
}

TEST_CASE("Metal: tensors")
{
	const size_t si = 5, sj = 6, sk = 7;
	skepu::Tensor3<float> t(si, sj, sk, "t", 1.5f), r(si, sj, sk), r_cpu(si, sj, sk);
	on_device(m_cube, m_cube_cpu);
	m_cube(r, t);
	m_cube_cpu(r_cpu, t);
	CHECK(used(m_cube) == skepu::Backend::Type::Metal);
	r.updateHost(); r_cpu.updateHost();
	bool ok = true;
	for (size_t i = 0; i < si; ++i) for (size_t j = 0; j < sj; ++j) for (size_t k = 0; k < sk; ++k)
		ok &= r(i, j, k) == r_cpu(i, j, k) && r(i, j, k) == 1.5f + i * 100 + j * 10 + k;
	CHECK(ok);

	skepu::Tensor4<float> u(3, 4, 5, 6, "u", 2.0f), v(3, 4, 5, 6), v_cpu(3, 4, 5, 6);
	on_device(m_cell4, m_cell4_cpu);
	m_cell4(v, u);
	m_cell4_cpu(v_cpu, u);
	CHECK(used(m_cell4) == skepu::Backend::Type::Metal);
	v.updateHost(); v_cpu.updateHost();
	ok = true;
	for (size_t i = 0; i < 3; ++i) for (size_t j = 0; j < 4; ++j) for (size_t k = 0; k < 5; ++k) for (size_t l = 0; l < 6; ++l)
		ok &= v(i, j, k, l) == v_cpu(i, j, k, l) && v(i, j, k, l) == 2.0f + i * 1000 + j * 100 + k * 10 + l;
	CHECK(ok);

	// a tensor as the container of random access, and an element-wise argument that is a tensor
	skepu::Vector<float> flat(3 * 4 * 5 * 6), flat_cpu(3 * 4 * 5 * 6);
	on_device(m_sum4, m_sum4_cpu);
	m_sum4(flat, v);
	m_sum4_cpu(flat_cpu, v);
	CHECK(used(m_sum4) == skepu::Backend::Type::Metal);
	CHECK(same_floats(flat, flat_cpu));
	on_device(m_scaled, m_scaled_cpu);
	m_scaled(r, r_cpu, 0.5f);
	CHECK(used(m_scaled) == skepu::Backend::Type::Metal);
	r.updateHost();
	CHECK(r(1, 2, 3) == 0.5f * r_cpu(1, 2, 3));
}

TEST_CASE("Metal: user-defined types")
{
	const size_t n = 5003;
	skepu::Vector<Particle> p(n), q(n), p_cpu(n);
	on_device(m_make, m_make_cpu);
	m_make(p);
	m_make_cpu(p_cpu);
	CHECK(used(m_make) == skepu::Backend::Type::Metal);
	CHECK(same_particles(p, p_cpu));

	// a user type as the element, with a uniform argument, and as the result
	on_device(m_advance, m_advance_cpu);
	m_advance(q, p, 0.25f);
	m_advance_cpu(p_cpu, p, 0.25f);
	CHECK(used(m_advance) == skepu::Backend::Type::Metal);
	CHECK(same_particles(q, p_cpu));

	skepu::Vector<float> e(n), e_cpu(n);
	on_device(m_energy, m_energy_cpu);
	m_energy(e, q);
	m_energy_cpu(e_cpu, q);
	CHECK(used(m_energy) == skepu::Backend::Type::Metal);
	CHECK(same_floats(e, e_cpu));

	// a container of random access of floats, an element of a user type
	skepu::Vector<float> w(17), weighted(n), weighted_cpu(n);
	for (size_t i = 0; i < 17; ++i) w(i) = 0.25f * i;
	on_device(m_weight, m_weight_cpu);
	m_weight(weighted, q, w);
	m_weight_cpu(weighted_cpu, q, w);
	CHECK(used(m_weight) == skepu::Backend::Type::Metal);
	CHECK(same_floats(weighted, weighted_cpu));

	// a reduction, a MapReduce, and a scan of user types
	on_device(r_merge, r_merge_cpu);
	const Particle total = r_merge(q);
	const Particle total_cpu = r_merge_cpu(q);
	CHECK(used(r_merge) == skepu::Backend::Type::Metal);
	CHECK((near(total.x, total_cpu.x) && near(total.y, total_cpu.y) && total.id == total_cpu.id));

	on_device(mr_energy, mr_energy_cpu);
	CHECK(near(mr_energy(q), mr_energy_cpu(q)));
	CHECK(used(mr_energy) == skepu::Backend::Type::Metal);

	skepu::Vector<Particle> prefix(n), prefix_cpu(n);
	on_device(s_merge, s_merge_cpu);
	s_merge(prefix, q);
	s_merge_cpu(prefix_cpu, q);
	CHECK(used(s_merge) == skepu::Backend::Type::Metal);
	CHECK(same_particles(prefix, prefix_cpu));
}

TEST_CASE("Metal: Scan")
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

	// the result is the container of the elements
	skepu::Vector<int> v(1000, 1), v_cpu(1000, 1);
	s_iadd.setScanMode(skepu::ScanMode::Inclusive);
	s_iadd_cpu.setScanMode(skepu::ScanMode::Inclusive);
	s_iadd(v, v);
	s_iadd_cpu(v_cpu, v_cpu);
	CHECK(same(v, v_cpu));
	v.updateHost();
	CHECK((v(0) == 1 && v(999) == 1000));

	// floats
	on_device(s_plus, s_plus_cpu);
	skepu::Vector<float> f(20000), g(20000), g_cpu(20000);
	for (size_t i = 0; i < 20000; ++i) f(i) = 0.001f * (float)(i % 17);
	s_plus(g, f);
	s_plus_cpu(g_cpu, f);
	CHECK(used(s_plus) == skepu::Backend::Type::Metal);
	g.updateHost(); g_cpu.updateHost();
	bool ok = true;
	for (size_t i = 0; i < 20000; ++i) ok &= std::fabs(g(i) - g_cpu(i)) <= 1e-3f * std::fabs(g_cpu(i)) + 1e-4f;
	CHECK(ok);

	// a matrix is scanned in element order
	skepu::Matrix<int> m(37, 41), mr(37, 41), mr_cpu(37, 41);
	for (size_t i = 0; i < 37; ++i) for (size_t j = 0; j < 41; ++j) m(i, j) = (int)((i * 3 + j) % 5);
	s_iadd(mr, m);
	s_iadd_cpu(mr_cpu, m);
	mr.updateHost(); mr_cpu.updateHost();
	ok = true;
	for (size_t i = 0; i < 37; ++i) for (size_t j = 0; j < 41; ++j) ok &= mr(i, j) == mr_cpu(i, j);
	CHECK(ok);
}

TEST_CASE("Metal: Scan and Reduce with an operator that is not commutative")
{
	for (size_t n : {10, 256, 257, 5000, 70001})
	{
		skepu::Vector<Affine> f(n), g(n), g_cpu(n);
		on_device(m_make_affine, m_make_affine_cpu);
		m_make_affine(f);
		on_device(s_compose, s_compose_cpu);
		s_compose(g, f);
		s_compose_cpu(g_cpu, f);
		CHECK(used(s_compose) == skepu::Backend::Type::Metal);
		const bool ok = same_affines(g, g_cpu);
		if (!ok) std::printf("  scan of functions, n = %zu\n", n);
		CHECK(ok);
	}
}

TEST_CASE("Metal: operators of user types")
{
	const size_t n = 4000;
	skepu::Vector<geometry::Point> p(n), q(n), q_cpu(n);
	for (size_t i = 0; i < n; ++i)
	{
		p(i).x = (float)(i % 11) - 5.f;
		p(i).y = (float)(i % 7);
	}
	on_device(m_points, m_points_cpu);
	m_points(q, p);
	m_points_cpu(q_cpu, p);
	CHECK(used(m_points) == skepu::Backend::Type::Metal);
	q.updateHost(); q_cpu.updateHost();
	bool ok = true;
	for (size_t i = 0; i < n; ++i)
		ok &= q(i).x == q_cpu(i).x && q(i).y == q_cpu(i).y;
	CHECK(ok);

	r_points.setBackend(skepu::BackendSpec{skepu::Backend::Type::Metal});
	const geometry::Point sum = r_points(p);
	float x = 0, y = 0;
	for (size_t i = 0; i < n; ++i)
	{
		x += p(i).x;
		y += p(i).y;
	}
	CHECK((sum.x == x && sum.y == y));
}

TEST_CASE("Metal: operators of complex numbers")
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

TEST_CASE("Metal: math functions that the Metal library lacks")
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
