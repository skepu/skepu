#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <skepu-lib/util.hpp>
#include <limits>
#include <test_helper_automatic_setup.hpp>

// ======== indirect ========
namespace indirect
{
float sq_plus(float x, float y)
{
	return skepu::util::square(x) + y;
}

float bigger_square(float a, float b)
{
	return skepu::util::max(skepu::util::square(a), skepu::util::square(b));
}

int mixed(int a, float b)
{
	return skepu::util::add(a, b) > 5 ? skepu::util::mul(a, 2) : skepu::util::negate(a);
}

float explicit_args(float a, float b)
{
	return skepu::util::add<float>(skepu::util::mul<float>(a, a), skepu::util::sub<float>(b, 1.f));
}

float window(skepu::Region1D<float> r, float scale)
{
	return skepu::util::mul(skepu::util::add<float>(r(-1), r(1)), scale);
}

int scan_max(int a, int b)
{
	return skepu::util::max<int>(a, b);
}

int scan_add(int a, int b)
{
	return skepu::util::add(a, b);
}

float outer(float v, float h)
{
	return skepu::util::sub(skepu::util::mul(v, h), skepu::util::square(h));
}

int pool_max(skepu::Pool1D<int> p)
{
	int m = p(0);
	for (int i = 1; i < p.si; ++i)
		m = skepu::util::max(m, p(i));
	return m;
}

float square_index(skepu::Index1D i)
{
	return skepu::util::square((float)i.i);
}

auto explicit_map = skepu::Map<2>(explicit_args);
auto window_overlap = skepu::MapOverlap(window);
auto max_scan = skepu::Scan(scan_max);
auto add_scan = skepu::Scan(scan_add);
auto max_reduce = skepu::Reduce(scan_max);
auto outer_pairs = skepu::MapPairs<1, 1>(outer);
auto pool_maxima = skepu::MapPool(pool_max);
auto squares = skepu::Map<0>(square_index);
auto sq_plus_map = skepu::Map<2>(sq_plus);
auto bigger_map = skepu::Map<2>(bigger_square);
auto mixed_map = skepu::Map<2>(mixed);
auto sum_sq = skepu::MapReduce<1>([](float x) { return skepu::util::square(x); }, skepu::util::add<float>);

TEST_CASE("indirect: util functions called from a user function", "[skip-hybrid]")
{
	constexpr size_t size{100};
	skepu::Vector<float> a(size, 3.f), b(size, -4.f), r(size);
	sq_plus_map(r, a, b);
	r.flush();
	CHECK(r(0) == 5.f);
	bigger_map(r, a, b);
	r.flush();
	CHECK(r(0) == 16.f);

	skepu::Vector<int> i(size, 4), ri(size);
	skepu::Vector<float> f(size, 2.5f);
	mixed_map(ri, i, f);
	ri.flush();
	CHECK(ri(0) == 8);

	const float total = sum_sq(a);
	CHECK(total == 900.f);

	// template arguments given explicitly inside a user function
	explicit_map(r, a, b);
	r.flush();
	CHECK(r(0) == 4.f);

	skepu::Vector<float> w(size, 3.f), rw(size);
	window_overlap.setOverlap(1);
	window_overlap.setEdgeMode(skepu::Edge::Duplicate);
	window_overlap(rw, w, 0.5f);
	rw.flush();
	CHECK(rw(0) == 3.f);
	CHECK(rw(50) == 3.f);

	// Scan and Reduce with a user function that calls util
	skepu::Vector<int> ones(size, 1), pre(size);
	add_scan.setScanMode(skepu::ScanMode::Inclusive);
	add_scan(pre, ones);
	pre.flush();
	CHECK(pre(0) == 1);
	CHECK(pre(size - 1) == (int)size);

	skepu::Vector<int> ramp(size), running_max(size);
	for (size_t k = 0; k < size; ++k)
		ramp(k) = (int)((k * 7) % 13);
	max_scan.setScanMode(skepu::ScanMode::Inclusive);
	max_scan(running_max, ramp);
	running_max.flush();
	CHECK(running_max(size - 1) == 12);
	const int largest = max_reduce(ramp);
	CHECK(largest == 12);

	skepu::Vector<float> v(4, 2.f), h(3, 5.f);
	skepu::Matrix<float> pairs(4, 3);
	outer_pairs(pairs, v, h);
	pairs.flush();
	CHECK(pairs(1, 2) == -15.f);

	const size_t n = 50;
	skepu::Vector<int> in(n), pooled(n - 2);
	for (size_t k = 0; k < n; ++k)
		in(k) = (int)((k * k) % 17);
	pool_maxima.setPoolSize(3);
	pool_maxima.setStride(1);
	pool_maxima(pooled, in);
	pooled.flush();
	for (size_t k = 0; k + 2 < n; ++k)
		CHECK(pooled(k) == std::max({in(k), in(k + 1), in(k + 2)}));

	skepu::Vector<float> gen(size);
	squares(gen);
	gen.flush();
	CHECK(gen(7) == 49.f);
}
}

// ======== predicates ========
namespace predicates
{
auto equal_map = skepu::Map(skepu::util::equal<int>);
auto not_equal_map = skepu::Map(skepu::util::not_equal<int>);
auto less_map = skepu::Map(skepu::util::less<int>);
auto less_equal_map = skepu::Map(skepu::util::less_equal<int>);
auto greater_map = skepu::Map(skepu::util::greater<int>);
auto greater_equal_map = skepu::Map(skepu::util::greater_equal<int>);

auto greater_than = skepu::Map<1>(skepu::util::greater<float, float>);
auto less_than_mixed = skepu::Map(skepu::util::less<float, int>);

auto zero_map = skepu::Map(skepu::util::is_zero<float>);
auto nonzero_map = skepu::Map(skepu::util::is_nonzero<float>);
auto positive_map = skepu::Map(skepu::util::is_positive<float>);
auto negative_map = skepu::Map(skepu::util::is_negative<float>);
auto nan_map = skepu::Map(skepu::util::is_nan<float>);
auto finite_map = skepu::Map(skepu::util::is_finite<float>);

auto range_map = skepu::Map<1>(skepu::util::in_range<float, float>);
auto close_map = skepu::Map<2>(skepu::util::is_close<float, float>);
auto close_same = skepu::Map<3>(skepu::util::is_close<float>);

auto not_map = skepu::Map(skepu::util::logical_not<int>);
auto any_of = skepu::Reduce(skepu::util::logical_or<int>);
auto all_of = skepu::Reduce(skepu::util::logical_and<int>);
auto count_positive = skepu::MapReduce<1>(skepu::util::is_positive<float>, skepu::util::add<int>);

TEST_CASE("predicates: util comparisons")
{
	constexpr size_t n = 12;
	skepu::Vector<int> a(n), b(n, 2), r(n);
	for (size_t i = 0; i < n; ++i)
		a(i) = (int)(i % 4);

	equal_map(r, a, b);
	r.flush();
	for (size_t i = 0; i < n; ++i) CHECK(r(i) == (a(i) == 2));
	not_equal_map(r, a, b);
	r.flush();
	for (size_t i = 0; i < n; ++i) CHECK(r(i) == (a(i) != 2));
	less_map(r, a, b);
	r.flush();
	for (size_t i = 0; i < n; ++i) CHECK(r(i) == (a(i) < 2));
	less_equal_map(r, a, b);
	r.flush();
	for (size_t i = 0; i < n; ++i) CHECK(r(i) == (a(i) <= 2));
	greater_map(r, a, b);
	r.flush();
	for (size_t i = 0; i < n; ++i) CHECK(r(i) == (a(i) > 2));
	greater_equal_map(r, a, b);
	r.flush();
	for (size_t i = 0; i < n; ++i) CHECK(r(i) == (a(i) >= 2));
}

TEST_CASE("predicates: util comparisons with a uniform and with operands of different types")
{
	constexpr size_t n = 8;
	skepu::Vector<float> a(n);
	skepu::Vector<int> bound(n, 3), r(n);
	for (size_t i = 0; i < n; ++i)
		a(i) = (float)i + 0.5f;

	greater_than(r, a, 3.f);
	r.flush();
	for (size_t i = 0; i < n; ++i) CHECK(r(i) == (a(i) > 3.f));

	less_than_mixed(r, a, bound);
	r.flush();
	for (size_t i = 0; i < n; ++i) CHECK(r(i) == (a(i) < 3));
}

TEST_CASE("predicates: util unary predicates")
{
	const float nan = std::numeric_limits<float>::quiet_NaN();
	const float inf = std::numeric_limits<float>::infinity();
	const std::vector<float> values{0.f, -1.f, 2.f, nan, inf, -inf, 1e-30f};
	skepu::Vector<float> v(values.size());
	for (size_t i = 0; i < values.size(); ++i)
		v(i) = values[i];
	skepu::Vector<int> r(values.size());

	zero_map(r, v);
	r.flush();
	for (size_t i = 0; i < values.size(); ++i) CHECK(r(i) == (values[i] == 0));
	nonzero_map(r, v);
	r.flush();
	for (size_t i = 0; i < values.size(); ++i) CHECK(r(i) == (values[i] != 0));
	positive_map(r, v);
	r.flush();
	for (size_t i = 0; i < values.size(); ++i) CHECK(r(i) == (values[i] > 0));
	negative_map(r, v);
	r.flush();
	for (size_t i = 0; i < values.size(); ++i) CHECK(r(i) == (values[i] < 0));
	nan_map(r, v);
	r.flush();
	for (size_t i = 0; i < values.size(); ++i) CHECK(r(i) == (values[i] != values[i]));
	finite_map(r, v);
	r.flush();
	for (size_t i = 0; i < values.size(); ++i) CHECK(r(i) == (i != 3 && i != 4 && i != 5));
}

TEST_CASE("predicates: util in_range and is_close")
{
	skepu::Vector<float> v(6), r_in(6);
	skepu::Vector<int> r(6);
	const float xs[] = {-1.f, 0.f, 0.5f, 1.f, 1.0001f, 7.f};
	for (size_t i = 0; i < 6; ++i)
		v(i) = xs[i];
	range_map(r, v, 0.f, 1.f);
	r.flush();
	const int in_expected[] = {0, 1, 1, 1, 0, 0};
	for (size_t i = 0; i < 6; ++i) CHECK(r(i) == in_expected[i]);

	skepu::Vector<float> a(5), b(5);
	const float av[] = {1.f, 1000.f, 1000.f, 0.f, -5.f};
	const float bv[] = {1.0005f, 1000.5f, 1002.f, 0.01f, -5.001f};
	for (size_t i = 0; i < 5; ++i)
	{
		a(i) = av[i];
		b(i) = bv[i];
	}
	skepu::Vector<int> c(5);
	const int close_expected[] = {1, 1, 0, 0, 1};
	close_map(c, a, b, 1e-3f);
	c.flush();
	for (size_t i = 0; i < 5; ++i) CHECK(c(i) == close_expected[i]);

	skepu::Vector<float> tol(5, 1e-3f);
	close_same(c, a, b, tol);
	c.flush();
	for (size_t i = 0; i < 5; ++i) CHECK(c(i) == close_expected[i]);
}

TEST_CASE("predicates: util logical functions and counting")
{
	constexpr size_t n = 20;
	skepu::Vector<int> none(n, 0), some(n, 0), every(n, 1), r(n);
	some(7) = 1;

	all_of.setStartValue(1);
	const int any_none = any_of(none), any_some = any_of(some), all_some = all_of(some), all_every = all_of(every);
	CHECK(any_none == 0);
	CHECK(any_some == 1);
	CHECK(all_some == 0);
	CHECK(all_every == 1);

	not_map(r, some);
	r.flush();
	for (size_t i = 0; i < n; ++i) CHECK(r(i) == (i != 7));

	skepu::Vector<float> v(n);
	for (size_t i = 0; i < n; ++i)
		v(i) = (float)i - 4.5f;
	const int positives = count_positive(v);
	CHECK(positives == 15);
}
}

// ======== numeric ========
namespace numeric
{
auto abs_float = skepu::Map(skepu::util::abs<float>);
auto abs_int = skepu::Map(skepu::util::abs<int>);
auto absdiff_unsigned = skepu::Map(skepu::util::absdiff<unsigned>);
auto absdiff_float = skepu::Map(skepu::util::absdiff<float>);
auto absdiff_uniform = skepu::Map<1>(skepu::util::absdiff<float, float>);
auto sqdiff_float = skepu::Map(skepu::util::squared_difference<float>);
auto sqdiff_mixed = skepu::Map(skepu::util::squared_difference<float, int>);
auto clamp_float = skepu::Map<3>(skepu::util::clamp<float>);
auto clamp_uniform = skepu::Map<1>(skepu::util::clamp<float, float>);
auto clamp_int = skepu::Map<1>(skepu::util::clamp<int, int>);
auto lerp_float = skepu::Map<3>(skepu::util::lerp<float>);
auto lerp_uniform = skepu::Map<2>(skepu::util::lerp<float, float>);
auto muladd_float = skepu::Map<3>(skepu::util::muladd<float>);
auto muladd_uniform = skepu::Map<1>(skepu::util::muladd<float, float>);
auto sum_sqdiff = skepu::MapReduce<2>(skepu::util::squared_difference<float>, skepu::util::add<float>);

TEST_CASE("numeric: util abs and absdiff")
{
	const float fv[] = {-3.5f, 0.f, 2.f, -0.25f, 1e6f};
	skepu::Vector<float> f(5), rf(5);
	for (size_t i = 0; i < 5; ++i) f(i) = fv[i];
	abs_float(rf, f);
	rf.flush();
	for (size_t i = 0; i < 5; ++i) CHECK(rf(i) == std::abs(fv[i]));

	skepu::Vector<int> iv(4), ri(4);
	const int ii[] = {-7, 0, 5, -1};
	for (size_t i = 0; i < 4; ++i) iv(i) = ii[i];
	abs_int(ri, iv);
	ri.flush();
	for (size_t i = 0; i < 4; ++i) CHECK(ri(i) == std::abs(ii[i]));

	skepu::Vector<unsigned> ua(4), ub(4), ru(4);
	const unsigned au[] = {5, 2, 7, 0}, bu[] = {2, 5, 7, 3};
	for (size_t i = 0; i < 4; ++i) { ua(i) = au[i]; ub(i) = bu[i]; }
	absdiff_unsigned(ru, ua, ub);
	ru.flush();
	const unsigned expect_u[] = {3, 3, 0, 3};
	for (size_t i = 0; i < 4; ++i) CHECK(ru(i) == expect_u[i]);

	skepu::Vector<float> a(5), b(5, 1.5f), r(5);
	for (size_t i = 0; i < 5; ++i) a(i) = fv[i];
	absdiff_float(r, a, b);
	r.flush();
	for (size_t i = 0; i < 5; ++i) CHECK(r(i) == std::abs(fv[i] - 1.5f));
	absdiff_uniform(r, a, 1.5f);
	r.flush();
	for (size_t i = 0; i < 5; ++i) CHECK(r(i) == std::abs(fv[i] - 1.5f));
}

TEST_CASE("numeric: util squared_difference")
{
	skepu::Vector<float> a(4), b(4), r(4);
	skepu::Vector<int> c(4);
	const float av[] = {1.f, -2.f, 0.5f, 3.f}, bv[] = {4.f, 2.f, 0.5f, 1.f};
	for (size_t i = 0; i < 4; ++i) { a(i) = av[i]; b(i) = bv[i]; c(i) = (int)i; }
	sqdiff_float(r, a, b);
	r.flush();
	for (size_t i = 0; i < 4; ++i) CHECK(r(i) == (av[i] - bv[i]) * (av[i] - bv[i]));
	sqdiff_mixed(r, a, c);
	r.flush();
	for (size_t i = 0; i < 4; ++i) CHECK(r(i) == (av[i] - (float)i) * (av[i] - (float)i));
	const float total = sum_sqdiff(a, b);
	CHECK(total == 9.f + 16.f + 0.f + 4.f);
}

TEST_CASE("numeric: util clamp")
{
	const float xs[] = {-5.f, 0.f, 0.5f, 1.f, 9.f};
	skepu::Vector<float> x(5), lo(5, 0.f), hi(5, 1.f), r(5);
	for (size_t i = 0; i < 5; ++i) x(i) = xs[i];
	const float expected[] = {0.f, 0.f, 0.5f, 1.f, 1.f};
	clamp_float(r, x, lo, hi);
	r.flush();
	for (size_t i = 0; i < 5; ++i) CHECK(r(i) == expected[i]);
	clamp_uniform(r, x, 0.f, 1.f);
	r.flush();
	for (size_t i = 0; i < 5; ++i) CHECK(r(i) == expected[i]);

	skepu::Vector<int> xi(4), ri(4);
	const int is[] = {-3, 2, 5, 11};
	for (size_t i = 0; i < 4; ++i) xi(i) = is[i];
	clamp_int(ri, xi, 0, 5);
	ri.flush();
	const int expected_i[] = {0, 2, 5, 5};
	for (size_t i = 0; i < 4; ++i) CHECK(ri(i) == expected_i[i]);
}

TEST_CASE("numeric: util lerp and muladd")
{
	skepu::Vector<float> a(4), b(4), t(4), r(4);
	const float av[] = {0.f, 10.f, -2.f, 5.f}, bv[] = {10.f, 20.f, 2.f, 5.f}, tv[] = {0.f, 0.5f, 0.25f, 1.f};
	for (size_t i = 0; i < 4; ++i) { a(i) = av[i]; b(i) = bv[i]; t(i) = tv[i]; }
	lerp_float(r, a, b, t);
	r.flush();
	for (size_t i = 0; i < 4; ++i) CHECK(r(i) == av[i] + tv[i] * (bv[i] - av[i]));
	lerp_uniform(r, a, b, 0.5f);
	r.flush();
	for (size_t i = 0; i < 4; ++i) CHECK(r(i) == av[i] + 0.5f * (bv[i] - av[i]));

	muladd_float(r, a, b, t);
	r.flush();
	for (size_t i = 0; i < 4; ++i) CHECK(r(i) == av[i] * bv[i] + tv[i]);
	muladd_uniform(r, a, 2.f, 1.f);
	r.flush();
	for (size_t i = 0; i < 4; ++i) CHECK(r(i) == av[i] * 2.f + 1.f);
}
}
