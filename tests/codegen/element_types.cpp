#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <skepu-lib/util.hpp>
#include <algorithm>
#include <cmath>
#include <test_helper_automatic_setup.hpp>

// ======== skeleton_reference ========
namespace skeleton_reference
{
// Skeleton instances that are local variables and are passed by reference to function templates (a deduced type or a template
// parameter), which call them. The precompiler must replace the type of the instance, and the calls inside the templates must
// work with every backend.

int twice_plus(int a, int b) { return 2 * a + b; }
int plus(int a, int b) { return a + b; }
int pick_largest(int a, int b) { return a > b ? a : b; }
int square(int a) { return a * a; }

skepu::multiple<int, int> neighbours(skepu::Region1D<int> r)
{
	return skepu::ret(r(-1) + r(1), r(-1) - r(1));
}

template<typename Skeleton, typename... Args>
void call_with(Skeleton &skeleton, Args&&... args)
{
	skeleton(std::forward<Args>(args)...);
}

template<typename Skeleton, typename Container>
int reduce_with(Skeleton &skeleton, Container &c)
{
	return (int)skeleton(c);
}

template<typename Skeleton>
struct Wrapper
{
	explicit Wrapper(Skeleton &s): skeleton(s) {}
	template<typename... Args>
	void run(Args&&... args) { skeleton(std::forward<Args>(args)...); }
	Skeleton &skeleton;
};


TEST_CASE("skeleton_reference: Skeleton instances passed by reference to function templates", "[skip-hybrid]")
{
	const size_t size{50};
	skepu::Vector<int> a(size), b(size), r(size, 0), r2(size, 0);
	for (size_t i = 0; i < size; ++i)
	{
		a(i) = (int)i;
		b(i) = 3;
	}

	auto map = skepu::Map<2>(twice_plus);
	call_with(map, r, a, b);
	r.flush();
	for (size_t i = 0; i < size; ++i)
		CHECK(r(i) == 2 * (int)i + 3);

	auto sum = skepu::Reduce(plus);
	CHECK(reduce_with(sum, a) == (int)(size * (size - 1) / 2));

	auto mapreduce = skepu::MapReduce<1>(square, pick_largest);
	CHECK(reduce_with(mapreduce, a) == (int)((size - 1) * (size - 1)));

	// Multiple return values, and the update mode, through a wrapper object
	auto overlap = skepu::MapOverlap(neighbours);
	overlap.setOverlap(1);
	overlap.setEdgeMode(skepu::Edge::None);
	Wrapper<decltype(overlap)> wrapper(overlap);
	wrapper.run(r, r2, a);
	r.flush();
	r2.flush();
	for (size_t i = 1; i + 1 < size; ++i)
	{
		CHECK(r(i) == (int)(2 * i));
		CHECK(r2(i) == -2);
	}
}


TEST_CASE("skeleton_reference: Skeleton instances passed by reference: reductions of matrices and tensors")
{
	skepu::Matrix<int> m(8, 9, 2);
	skepu::Tensor3<int> t(4, 5, 6, "", 3);

	auto sum = skepu::Reduce(plus);
	auto largest = skepu::Reduce(pick_largest);

	CHECK(reduce_with(sum, m) == 8 * 9 * 2);
	CHECK(reduce_with(largest, m) == 2);
	CHECK(reduce_with(sum, t) == 4 * 5 * 6 * 3);
	CHECK(reduce_with(largest, t) == 3);
}
}

// ======== template_instances_types ========

namespace template_instances_types_part
{
// Skeleton instances in function templates that are instantiated with different types, so that
// each instantiation has its own user functions (and kernels). Double precision too: on an OpenCL device that does
// not have it, the skeletons with doubles run on another backend (see opencl_double_fallback.cpp).

// ---- Map with a templated user function, element types float, unsigned and int

template<typename T>
T axpy_uf(T x, T y, T a)
{
	return a * x + y;
}

template<typename T>
void axpy(skepu::Vector<T> &x, skepu::Vector<T> &y, T a)
{
	auto skel = skepu::Map<2>(axpy_uf<T>);
	skel(y, x, y, a);
}

TEST_CASE("template_instances_types: Map in a function template, three element types", "[skip-hybrid]")
{
	const size_t size{16};
	skepu::Vector<float> xf(size, 1.f), yf(size, 2.f);
	skepu::Vector<unsigned> xu(size, 1u), yu(size, 2u);
	skepu::Vector<int> xi(size, 1), yi(size, 2);

	axpy(xf, yf, 3.f);
	axpy(xu, yu, 5u);
	axpy(xi, yi, 4);

	yf.updateHost(); yu.updateHost(); yi.updateHost();
	for (size_t i = 0; i < size; ++i)
	{
		REQUIRE(yf(i) == 5.f);
		REQUIRE(yu(i) == 7u);
		REQUIRE(yi(i) == 6);
	}
}

// ---- MapReduce with two templated user functions and a type that is not the element type

template<typename T>
T prod_uf(T x, T y)
{
	return x * y;
}

template<typename T>
T sum_uf(T x, T y)
{
	return x + y;
}

template<typename T>
T dot(skepu::Vector<T> &x, skepu::Vector<T> &y)
{
	auto skel = skepu::MapReduce<2>(prod_uf<T>, sum_uf<T>);
	return skel(x, y);
}

TEST_CASE("template_instances_types: MapReduce in a function template, two element types", "[skip-hybrid]")
{
	const size_t size{10};
	skepu::Vector<float> xf(size, 2.f), yf(size, 3.f);
	skepu::Vector<int> xi(size, 4), yi(size, 5);

	REQUIRE(dot(xf, yf) == 60.f);
	REQUIRE(dot(xi, yi) == 200);
}

// ---- A non-type template parameter that selects the user function

template<int N>
int add_n_uf(int x)
{
	return x + N;
}

template<int N>
void add_n(skepu::Vector<int> &v)
{
	auto skel = skepu::Map<1>(add_n_uf<N>);
	skel(v, v);
}

TEST_CASE("template_instances_types: Map in a function template with a non-type parameter", "[skip-hybrid]")
{
	skepu::Vector<int> v(8, 0);
	add_n<1>(v);
	add_n<10>(v);
	add_n<100>(v);
	add_n<1>(v);

	v.updateHost();
	for (size_t i = 0; i < v.size(); ++i)
		REQUIRE(v(i) == 112);
}

// ---- Scan and MapOverlap

template<typename T>
T plus_uf(T a, T b)
{
	return a + b;
}

template<typename T>
void prefix_sums(skepu::Vector<T> &in, skepu::Vector<T> &out)
{
	auto skel = skepu::Scan(plus_uf<T>);
	skel.setScanMode(skepu::ScanMode::Inclusive);
	skel(out, in);
}

template<typename T>
T stencil_uf(skepu::Region1D<T> r)
{
	return r(-1) + r(0) + r(1);
}

template<typename T>
void stencil(skepu::Vector<T> &in, skepu::Vector<T> &out)
{
	auto skel = skepu::MapOverlap(stencil_uf<T>);
	skel.setOverlap(1);
	skel.setEdgeMode(skepu::Edge::Pad);
	skel.setPad(T(0));
	skel(out, in);
}

TEST_CASE("template_instances_types: Scan and MapOverlap in function templates", "[skip-hybrid]")
{
	const size_t size{8};
	skepu::Vector<float> inf(size, 1.f), outf(size);
	skepu::Vector<int> ini(size, 2), outi(size);

	prefix_sums(inf, outf);
	prefix_sums(ini, outi);
	outf.updateHost(); outi.updateHost();
	for (size_t i = 0; i < size; ++i)
	{
		REQUIRE(outf(i) == float(i + 1));
		REQUIRE(outi(i) == int(2 * (i + 1)));
	}

	skepu::Vector<float> sf(size);
	skepu::Vector<int> si(size);
	stencil(inf, sf);
	stencil(ini, si);
	sf.updateHost(); si.updateHost();
	for (size_t i = 0; i < size; ++i)
	{
		const bool edge = (i == 0 || i == size - 1);
		REQUIRE(sf(i) == (edge ? 2.f : 3.f));
		REQUIRE(si(i) == (edge ? 4 : 6));
	}
}

// ---- A template that calls another template: the inner skeleton is instantiated from two places

template<typename T>
void twice(skepu::Vector<T> &x, skepu::Vector<T> &y, T a)
{
	axpy(x, y, a);
	axpy(x, y, a);
}

TEST_CASE("template_instances_types: Nested function templates", "[skip-hybrid]")
{
	skepu::Vector<float> xf(4, 1.f), yf(4, 0.f);
	skepu::Vector<int> xi(4, 1), yi(4, 0);
	twice(xf, yf, 2.f);
	twice(xi, yi, 3);
	yf.updateHost(); yi.updateHost();
	for (size_t i = 0; i < 4; ++i)
	{
		REQUIRE(yf(i) == 4.f);
		REQUIRE(yi(i) == 6);
	}
}

// A second template parameter, defaulted from the first, that is not the element type of the vectors
template<typename T, typename R = T>
R dot_default(skepu::Vector<T> &x, skepu::Vector<T> &y)
{
	auto skel = skepu::MapReduce<2>(prod_uf<R>, sum_uf<R>);
	return skel(x, y);
}

TEST_CASE("template_instances_types: Map in a function template, float and double", "[fp64][skip-hybrid]")
{
	const size_t size{16};
	skepu::Vector<float> xf(size, 1.f), yf(size, 2.f);
	skepu::Vector<double> xd(size, 1.), yd(size, 2.);

	axpy(xf, yf, 3.f);
	axpy(xd, yd, 0.5);

	yf.updateHost(); yd.updateHost();
	for (size_t i = 0; i < size; ++i)
	{
		REQUIRE(yf(i) == 5.f);
		REQUIRE(yd(i) == 2.5);
	}
}

TEST_CASE("template_instances_types: MapReduce in a function template, float and double", "[fp64][skip-hybrid]")
{
	const size_t size{10};
	skepu::Vector<float> xf(size, 2.f), yf(size, 3.f);
	skepu::Vector<double> xd(size, 0.5), yd(size, 4.);

	REQUIRE(dot_default(xf, yf) == 60.f);
	REQUIRE(dot_default(xd, yd) == 20.);
}

// ---- Member functions of class templates: one set of user functions for all instantiations

float halve(float x) { return x / 2; }

template<typename Tag>
struct Shared
{
	// the instantiations share the instance's kernel
	static float run(skepu::Vector<float> &in)
	{
		static auto skel = skepu::Map<1>(halve);
		skepu::Vector<float> out(in.size());
		skel(out, in);
		out.flush();
		return out(0);
	}
};

template<typename T>
struct Own
{
	static float negate(float x) { return -x; }
	static float of_member(skepu::Vector<float> &in)
	{
		static auto skel = skepu::Map<1>(negate);
		skepu::Vector<float> out(in.size());
		skel(out, in);
		out.flush();
		return out(0);
	}
	static T of_lambda(skepu::Vector<T> &in)
	{
		static auto skel = skepu::Map<1>([](T x) { return x + x; });
		skepu::Vector<T> out(in.size());
		skel(out, in);
		out.flush();
		return out(0);
	}
};

TEST_CASE("template_instances_types: Map in member functions of class templates", "[skip-hybrid]")
{
	skepu::Vector<float> in(8, 7.f);
	REQUIRE(Shared<int>::run(in) == 3.5f);
	REQUIRE(Shared<char>::run(in) == 3.5f);
	REQUIRE(Own<float>::of_member(in) == -7.f);
	REQUIRE(Own<float>::of_lambda(in) == 14.f);
}
}


// ======== multiple_return_types ========

namespace multiple_return_types_part
{
// User functions that return skepu::multiple of built-in types, which have names of more than one word (signed char, unsigned int, unsigned short) or are
// not in a namespace. (No double: not all OpenCL devices have it.)

skepu::multiple<signed char, unsigned int> split(int x)
{
	return skepu::ret((signed char)(x % 100 - 50), (unsigned int)(x / 100));
}

skepu::multiple<unsigned short, unsigned char, float> three(int x)
{
	return skepu::ret((unsigned short)(x % 60000), (unsigned char)(x % 256), x * 0.5f);
}

auto skel_split = skepu::Map<1>(split);
auto skel_three = skepu::Map<1>(three);

TEST_CASE("multiple_return_types: multiple of built-in types of one or more words", "[skip-hybrid]")
{
	const size_t n{300};
	skepu::Vector<int> in(n);
	skepu::Vector<signed char> small(n);
	skepu::Vector<unsigned int> big(n);
	for (size_t i = 0; i < n; ++i) in[i] = (int)(i * 7);

	skel_split(small, big, in);
	small.updateHost(); big.updateHost();
	for (size_t i = 0; i < n; ++i)
	{
		REQUIRE((int)small(i) == (int)(i * 7) % 100 - 50);
		REQUIRE(big(i) == (unsigned int)((i * 7) / 100));
	}

	skepu::Vector<unsigned short> wide(n);
	skepu::Vector<unsigned char> byte(n);
	skepu::Vector<float> half(n);
	skel_three(wide, byte, half, in);
	wide.updateHost(); byte.updateHost(); half.updateHost();
	for (size_t i = 0; i < n; ++i)
	{
		REQUIRE((int)wide(i) == (int)(i * 7) % 60000);
		REQUIRE((int)byte(i) == (int)(i * 7) % 256);
		REQUIRE(half(i) == (float)(i * 7) * 0.5f);
	}
}
}


// ======== template_instances ========

namespace template_instances_part
{
// A function template with a skeleton instance, instantiated twice with the same user
// function (the template parameter only changes the type of the scalar argument).
float scale_uf(float x, float factor)
{
	return x * factor;
}

template<typename S>
void scale(skepu::Vector<float> &v, S factor)
{
	auto skel = skepu::Map<1>(scale_uf);
	skel.setStride(1, 1);
	skel(v, v, factor);
}

TEST_CASE("template_instances: Skeleton in a function template, instantiated twice", "[skip-hybrid]")
{
	const size_t size{8};
	skepu::Vector<float> v(size);
	for (size_t i = 0; i < size; ++i)
		v[i] = i + 1;

	scale(v, 2.f);   // S = float
	scale(v, 3);     // S = int

	v.updateHost();
	for (size_t i = 0; i < size; ++i)
		REQUIRE(v(i) == 6.f * (i + 1));
}
}


// ======== usertype_return ========

namespace usertype_return_part
{
// The struct only appears as a return type (no variable or parameter of the type
// in the user function), so the OpenCL source needs it from the return type.
struct Pt
{
	float x, y;
};

Pt make_pt(skepu::Index1D index, float scale)
{
	return (Pt){ index.i * scale, index.i * scale + 1 };
}

auto gen = skepu::Map<0>(make_pt);

TEST_CASE("usertype_return: User type only in the return type", "[skip-hybrid]")
{
	const size_t size{10};

	skepu::Vector<Pt> v(size);
	gen(v, 2.f);
	v.updateHost();

	for (size_t i = 0; i < size; ++i)
	{
		REQUIRE(v(i).x == i * 2.f);
		REQUIRE(v(i).y == i * 2.f + 1);
	}
}

// ---- A random access container that is subscripted with [] in a templated user function, and cast: the subscript is on the container in
// the instantiated function too

template<typename T>
float picked_uf(skepu::Index1D index, skepu::Vec<T> values)
{
	return (float)(int)values[(index.i * 3) % 8] + 0.5f;
}

template<typename T>
void pick(skepu::Vector<float> &out, skepu::Vector<T> &values)
{
	auto skel = skepu::Map<0>(picked_uf<T>);
	skel(out, values);
}

TEST_CASE("template_instances_types: subscript on a container in a templated user function, two element types", "[skip-hybrid]")
{
	skepu::Vector<int> ints(8);
	skepu::Vector<float> floats(8);
	skepu::Vector<float> out(8, 0.f), out_float(8, 0.f);
	for (size_t i = 0; i < 8; ++i) { ints(i) = (int)i * 10; floats(i) = (float)i * 10; }

	pick(out, ints);
	pick(out_float, floats);
	out.updateHost();
	out_float.updateHost();

	for (size_t i = 0; i < 8; ++i)
	{
		REQUIRE(out(i) == (float)(((i * 3) % 8) * 10) + 0.5f);
		REQUIRE(out_float(i) == out(i));
	}
}
}

// ======== userconstants ========

namespace userconstants_part
{
// User constants ([[skepu::userconstant]]) in the user functions of every skeleton, with several types, written both ways
// (before the declaration and after the name), from a namespace, initialized from other constants, used by a function that
// a user function calls, and by a user function that is a template. The host reads the constants too, to check the results.
// The double precision ones are at the end: on an OpenCL device that does not have it, those skeletons run on another backend.

[[skepu::userconstant]] constexpr float
	SCALE_F = 2.5f,
	OFFSET_F = 0.25f;

[[skepu::userconstant]] constexpr int
	OFFSET_I = -7,
	LIMIT_I = 100;

constexpr unsigned MASK_U [[skepu::userconstant]] = 0xF0F0u;
constexpr size_t STRIDE_S [[skepu::userconstant]] = 3;
constexpr bool NEGATE [[skepu::userconstant]] = true;

// Initialized from other constants
[[skepu::userconstant]] constexpr float DERIVED_F = SCALE_F * 2 + OFFSET_F;

namespace constants
{
	[[skepu::userconstant]] constexpr int NAMESPACED_I = 5;
}

// ---- Map

float map_float(float x) { return x * SCALE_F + OFFSET_F; }
int map_int(int x) { return x + OFFSET_I; }
unsigned map_unsigned(unsigned x) { return x & MASK_U; }
size_t map_index(skepu::Index1D i) { return i.i * STRIDE_S; }
float map_derived(float x) { return x + DERIVED_F; }
int map_namespaced(int x) { return x * constants::NAMESPACED_I; }
int map_bool(int x) { return NEGATE ? -x : x; }

// A function that a user function calls uses a constant
float scaled(float x) { return x * SCALE_F; }
float map_indirect(float x) { return scaled(x) + OFFSET_F; }

// A user function that is a template
template<typename T>
T map_template(T x) { return x * (T)SCALE_F + (T)OFFSET_I; }

template<typename T>
void apply_template(skepu::Vector<T> &in, skepu::Vector<T> &out)
{
	auto skel = skepu::Map<1>(map_template<T>);
	skel(out, in);
}

auto skel_map_float = skepu::Map<1>(map_float);
auto skel_map_int = skepu::Map<1>(map_int);
auto skel_map_unsigned = skepu::Map<1>(map_unsigned);
auto skel_map_index = skepu::Map<0>(map_index);
auto skel_map_derived = skepu::Map<1>(map_derived);
auto skel_map_namespaced = skepu::Map<1>(map_namespaced);
auto skel_map_bool = skepu::Map<1>(map_bool);
auto skel_map_indirect = skepu::Map<1>(map_indirect);

TEST_CASE("userconstants: User constants in Map: float, int, unsigned, size_t, bool, derived, in a namespace, indirect")
{
	const size_t n{50};
	skepu::Vector<float> f(n), fr(n);
	skepu::Vector<int> i(n), ir(n);
	skepu::Vector<unsigned> u(n), ur(n);
	skepu::Vector<size_t> sr(n);
	for (size_t k = 0; k < n; ++k) { f[k] = (float)k; i[k] = (int)k; u[k] = 0x1234u + 0x111u * (unsigned)k; }

	skel_map_float(fr, f);
	fr.updateHost();
	for (size_t k = 0; k < n; ++k) REQUIRE(fr(k) == (float)k * SCALE_F + OFFSET_F);

	skel_map_int(ir, i);
	ir.updateHost();
	for (size_t k = 0; k < n; ++k) REQUIRE(ir(k) == (int)k + OFFSET_I);

	skel_map_unsigned(ur, u);
	ur.updateHost();
	for (size_t k = 0; k < n; ++k) REQUIRE(ur(k) == (u(k) & MASK_U));

	skel_map_index(sr);
	sr.updateHost();
	for (size_t k = 0; k < n; ++k) REQUIRE(sr(k) == k * STRIDE_S);

	skel_map_derived(fr, f);
	fr.updateHost();
	for (size_t k = 0; k < n; ++k) REQUIRE(fr(k) == (float)k + DERIVED_F);

	skel_map_namespaced(ir, i);
	ir.updateHost();
	for (size_t k = 0; k < n; ++k) REQUIRE(ir(k) == (int)k * constants::NAMESPACED_I);

	skel_map_bool(ir, i);
	ir.updateHost();
	for (size_t k = 0; k < n; ++k) REQUIRE(ir(k) == (NEGATE ? -(int)k : (int)k));

	skel_map_indirect(fr, f);
	fr.updateHost();
	for (size_t k = 0; k < n; ++k) REQUIRE(fr(k) == (float)k * SCALE_F + OFFSET_F);
}

TEST_CASE("userconstants: User constants in a Map that is a template, two element types")
{
	const size_t n{30};
	skepu::Vector<float> f(n), fr(n);
	skepu::Vector<int> i(n), ir(n);
	for (size_t k = 0; k < n; ++k) { f[k] = (float)k; i[k] = (int)k; }

	apply_template(f, fr);
	apply_template(i, ir);
	fr.updateHost(); ir.updateHost();
	for (size_t k = 0; k < n; ++k)
	{
		REQUIRE(fr(k) == (float)k * SCALE_F + (float)OFFSET_I);
		REQUIRE(ir(k) == (int)k * (int)SCALE_F + OFFSET_I);
	}
}

// ---- Reduce, MapReduce, Scan: the constant is in the reducing function (a sum that is clipped at the limit, which is associative for non-negative numbers)

int clipped_add(int a, int b) { int s = a + b; return s > LIMIT_I ? LIMIT_I : s; }
int offset_square(int x) { return x * x + OFFSET_I + 7; }

auto skel_reduce = skepu::Reduce(clipped_add);
auto skel_mapreduce = skepu::MapReduce<1>(offset_square, clipped_add);
auto skel_scan = skepu::Scan(clipped_add);

TEST_CASE("userconstants: User constants in Reduce, MapReduce and Scan")
{
	const size_t n{40};
	skepu::Vector<int> v(n), prefix(n);
	for (size_t k = 0; k < n; ++k) v[k] = (int)(k % 4);

	int expected = 0;
	for (size_t k = 0; k < n; ++k) expected = std::min(LIMIT_I, expected + (int)(k % 4));
	REQUIRE((int)skel_reduce(v) == expected);

	int mapped = 0;
	for (size_t k = 0; k < n; ++k) mapped = std::min(LIMIT_I, mapped + (int)((k % 4) * (k % 4)));
	REQUIRE((int)skel_mapreduce(v) == mapped);

	skel_scan(prefix, v);
	prefix.updateHost();
	int running = 0;
	for (size_t k = 0; k < n; ++k)
	{
		running = std::min(LIMIT_I, running + (int)(k % 4));
		REQUIRE(prefix(k) == running);
	}
}

// ---- MapOverlap and MapPairs

int overlap_weighted(skepu::Region1D<int> r) { return r(-1) * STRIDE_S + r(0) + r(1) * OFFSET_I; }
int overlap_weighted_2d(skepu::Region2D<int> r) { return r(-1, 0) + r(1, 0) + r(0, -1) * OFFSET_I + r(0, 1) * (int)STRIDE_S; }
int pair_combined(int a, int b) { return a * OFFSET_I + b * (int)STRIDE_S; }

TEST_CASE("userconstants: User constants in MapOverlap (1D and 2D) and MapPairs", "[skip-hybrid]")
{
	const size_t n{40};
	skepu::Vector<int> v(n), r(n);
	for (size_t k = 0; k < n; ++k) v[k] = (int)(k * 3 % 11);

	auto overlap = skepu::MapOverlap(overlap_weighted);
	overlap.setOverlap(1);
	overlap.setEdgeMode(skepu::Edge::Pad);
	overlap.setPad(0);
	overlap(r, v);
	r.updateHost();
	for (size_t k = 0; k < n; ++k)
	{
		const int left = k > 0 ? v(k - 1) : 0, right = k + 1 < n ? v(k + 1) : 0;
		REQUIRE(r(k) == left * (int)STRIDE_S + v(k) + right * OFFSET_I);
	}

	const size_t rows{12}, cols{9};
	skepu::Matrix<int> m(rows, cols), mr(rows, cols);
	for (size_t i = 0; i < rows; ++i)
		for (size_t j = 0; j < cols; ++j)
			m(i, j) = (int)((i * 7 + j * 3) % 13);
	m.flush();
	auto overlap2d = skepu::MapOverlap(overlap_weighted_2d);
	overlap2d.setOverlap(1, 1);
	overlap2d.setEdgeMode(skepu::Edge::Pad);
	overlap2d.setPad(0);
	overlap2d(mr, m);
	mr.updateHost();
	auto at = [&](long i, long j) { return (i < 0 || j < 0 || i >= (long)rows || j >= (long)cols) ? 0 : m((size_t)i, (size_t)j); };
	for (long i = 0; i < (long)rows; ++i)
		for (long j = 0; j < (long)cols; ++j)
			REQUIRE(mr((size_t)i, (size_t)j) == at(i - 1, j) + at(i + 1, j) + at(i, j - 1) * OFFSET_I + at(i, j + 1) * (int)STRIDE_S);

	skepu::Vector<int> a(7), b(5);
	for (int k = 0; k < 7; ++k) a[k] = k + 1;
	for (int k = 0; k < 5; ++k) b[k] = 10 * (k + 1);
	skepu::Matrix<int> pr(7, 5);
	auto pairs = skepu::MapPairs(pair_combined);
	pairs(pr, a, b);
	pr.updateHost();
	for (size_t i = 0; i < 7; ++i)
		for (size_t j = 0; j < 5; ++j)
			REQUIRE(pr(i, j) == a(i) * OFFSET_I + b(j) * (int)STRIDE_S);
}

// ---- Double precision

[[skepu::userconstant]] constexpr double
	GAIN_D = 1.0 / 3.0,
	SHIFT_D = -2.5;

double map_double(double x) { return x * GAIN_D + SHIFT_D; }
double square_shifted(double x) { return x * x + SHIFT_D; }

template<typename T>
T map_template_double(T x) { return x * (T)GAIN_D + (T)SHIFT_D; }

template<typename T>
void apply_template_double(skepu::Vector<T> &in, skepu::Vector<T> &out)
{
	auto skel = skepu::Map<1>(map_template_double<T>);
	skel(out, in);
}

auto skel_map = skepu::Map<1>(map_double);
auto skel_mapreduce_double = skepu::MapReduce<1>(square_shifted, skepu::util::add<double>);

TEST_CASE("userconstants: User constants of type double", "[fp64][skip-hybrid]")
{
	const size_t n{50};
	skepu::Vector<double> x(n), y(n);
	for (size_t k = 0; k < n; ++k) x[k] = (double)k;

	skel_map(y, x);
	y.updateHost();
	for (size_t k = 0; k < n; ++k) REQUIRE(y(k) == Approx((double)k * GAIN_D + SHIFT_D).epsilon(1e-12).margin(1e-12));

	double expected = 0;
	for (size_t k = 0; k < n; ++k) expected += (double)k * (double)k + SHIFT_D;
	REQUIRE((double)skel_mapreduce_double(x) == Approx(expected).epsilon(1e-12));
}

TEST_CASE("userconstants: User constants in a Map that is a template: float and double", "[fp64][skip-hybrid]")
{
	const size_t n{20};
	skepu::Vector<float> f(n), fr(n);
	skepu::Vector<double> d(n), dr(n);
	for (size_t k = 0; k < n; ++k) { f[k] = (float)k; d[k] = (double)k; }
	apply_template_double(f, fr);
	apply_template_double(d, dr);
	fr.updateHost(); dr.updateHost();
	for (size_t k = 0; k < n; ++k)
	{
		// A tolerance: 1/3 is not exact, and the host and kernel compilers may or may not fuse the multiplication and the addition,
		// which differ in the last bit.
		REQUIRE(fr(k) == Approx((float)k * (float)GAIN_D + (float)SHIFT_D).epsilon(1e-5).margin(1e-6));
		REQUIRE(dr(k) == Approx((double)k * GAIN_D + SHIFT_D).epsilon(1e-12).margin(1e-12));
	}
}
}


// ======== element_types ========

namespace element_types_part
{
// Containers of elements of the types that have no obvious name in OpenCL C: signed char (the slices of the Ozaki scheme in examples/ozaki_gemm) and long long
// (OpenCL C has no long long: its long is 64 bits). Element by element, with a row and a column of the matrices as arguments (what the OpenCL backend
// transposes a matrix for), and with the product of integers that is exact in a type that is wider than the elements.

int row_times_column(const skepu::MatRow<signed char> row, const skepu::MatCol<signed char> column)
{
	int sum = 0;
	for (size_t k = 0; k < row.cols; ++k)
		sum += (int)row(k) * (int)column(k);
	return sum;
}

long long wide_row_times_column(const skepu::MatRow<long long> row, const skepu::MatCol<long long> column)
{
	long long sum = 0;
	for (size_t k = 0; k < row.cols; ++k)
		sum += row(k) * column(k);
	return sum;
}

long long wide_map(long long x) { return x * 3 + 1; }
signed char negate_byte(signed char x) { return -x; }

auto product = skepu::Map<0>(row_times_column);
auto wide_product = skepu::Map<0>(wide_row_times_column);
auto wide_skeleton = skepu::Map<1>(wide_map);
auto negate_skeleton = skepu::Map<1>(negate_byte);

TEST_CASE("element_types: Matrices of signed char and long long: elements, rows and columns")
{
	const size_t n{12};
	skepu::Matrix<signed char> a(n, n), b(n, n), negated(n, n);
	skepu::Matrix<int> c(n, n);
	for (size_t i = 0; i < n; ++i)
		for (size_t j = 0; j < n; ++j)
		{
			a(i, j) = (signed char)((int)(i * 7 + j * 3) % 127 - 63);
			b(i, j) = (signed char)((int)(i * 5 + j * 11) % 127 - 63);
		}

	product(c, a, b);
	c.updateHost();
	for (size_t i = 0; i < n; ++i)
		for (size_t j = 0; j < n; ++j)
		{
			int expected = 0;
			for (size_t k = 0; k < n; ++k) expected += (int)a(i, k) * (int)b(k, j);
			REQUIRE(c(i, j) == expected);
		}

	negate_skeleton(negated, a);
	negated.updateHost();
	for (size_t i = 0; i < n; ++i)
		for (size_t j = 0; j < n; ++j)
			REQUIRE((int)negated(i, j) == -(int)a(i, j));

	skepu::Matrix<long long> wa(n, n), wb(n, n), wc(n, n), tripled(n, n);
	for (size_t i = 0; i < n; ++i)
		for (size_t j = 0; j < n; ++j)
		{
			wa(i, j) = (long long)(i + 1) * 3000000000LL;
			wb(i, j) = (long long)(j + 1) - 5;
		}

	wide_product(wc, wa, wb);
	wc.updateHost();
	for (size_t i = 0; i < n; ++i)
		for (size_t j = 0; j < n; ++j)
		{
			long long expected = 0;
			for (size_t k = 0; k < n; ++k) expected += wa(i, k) * wb(k, j);
			REQUIRE(wc(i, j) == expected);
		}

	wide_skeleton(tripled, wa);
	tripled.updateHost();
	for (size_t i = 0; i < n; ++i)
		for (size_t j = 0; j < n; ++j)
			REQUIRE(tripled(i, j) == wa(i, j) * 3 + 1);
}
}

// ======== semantics ========
namespace semantics
{
// Tensors as containers of random access, structs as elements; checked against a computation on the host

struct Particle { float x, y; int id; };

float cube_cell(skepu::Index3D index, const skepu::Ten3<float> t) { return t(index.i, index.j, index.k) + index.i * 100 + index.j * 10 + index.k; }
float cell4(skepu::Index4D index, float x) { return x + index.i * 1000 + index.j * 100 + index.k * 10 + index.l; }
float twice_at(skepu::Index1D index, const skepu::Ten4<float> t) { return t[index.i] * 2.0f; }
float scaled(float x, float a) { return a * x; }

Particle advance(Particle p, float dt) { p.x += dt * p.y; p.id += 1; return p; }
Particle make_particle(skepu::Index1D index) { Particle p; p.x = (float)index.i; p.y = 0.5f * index.i; p.id = (int)index.i; return p; }
float energy(Particle p) { return p.x * p.x + p.y * p.y; }
Particle merge(Particle a, Particle b) { Particle r; r.x = a.x + b.x; r.y = a.y + b.y; r.id = a.id > b.id ? a.id : b.id; return r; }
float weight(Particle p, const skepu::Vec<float> w) { return w(p.id % w.size) * p.x; }
float plus(float a, float b) { return a + b; }


auto m_cube = skepu::Map<0>(cube_cell);
auto m_cell4 = skepu::Map<1>(cell4);
auto m_twice_at = skepu::Map<0>(twice_at);
auto m_scaled = skepu::Map<1>(scaled);
auto m_make = skepu::Map<0>(make_particle);
auto m_advance = skepu::Map<1>(advance);
auto m_energy = skepu::Map<1>(energy);
auto m_weight = skepu::Map<1>(weight);
auto r_merge = skepu::Reduce(merge);
auto s_merge = skepu::Scan(merge);
auto mr_energy = skepu::MapReduce<1>(energy, plus);

skepu::Index1D at(size_t i) { skepu::Index1D index; index.i = i; return index; }

bool close(float a, float b, float tolerance = 2e-5f) { return std::fabs(a - b) <= tolerance * std::fabs(b) + 1e-6f; }

TEST_CASE("semantics: Tensors as the containers of random access and as element-wise arguments", "[skip-hybrid]")
{
	const size_t si = 5, sj = 6, sk = 7;
	skepu::Tensor3<float> t(si, sj, sk, "t", 1.5f), r(si, sj, sk);
	m_cube(r, t);
	r.updateHost();
	bool ok = true;
	for (size_t i = 0; i < si; ++i) for (size_t j = 0; j < sj; ++j) for (size_t k = 0; k < sk; ++k)
		ok &= r(i, j, k) == 1.5f + i * 100 + j * 10 + k;
	CHECK(ok);

	skepu::Tensor4<float> u(3, 4, 5, 6, "u", 2.0f), v(3, 4, 5, 6);
	m_cell4(v, u);
	v.updateHost();
	ok = true;
	for (size_t i = 0; i < 3; ++i) for (size_t j = 0; j < 4; ++j) for (size_t k = 0; k < 5; ++k) for (size_t l = 0; l < 6; ++l)
		ok &= v(i, j, k, l) == 2.0f + i * 1000 + j * 100 + k * 10 + l;
	CHECK(ok);

	skepu::Vector<float> flat(3 * 4 * 5 * 6);
	m_twice_at(flat, v);
	flat.updateHost();
	ok = true;
	for (size_t i = 0; i < flat.size(); ++i)
		ok &= flat(i) == 2.0f * v.data()[i];
	CHECK(ok);

	m_scaled(r, r, 0.5f);
	r.updateHost();
	CHECK(r(1, 2, 3) == 0.5f * (1.5f + 100 + 20 + 3));
}

TEST_CASE("semantics: A struct as the element, the result, and the operand of Reduce, MapReduce and Scan", "[skip-hybrid]")
{
	const size_t n = 1000;
	skepu::Vector<Particle> p(n), q(n);
	m_make(p);
	m_advance(q, p, 0.25f);
	skepu::Vector<float> e(n), weighted(n), w(17);
	for (size_t i = 0; i < 17; ++i) w(i) = 0.25f * i;
	m_energy(e, q);
	m_weight(weighted, q, w);
	e.updateHost(); weighted.updateHost(); q.updateHost();

	bool ok = true;
	for (size_t i = 0; i < n; ++i)
	{
		const Particle expected = advance(make_particle(at(i)), 0.25f);
		ok &= q(i).x == expected.x && q(i).y == expected.y && q(i).id == expected.id;
		ok &= e(i) == energy(expected) && weighted(i) == w(expected.id % 17) * expected.x;
	}
	CHECK(ok);

	// small integers and halves: the sums are exact in any order
	Particle sum{0, 0, 0};
	for (size_t i = 0; i < n; ++i)
		sum = merge(sum, q(i));
	const Particle total = r_merge(q);
	CHECK((total.x == sum.x && total.y == sum.y && total.id == sum.id));

	double squares = 0;
	for (size_t i = 0; i < n; ++i)
		squares += energy(q(i));
	CHECK(close(mr_energy(q), (float)squares, 1e-4f));

	// the block sizes of the kernels are smaller than the vector
	skepu::Vector<Particle> prefix(n);
	s_merge.setScanMode(skepu::ScanMode::Inclusive);
	s_merge(prefix, q);
	prefix.updateHost();
	Particle running = q(0);
	ok = prefix(0).x == running.x && prefix(0).id == running.id;
	for (size_t i = 1; i < n; ++i)
	{
		running = merge(running, q(i));
		ok &= prefix(i).x == running.x && prefix(i).y == running.y && prefix(i).id == running.id;
	}
	CHECK(ok);
}
}
