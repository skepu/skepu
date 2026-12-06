// Enumerations in user functions: scoped and unscoped, with another underlying type, in a namespace; as uniform argument, element, result, local
// variable and user constant, with the enumerators in a switch and in a comparison. OpenCL C and Metal code has the integer type and the values.

#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <test_helper_automatic_setup.hpp>
#include <iostream>

namespace user_enums_part
{

enum class Mode : int { Add, Mul, Neg };
enum Plain { P0, P1 = 5 };
enum class Small : unsigned char { A = 1, B = 200 };

namespace nested { enum class Op : short { Inc = 3, Dec = -3 }; }

constexpr Mode DEFAULT_MODE [[skepu::userconstant]] = Mode::Mul;
constexpr nested::Op DEFAULT_OP [[skepu::userconstant]] = nested::Op::Dec;

float apply(float a, float b, Mode m)
{
	switch (m)
	{
	case Mode::Add: return a + b;
	case Mode::Mul: return a * b;
	default: return -a;
	}
}

float plain(float a, Plain p) { return p == P1 ? a + 100 : a; }

int small(int a, Small s) { return s == Small::B ? a + 1000 : a + (int)s; }

int op(int a, nested::Op o) { return a + (int)o; }

float with_constant(float a)
{
	Mode chosen = DEFAULT_MODE;
	return chosen == Mode::Mul && DEFAULT_OP == nested::Op::Dec ? a * 2 : a;
}

// the enumerator is the result, and the element
Mode pick(int i) { return i % 3 == 0 ? Mode::Add : (i % 3 == 1 ? Mode::Mul : Mode::Neg); }
int code(Mode m) { return (int)m + 10; }

struct Tagged { Mode m; float v; };
float tagged(float a, Tagged t) { return apply(a, t.v, t.m); }

auto mapTagged = skepu::Map<1>(tagged);
auto mapApply = skepu::Map<2>(apply);
auto mapPlain = skepu::Map<1>(plain);
auto mapSmall = skepu::Map<1>(small);
auto mapOp = skepu::Map<1>(op);
auto mapConstant = skepu::Map<1>(with_constant);
auto mapCode = skepu::Map<1>(code);

TEST_CASE("user_enums: scoped enumeration as uniform and in a switch")
{
	skepu::Vector<float> a(8, 3.f), b(8, 4.f), r(8);
	mapApply(r, a, b, Mode::Add);
	r.flush();
	CHECK(r(7) == 7.f);
	mapApply(r, a, b, Mode::Mul);
	r.flush();
	CHECK(r(7) == 12.f);
	mapApply(r, a, b, Mode::Neg);
	r.flush();
	CHECK(r(7) == -3.f);
}

TEST_CASE("user_enums: unscoped enumeration, other underlying types, enumeration in a namespace")
{
	skepu::Vector<float> a(8, 3.f), r(8);
	mapPlain(r, a, P1);
	r.flush();
	CHECK(r(0) == 103.f);
	mapPlain(r, a, P0);
	r.flush();
	CHECK(r(0) == 3.f);

	skepu::Vector<int> i(8, 1), s(8);
	mapSmall(s, i, Small::B);
	s.flush();
	CHECK(s(0) == 1001);
	mapSmall(s, i, Small::A);
	s.flush();
	CHECK(s(0) == 2);

	mapOp(s, i, nested::Op::Dec);
	s.flush();
	CHECK(s(0) == -2);
	mapOp(s, i, nested::Op::Inc);
	s.flush();
	CHECK(s(0) == 4);
}

TEST_CASE("user_enums: user constant and local variable")
{
	skepu::Vector<float> a(8, 3.f), r(8);
	mapConstant(r, a);
	r.flush();
	CHECK(r(0) == 6.f);
}

TEST_CASE("user_enums: member of a struct")
{
	skepu::Vector<float> a(8, 3.f), r(8);
	mapTagged(r, a, Tagged{Mode::Mul, 5.f});
	r.flush();
	CHECK(r(0) == 15.f);
	mapTagged(r, a, Tagged{Mode::Add, 5.f});
	r.flush();
	CHECK(r(0) == 8.f);
}

TEST_CASE("user_enums: container of enumerators")
{
	skepu::Vector<Mode> modes(6);
	for (int i = 0; i < 6; ++i)
		modes(i) = pick(i);
	skepu::Vector<int> codes(6);
	mapCode(codes, modes);
	codes.flush();
	for (int i = 0; i < 6; ++i)
		CHECK(codes(i) == 10 + i % 3);
}

}
