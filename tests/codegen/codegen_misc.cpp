#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <skepu-lib/filter.hpp>
#include <iostream>
#include <test_helper_automatic_setup.hpp>

// ======== user_types ========
namespace user_types
{
// A struct that only a helper function of the operator uses (the operator itself does not name it): the OpenCL kernel of the
// skeleton must define it also.

struct Pair
{
	int low, high;
};

int pair_sum(int a, int b)
{
	Pair p;
	p.low = a;
	p.high = b;
	return p.low + p.high;
}

int add_through_pair(int a, int b)
{
	return pair_sum(a, b);
}

auto scan_through_pair = skepu::Scan(add_through_pair);
auto reduce_through_pair = skepu::Reduce(add_through_pair);

TEST_CASE("user_types: helper_user_types: Scan and Reduce with an operator that calls a function that uses a struct")
{
	const size_t size = 100;
	skepu::Vector<int> v(size, 1), r(size);

	scan_through_pair.setScanMode(skepu::ScanMode::Inclusive);
	REQUIRE_NOTHROW(scan_through_pair(r, v));
	int result = reduce_through_pair(v);
	skepu::external(skepu::read(r), [&]
	{
		for (size_t i = 0; i < size; ++i)
			REQUIRE(r(i) == (int)i + 1);
		REQUIRE(result == (int)size);
	});
}
}

// ======== reserved_names ========
namespace reserved_names
{
float mix(float x) { return x - 0.5f; }
float half(float x) { return x * 0.5f; }
float dot(float a, float b) { return a * b; }
float select(float x) { return x + 1.f; }

float combine(float x) { return mix(x) + half(x) + dot(x, x) + select(x); }

auto reserved_map = skepu::Map<1>(combine);

// a user function named like a callable builtin is called instead, here with another result. Three parameters: nvcc's headers define max(float, float)
// and min(float, float), which a program cannot define again
float max(float a, float b, float c) { return (a > b ? a : b) + c + 100.f; }
float min(float a, float b, float c) { return (a < b ? a : b) + c - 100.f; }

float shadowed(float a, float b) { return max(a, b, 0.f) + min(a, b, 0.f); }

auto shadowed_map = skepu::Map<2>(shadowed);

TEST_CASE("reserved_names: User functions named like OpenCL builtins")
{
	skepu::Vector<float> v(10, 3.f), r(10);
	reserved_map(r, v);
	r.flush();
	CHECK(r(0) == 2.5f + 1.5f + 9.f + 4.f);
}

TEST_CASE("reserved_names: User functions named like the builtins that user functions may call")
{
	skepu::Vector<float> a(10, 3.f), b(10, 5.f), r(10);
	shadowed_map(r, a, b);
	r.flush();
	CHECK(r(0) == (5.f + 100.f) + (3.f - 100.f));
}
}

// ======== lambda ========
namespace lambda
{
auto square = skepu::Map<2>([](float a, float b) { return a * b; });

auto dotprod = skepu::MapReduce<2>(
  [](float a, float b) { return a * b; },
  [](float a, float b) { return a + b; }
);

auto sum =  skepu::Reduce([](float a, float b) { return a + b; });

auto sum2d =  skepu::Reduce([](float a, float b) { return a + b; }, [](float a, float b) { return a + b; });

auto cum_sum = skepu::Scan([](float a, float b) { return a + b; });

auto conv = skepu::MapOverlap([](skepu::Region1D<float> a)
{
  float sum = 0;
  for (int i = -a.oi; i <= a.oi; i++)
    sum += a(i);
  return sum;
});

auto conv2d = skepu::MapOverlap([](skepu::Region2D<float> m, const skepu::Mat<float> filter)
{
  float res = 0;
  for (int y = -m.oi; y <= m.oi; ++y)
    for (int x = -m.oj; x <= m.oj; ++x)
      res += m(y, x) * filter.data[(y+m.oi)*m.oj + (x+m.oj)];
  return res;
});

TEST_CASE("lambda: Test skeleton instances using lambda expressions", "[skip-hybrid]")
{
  size_t constexpr size{100};
	
	skepu::Vector<float> v1(size, 3), v2(size, 7), r(size);
	skepu::Matrix<float> m1(size, size, 3);
	
	square(r, v1, v2);
  r.flush();
  CHECK(r(0) == 21);
	
	square(r.begin(), r.end(), v1.begin(), v2.begin());
  r.flush();
  CHECK(r(0) == 21);
	
	square(r.begin(), r.end(), v1, v2);
  r.flush();
  CHECK(r(0) == 21);
	
	square(r, v1.begin(), v2);
  r.flush();
  CHECK(r(0) == 21);
	
  float res1 = dotprod(v1, v2);
  float res2 = sum(v1);
  float res3 = sum2d(m1);
	
  CHECK(res1 == 2100);
	
  CHECK(res2 == 300);
	
  CHECK(res3 == 30000);
	
	cum_sum(r, v1);
  r.flush();
  CHECK(r(0) == 3);
	
	conv.setOverlap(2);
	conv.setEdgeMode(skepu::Edge::Pad);
	conv.setPad(0);
	conv(r, v1);
  r.flush();
  CHECK(r(0) == 9);
	
	int o = 1;
	skepu::Matrix<float> filter(2*o+1, 2*o+1, 1), m(size, size, 5), rm(size - o * 2, size - o * 2);
	
	conv2d.setOverlap(o);
	conv2d.setEdgeMode(skepu::Edge::None);
	conv2d(rm, m, filter);
  rm.flush();
  CHECK(rm(o, o) == 45);
}
}

// ======== proxies ========
namespace proxies
{

// ======== proxies ========

namespace proxies_part
{
template<typename T>
T test1_f(
	const skepu::Vec<T> v,
	const skepu::Mat<T> m,
	const skepu::MatRow<T> mr,
	const skepu::MatCol<T> mc,
	const skepu::Ten3<T> t3,
	const skepu::Ten4<T> t4)
{
	T a  = v(0);
	T b  = m(0,0);
	T c  = mr(0);
	T d  = mc(0);
	T e  = t3(0,0,0);
	T f  = t4(0,0,0,0);
	
	return a+b+c+d+e+f;
}

auto skel = skepu::Map(test1_f<float>);

int test1_proxy(const skepu::Vec<int> vec)
{
	return vec.size + vec(1);
}

int test2_proxy(const skepu::Mat<int> mat)
{
	return mat.rows * 100 + mat.cols + mat(1, 1);
}

int test2_proxy_row(const skepu::MatRow<int> row)
{
	return row.cols + row(1);
}

int test2_proxy_col(const skepu::MatCol<int> col)
{
	return col.rows + col(1);
}

int test3_proxy(const skepu::Ten3<int> ten3)
{
	return ten3.size_i * 10000 + ten3.size_j * 100 + ten3.size_k + ten3(1, 1, 1);
}

int test4_proxy(const skepu::Ten4<int> ten4)
{
	return ten4.size_i * 1000000 + ten4.size_j * 10000 + ten4.size_k * 100 + ten4.size_l + ten4(1, 1, 1, 1);
}

auto skel1_p = skepu::Map(test1_proxy);
auto skel2_p = skepu::Map(test2_proxy);
auto skel2_pr = skepu::Map(test2_proxy_row);
auto skel2_pc = skepu::Map(test2_proxy_col);
auto skel3_p = skepu::Map(test3_proxy);
auto skel4_p = skepu::Map(test4_proxy);

// Tensors with different values in all elements: the element access of the proxy must use the strides
int reversed_planes(skepu::Index3D i, const skepu::Ten3<int> t) { return t(t.size_i - 1 - i.i, i.j, i.k); }
int reversed_blocks(skepu::Index4D i, const skepu::Ten4<int> t) { return t(t.size_i - 1 - i.i, i.j, i.k, i.l); }
auto reverse_planes = skepu::Map<0>(reversed_planes);
auto reverse_blocks = skepu::Map<0>(reversed_blocks);

TEST_CASE("proxies: proxies: Tensor3 and Tensor4 proxies read elements by all the indices")
{
	{
		const size_t si = 5, sj = 3, sk = 4;
		skepu::Tensor3<int> a(si, sj, sk), rev(si, sj, sk);
		skepu::external([&]
		{
			for (size_t i = 0; i < si; ++i)
				for (size_t j = 0; j < sj; ++j)
					for (size_t k = 0; k < sk; ++k)
						a(i, j, k) = (int)(i * 100 + j * 10 + k);
		}, skepu::write(a));
		reverse_planes(rev, a);
		rev.flush();
		for (size_t i = 0; i < si; ++i)
			for (size_t j = 0; j < sj; ++j)
				for (size_t k = 0; k < sk; ++k)
					CHECK(rev(i, j, k) == (int)((si - 1 - i) * 100 + j * 10 + k));
	}

	{
		const size_t si = 4, sj = 3, sk = 2, sl = 5;
		skepu::Tensor4<int> a(si, sj, sk, sl), rev(si, sj, sk, sl);
		skepu::external([&]
		{
			for (size_t i = 0; i < si; ++i)
				for (size_t j = 0; j < sj; ++j)
					for (size_t k = 0; k < sk; ++k)
						for (size_t l = 0; l < sl; ++l)
							a(i, j, k, l) = (int)(i * 1000 + j * 100 + k * 10 + l);
		}, skepu::write(a));
		reverse_blocks(rev, a);
		rev.flush();
		for (size_t i = 0; i < si; ++i)
			for (size_t j = 0; j < sj; ++j)
				for (size_t k = 0; k < sk; ++k)
					for (size_t l = 0; l < sl; ++l)
						CHECK(rev(i, j, k, l) == (int)((si - 1 - i) * 1000 + j * 100 + k * 10 + l));
	}
}

TEST_CASE("proxies: proxies: Container proxy reads in user function")
{
	size_t size{100};
	
	skepu::Vector<float> v(size), r(size);
	skepu::Matrix<float> m(size, size);
	skepu::Tensor3<float> t3(size, size, 1);
	skepu::Tensor4<float> t4(size, size, 1, 1);
	
	v(0) = 1;
	m(0,0) = 2;
	t3(0,0,0) = 3;
	t4(0,0,0,0) = 4;
	
	skel(r, v, m, m, m, t3, t4);
	r.flush();
	
	CHECK(r(0) == 1+2+2+2+3+4);
}
	
TEST_CASE("proxies: proxies: Container proxy sizes in user function")
{	
	constexpr int A = 903;
	skepu::Vector<int> dummy(1);

	const size_t size{100};
	
	skepu::Vector<int> vec(size, A);
	skepu::Matrix<int> mat(size, size+1, A);
	skepu::Tensor3<int> ten3(size, size+1, size+2, "", A);
	skepu::Tensor4<int> ten4(size, size+1, size+2, size+3, "", A);
	
	skel1_p(dummy, vec);
	dummy.flush();
	CHECK(dummy(0) == int(vec.size() + A));
	
	skel2_p(dummy, mat);
	dummy.flush();
	CHECK(dummy(0) == int(mat.total_rows() * 100 + mat.total_cols() + A));
	
	skel2_pr(dummy, mat); // matrow
	dummy.flush();
	CHECK(dummy(0) == int(mat.total_cols() + A));
	
	skel2_pc(dummy, mat); // matcol
	dummy.flush();
	CHECK(dummy(0) == int(mat.total_rows() + A));
	
	skel3_p(dummy, ten3);
	dummy.flush();
	CHECK(dummy(0) == int(ten3.size_i() * 10000 + ten3.size_j() * 100 + ten3.size_k() + A));
	
	skel4_p(dummy, ten4);
	dummy.flush();
	CHECK(dummy(0) == int(ten4.size_i() * 1000000 + ten4.size_j() * 10000 + ten4.size_k() * 100 + ten4.size_l() + A));
	
}

template<typename T>
T mmmult_f(const skepu::MatRow<T> ar, const skepu::MatCol<T> bc)
{
	T res = 0;
	for (size_t k = 0; k < ar.cols; ++k)
		res += ar(k) * bc(k);
	return res;
}
auto mmprod = skepu::Map(mmmult_f<float>);

TEST_CASE("proxies: proxies: MatRow and MatCol index mapping on matrix outputs")
{
	size_t height = 3;
	size_t width = 2;
	size_t inner = 1;
	
	skepu::Matrix<float> lhs(height, inner), rhs(inner, width), res(height, width);
	
	skepu::external([&]
	{
		for (size_t i = 0; i < height; ++i)
			lhs(i, 0) = i;
		
		for (size_t j = 0; j < width; ++j)
			rhs(0, j) = j;
	}, skepu::write(lhs, rhs));
	
	mmprod(res, lhs, rhs);
	
	res.flush();
	for (size_t i = 0; i < height; ++i)
		for (size_t j = 0; j < width; ++j)
			CHECK(res(i, j) == float(i * j));
}

template<typename T>
T col_sum_f(const skepu::MatCol<T> mc)
{
	T res = 0;
	for (size_t i = 0; i < mc.rows; ++i)
		res += mc(i);
	return res;
}

template<typename T>
T row_sum_f(const skepu::MatRow<T> mr)
{
	T res = 0;
	for (size_t i = 0; i < mr.cols; ++i)
		res += mr(i);
	return res;
}

auto col_sum = skepu::Map(col_sum_f<float>);
auto row_sum = skepu::Map(row_sum_f<float>);

TEST_CASE("proxies: proxies: MatRow and MatCol index mapping on vector outputs")
{
	const size_t rows = 7;
	const size_t cols = 5;
	
	skepu::Matrix<float> m(rows, cols);
	skepu::Vector<float> sums_per_col(cols), sums_per_row(rows);
	
	skepu::external([&]
	{
		for (size_t i = 0; i < rows; ++i)
			for (size_t j = 0; j < cols; ++j)
				m(i, j) = (i * 3 + j) % 8 + 1;
	}, skepu::write(m));
	
	col_sum(sums_per_col, m);
	row_sum(sums_per_row, m);
	
	skepu::external(skepu::read(m, sums_per_col, sums_per_row), [&]
	{
		for (size_t j = 0; j < cols; ++j)
		{
			float expected = 0;
			for (size_t i = 0; i < rows; ++i)
				expected += m(i, j);
			CHECK(sums_per_col(j) == expected);
		}
		for (size_t i = 0; i < rows; ++i)
		{
			float expected = 0;
			for (size_t j = 0; j < cols; ++j)
				expected += m(i, j);
			CHECK(sums_per_row(i) == expected);
		}
	});
}
}

// ======== same_line ========

namespace same_line_part
{
// The precompiler replaces the declaration of a skeleton instance and must leave the rest of its line alone:
// other declarations and statements on the same line (and the text after them) are part of the program.

namespace
{
	float twice(float x) { return 2 * x; }
	float inc(float x) { return x + 1; }
}

auto first = skepu::Map<1>(twice); int after_first = 7; auto second = skepu::Map<1>(inc); int after_second = 8;

TEST_CASE("proxies: same_line: Code on the line of a named skeleton instance is kept")
{
	skepu::Vector<float> in(4, 1.f), a(4), b(4);
	auto local = skepu::Map<1>(inc); local(a, in); first(b, a); int trailing = 5; /* a comment */ int more = trailing + 1;
	second(a, in);
	a.flush(); b.flush();

	CHECK(after_first == 7);
	CHECK(after_second == 8);
	CHECK(trailing == 5);
	CHECK(more == 6);
	CHECK(a(0) == 2.f);
	CHECK(b(0) == 4.f);
}
}
}

// ======== types ========
namespace types
{

// ======== library_types ========

namespace library_types_part
{
// Types of the standard library of SkePU (skepu::filter) as elements of containers and parameters of user functions. They are declared in
// a header, not in the program: the precompiler gives the OpenCL code their names and definitions (the library does not have to).

namespace
{
	skepu::filter::RGBPixel brighten(skepu::filter::RGBPixel a, skepu::filter::RGBPixel b)
	{
		skepu::filter::RGBPixel r;
		r.r = (unsigned char)(a.r + b.r);
		r.g = (unsigned char)(a.g + b.g);
		r.b = (unsigned char)(a.b + b.b);
		return r;
	}

	float luminance(skepu::filter::HSVPixel p)
	{
		return p.v * 0.5f + p.s * 0.25f + p.h * 0.125f;
	}
}

TEST_CASE("types: library_types: Library types as elements of containers")
{
	const size_t n = 64;
	skepu::Vector<skepu::filter::RGBPixel> a(n), b(n), out(n);
	for (size_t i = 0; i < n; ++i)
	{
		a(i).r = (unsigned char)i; a(i).g = (unsigned char)(2 * i); a(i).b = 3;
		b(i).r = 1; b(i).g = 2; b(i).b = (unsigned char)i;
	}

	auto pixels = skepu::Map<2>(brighten);
	pixels(out, a, b);
	out.flush();
	for (size_t i = 0; i < n; ++i)
	{
		REQUIRE(out(i).r == (unsigned char)(i + 1));
		REQUIRE(out(i).g == (unsigned char)(2 * i + 2));
		REQUIRE(out(i).b == (unsigned char)(3 + i));
	}

	skepu::Vector<skepu::filter::HSVPixel> hsv(n);
	skepu::Vector<float> lum(n);
	for (size_t i = 0; i < n; ++i)
	{
		hsv(i).h = float(i); hsv(i).s = 0.5f; hsv(i).v = 2.0f;
	}
	auto light = skepu::Map<1>(luminance);
	light(lum, hsv);
	lum.flush();
	for (size_t i = 0; i < n; ++i)
		REQUIRE(lum(i) == Approx(1.0f + 0.125f + float(i) * 0.125f));
}
}

// ======== usertype ========

namespace usertype_part
{
struct Complex
{
	float re, im;
};

auto adder = skepu::Map<2>([](Complex lhs, Complex rhs) -> Complex
{
	Complex res;
	res.re = rhs.re + lhs.re;
	res.im = rhs.im + lhs.im;
	return res;
});

auto multer = skepu::Map<2>([](Complex rhs, Complex lhs) -> Complex
{
	Complex r;
	r.re = lhs.re * rhs.re - lhs.im * rhs.im;
	r.im = lhs.im * rhs.re + lhs.re * rhs.im;
	return r;
});

Complex add_c(Complex rhs, Complex lhs)
{
	Complex res;
	res.re = rhs.re + lhs.re;
	res.im = rhs.im + lhs.im;
	return res;
}

Complex mul_c(Complex rhs, Complex lhs)
{
	Complex r;
	r.re = lhs.re * rhs.re - lhs.im * rhs.im;
	r.im = lhs.im * rhs.re + lhs.re * rhs.im;
	return r;
}

auto other = skepu::Map<2>([](Complex rhs, Complex lhs) -> Complex
{
	Complex r;
	r = add_c(lhs, rhs);
	return r;
});

/* //TODO: struct templates in OpenCL
template<typename T>
struct MyType
{
	T val;
};

auto sumthin = skepu::Map<2>([](MyType<float> a, MyType<float> b) -> MyType<float>
{
	MyType<float> res;
	res.val = a.val + b.val;
	return res;
});
*/

[[skepu::userconstant]] [[maybe_unused]] constexpr float
	CENTER_X = -.5f,
	CENTER_Y = 0.f,
	SCALE = 2.5f;

[[skepu::userconstant]] [[maybe_unused]] constexpr size_t
	MAX_ITERS = 1000;

size_t mandelbrot_f(skepu::Index2D index, float height, float width)
{
	Complex a;
	a.re = (1.0 / width) * (index.col - (width * 0.5));
	a.im = (1.0 / height) * (index.row - (height * 0.5));
	Complex c = a;
	
	for (size_t i = 0; i < 1000; ++i)
	{
		a = add_c(mul_c(a, a), c);
		if ((a.re * a.re + a.im * a.im) > 4)
			return i;
	}
	return 1000;
}

auto mandelbroter = skepu::Map<0>(mandelbrot_f);

TEST_CASE("types: usertype: User type")
{
	const size_t size{100};

	skepu::Vector<Complex> v1(size), v2(size), r(size), sum(size);
	for (size_t i = 0; i < size; ++i)
	{
		v1(i).re = float(i);
		v1(i).im = float(i) + 1;
		v2(i).re = 2;
		v2(i).im = -1;
	}

	multer(r, v1, v2);
	other(sum, v1, v2);

	r.flush();
	sum.flush();
	for (size_t i = 0; i < size; ++i)
	{
		CHECK(r(i).re == Approx(float(i) * 2 + float(i) + 1));
		CHECK(r(i).im == Approx(-float(i) + 2 * (float(i) + 1)));
		CHECK(sum(i).re == Approx(float(i) + 2));
		CHECK(sum(i).im == Approx(float(i)));
	}
}
}

// ======== namespaced_types ========

namespace namespaced_types_part
{
// User types in namespaces, as parameters and results of user functions and as elements of
// containers. In OpenCL C the qualified C++ name (geometry::Point) is not an identifier: the generated
// kernel code must refer to the types by names that are defined there, whichever way the user
// function spells the type (qualified, unqualified in its own namespace, or through a typedef).

namespace geometry
{
	struct Point
	{
		float x, y;
	};

	namespace detail
	{
		struct Tagged
		{
			int id;
			float weight;
		};
	}

	using Real = float;

	// unqualified type names, as the standard library of SkePU (skepu::filter) spells them
	Point add_points(Point a, Point b)
	{
		Point r;
		r.x = a.x + b.x;
		r.y = a.y + b.y;
		return r;
	}

	Point scale_point(Point p, Point factor)
	{
		Point r;
		r.x = p.x * factor.x;
		r.y = p.y * factor.y;
		return r;
	}

	float squared_norm(Point p)
	{
		return p.x * p.x + p.y * p.y;
	}

	float sum_floats(float a, float b)
	{
		return a + b;
	}

	detail::Tagged tag_point(Point p, int id)
	{
		detail::Tagged t;
		t.id = id;
		t.weight = p.x + p.y;
		return t;
	}

	skepu::multiple<Point, detail::Tagged> split_tagged(detail::Tagged t)
	{
		Point p;
		p.x = t.weight;
		p.y = -t.weight;
		return skepu::ret(p, t);
	}

	Point stencil_sum(skepu::Region1D<Point> r)
	{
		Point s;
		s.x = r(-1).x + r(0).x + r(1).x;
		s.y = r(-1).y + r(0).y + r(1).y;
		return s;
	}

	float stencil_real(skepu::Region1D<Real> r)
	{
		return r(-1) + r(0) + r(1);
	}

	template<typename T>
	T mirrored(T p)
	{
		T r;
		r.x = -p.x;
		r.y = -p.y;
		return r;
	}

	float lookup_x(skepu::Index1D i, skepu::Vec<Point> points)
	{
		return points[points.size - 1 - i.i].x;
	}
}

// qualified type names
geometry::Point qualified_difference(geometry::Point a, geometry::Point b)
{
	geometry::Point r;
	r.x = a.x - b.x;
	r.y = a.y - b.y;
	return r;
}

auto add_map = skepu::Map<2>(geometry::add_points);
auto scale_map = skepu::Map<1>(geometry::scale_point);
auto difference_map = skepu::Map<2>(qualified_difference);
auto tag_map = skepu::Map<1>(geometry::tag_point);
auto split_map = skepu::Map<1>(geometry::split_tagged);
auto norm_sum = skepu::MapReduce<1>(geometry::squared_norm, geometry::sum_floats);
auto point_sum = skepu::Reduce(geometry::add_points);
auto stencil = skepu::MapOverlap(geometry::stencil_sum);
auto stencil_r = skepu::MapOverlap(geometry::stencil_real);
auto lookup = skepu::Map<0>(geometry::lookup_x);
auto mirror = skepu::Map<1>(geometry::mirrored<geometry::Point>);

static skepu::Vector<geometry::Point> points(size_t size)
{
	skepu::Vector<geometry::Point> v(size);
	for (size_t i = 0; i < size; ++i)
	{
		v(i).x = float(i);
		v(i).y = 2.f * float(i);
	}
	return v;
}

TEST_CASE("types: namespaced_types: Map with a namespaced type as element type and uniform")
{
	const size_t size{16};
	auto a = points(size), b = points(size);
	skepu::Vector<geometry::Point> sum(size), diff(size), scaled(size);

	add_map(sum, a, b);
	difference_map(diff, sum, a);

	geometry::Point factor;
	factor.x = 3.f;
	factor.y = 0.5f;
	scale_map(scaled, a, factor);

	sum.flush(); diff.flush(); scaled.flush();
	for (size_t i = 0; i < size; ++i)
	{
		CHECK(sum(i).x == 2.f * i);
		CHECK(sum(i).y == 4.f * i);
		CHECK(diff(i).x == float(i));
		CHECK(diff(i).y == 2.f * i);
		CHECK(scaled(i).x == 3.f * i);
		CHECK(scaled(i).y == 1.f * i);
	}
}

TEST_CASE("types: namespaced_types: Map from and to namespaced types in different namespaces")
{
	const size_t size{8};
	auto a = points(size);
	skepu::Vector<geometry::detail::Tagged> tagged(size);

	tag_map(tagged, a, 7);

	tagged.flush();
	for (size_t i = 0; i < size; ++i)
	{
		CHECK(tagged(i).id == 7);
		CHECK(tagged(i).weight == 3.f * i);
	}
}

TEST_CASE("types: namespaced_types: Map with several namespaced result types")
{
	const size_t size{8};
	auto a = points(size);
	skepu::Vector<geometry::detail::Tagged> tagged(size), tagged_back(size);
	skepu::Vector<geometry::Point> split(size);

	tag_map(tagged, a, 2);
	split_map(split, tagged_back, tagged);

	split.flush(); tagged_back.flush();
	for (size_t i = 0; i < size; ++i)
	{
		CHECK(split(i).x == 3.f * i);
		CHECK(split(i).y == -3.f * i);
		CHECK(tagged_back(i).id == 2);
		CHECK(tagged_back(i).weight == 3.f * i);
	}
}

// No Scan of a struct type: the OpenCL kernel has a literal 0 in the place of the identity.
TEST_CASE("types: namespaced_types: MapReduce and Reduce of a namespaced type")
{
	const size_t size{10};
	auto a = points(size);

	float expected_norm = 0.f;
	for (size_t i = 0; i < size; ++i)
		expected_norm += float(i) * float(i) * 5.f;
	const float norm = norm_sum(a);
	CHECK(norm == expected_norm);

	geometry::Point total = point_sum(a);
	CHECK(total.x == 45.f);
	CHECK(total.y == 90.f);
}

TEST_CASE("types: namespaced_types: MapOverlap with regions of a namespaced type and of a typedef")
{
	const size_t size{12};
	auto a = points(size);
	skepu::Vector<geometry::Point> out(size);
	skepu::Vector<float> reals(size, 1.f), real_out(size);

	stencil.setOverlap(1);
	stencil.setEdgeMode(skepu::Edge::Pad);
	geometry::Point zero;
	zero.x = 0.f;
	zero.y = 0.f;
	stencil.setPad(zero);
	stencil(out, a);

	stencil_r.setOverlap(1);
	stencil_r.setEdgeMode(skepu::Edge::Pad);
	stencil_r.setPad(0.f);
	stencil_r(real_out, reals);

	out.flush(); real_out.flush();
	for (size_t i = 0; i < size; ++i)
	{
		const bool edge = (i == 0 || i == size - 1);
		const float expected_x = (i == 0) ? 1.f : (i == size - 1) ? 2.f * i - 1.f : 3.f * i;
		CHECK(out(i).x == expected_x);
		CHECK(real_out(i) == (edge ? 2.f : 3.f));
	}
}

TEST_CASE("types: namespaced_types: Random access to a container of a namespaced type")
{
	const size_t size{9};
	auto a = points(size);
	skepu::Vector<float> out(size);

	lookup(out, a);

	out.flush();
	for (size_t i = 0; i < size; ++i)
		CHECK(out(i) == float(size - 1 - i));
}

TEST_CASE("types: namespaced_types: Map with a user function template instantiated with a namespaced type")
{
	const size_t size{8};
	auto a = points(size);
	skepu::Vector<geometry::Point> out(size);

	mirror(out, a);

	out.flush();
	for (size_t i = 0; i < size; ++i)
	{
		CHECK(out(i).x == -float(i));
		CHECK(out(i).y == -2.f * i);
	}
}
}

// ======== namespaced_types_same_name ========

namespace namespaced_types_same_name_part
{
// Two different types with the same name in different namespaces, used in one kernel.

namespace first
{
	struct Value
	{
		float v;
	};
}

namespace second
{
	struct Value
	{
		int a, b;
	};

	namespace nested
	{
		struct Value
		{
			float x, y, z;
		};
	}
}

second::Value combine(first::Value f, second::nested::Value n)
{
	second::Value r;
	r.a = (int)f.v;
	r.b = (int)(n.x + n.y + n.z);
	return r;
}

auto combine_map = skepu::Map<2>(combine);

TEST_CASE("types: namespaced_types_same_name: Types with the same name in different namespaces")
{
	const size_t size{10};
	skepu::Vector<first::Value> f(size);
	skepu::Vector<second::nested::Value> n(size);
	skepu::Vector<second::Value> r(size);
	for (size_t i = 0; i < size; ++i)
	{
		f(i).v = float(i);
		n(i).x = 1.f; n(i).y = 2.f; n(i).z = float(i);
	}

	combine_map(r, f, n);

	r.flush();
	for (size_t i = 0; i < size; ++i)
	{
		CHECK(r(i).a == int(i));
		CHECK(r(i).b == int(3 + i));
	}
}
}
}

// ======== namespace ========

namespace namespace_part
{
// Test 1
namespace ufs1
{
	int mult_1(int a, int b)
	{
		return a * b;
	}
}

auto instance1 = skepu::Map<2>(ufs1::mult_1); // works (either qualified or unqualified)



// Test 2
namespace ufs2
{
	int inner_mult_2(int a, int b)
	{
		return a * b;
	}
}


int mult_2(int a, int b)
{
	return ufs2::inner_mult_2(a, b); // works (either qualified or unqualified)
}

auto instance2 = skepu::Map<2>(mult_2); // works



// Test 3
namespace skel
{
	int mult_3(int a, int b)
	{
		return a * b;
	}

	auto instance3 = skepu::Map<2>(mult_3); // works
}



TEST_CASE("namespace: Namespaced skeleton instantiations")
{
	const size_t size{100};

	skepu::Vector<int> v1(size, 3), v2(size, 7), r(size);

	instance1(r, v1, v2);
  r.flush();
  CHECK(r(0) == 21);
	
	instance2(r, v1, v2);
  r.flush();
  CHECK(r(0) == 21);
	
	skel::instance3(r, v1, v2);
  r.flush();
  CHECK(r(0) == 21);
}
}


// ======== objectoriented ========

namespace objectoriented_part
{
template<typename T>
class TestClass
{
	T _val;
	
public:
	
	TestClass(T val): _val{val}
	{}
	
	// Skeletons can be "hidden" inside classes like this.
	// The skeleton instance can also be declared static.
	skepu::Vector<T> scale(skepu::Vector<T> &v)
	{
		auto skel = skepu::Map<1>([](T e, T scale){ return e * scale; });
		skepu::Vector<T> res(v.size());
		return skel(res, v, this->_val);
	}
	
};



TEST_CASE("objectoriented: Object-oriented SkePU usage")
{
	const size_t size{100};
	
	skepu::Vector<int> v1(size);
	
	v1.flush();
	for (size_t i = 0; i < size; ++i)
	{
		v1(i) = i;
	}
	
	TestClass<int> test(5);
	
	auto res = test.scale(v1);
	
	res.flush();
	for (size_t i = 0; i < size; ++i)
		CHECK(res(i) == 5 * int(i));
}
}
