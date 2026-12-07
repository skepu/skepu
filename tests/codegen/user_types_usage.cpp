#include <user_type_checks.hpp>
#include <test_helper_automatic_setup.hpp>

// A user type where it is not an element: a user constant, a member of a multiple result, a uniform of Map and MapOverlap, an element of a Matrix as
// random access, and of a 2D overlap.
namespace usage
{
struct Pt { char tag; int x; float y; };

[[skepu::userconstant]] constexpr Pt origin = {3, 40, 5.0f};
Pt p0;
Pt fill_val(Pt o, size_t i) { o.tag = ut::val(i, 0); o.x = ut::val(i, 1); o.y = ut::val(i, 2); return o; }
int fold_val(Pt p) { return p.tag + 2 * p.x + 3 * (int)p.y; }
Pt comb_val(Pt a, Pt b) { Pt r; r.tag = a.tag > b.tag ? a.tag : b.tag; r.x = a.x + b.x; r.y = a.y + b.y; return r; }

skepu::multiple<Pt, int> both(skepu::Index1D i) { Pt p = {0}; p = fill_val(p, i.i); return skepu::ret(p, fold_val(p)); }
Pt at_matrix(skepu::Index2D i, const skepu::Mat<Pt> m) { return m.data[i.col * m.cols + i.row]; }
Pt overlap2d(skepu::Region2D<Pt> r) { return comb_val(comb_val(r(-1, 0), r(0, 0)), r(1, 0)); }
Pt overlap_uniform(skepu::Region1D<Pt> r, Pt extra) { return comb_val(comb_val(r(-1), r(0)), extra); }

Pt shifted(skepu::Index1D i) { Pt p; p.tag = origin.tag + (char)i.i; p.x = origin.x + (int)i.i; p.y = origin.y; return p; }
auto m_shifted = skepu::Map<0>(shifted);
auto m_both = skepu::Map<0>(both);
auto m_at = skepu::Map<0>(at_matrix);
auto o_2d = skepu::MapOverlap(overlap2d);
auto o_uniform = skepu::MapOverlap(overlap_uniform);

TEST_CASE("user_types_usage: A user constant of struct type")
{
	const size_t n = 100;
	skepu::Vector<Pt> v(n);
	m_shifted(v);
	v.updateHost();
	bool ok = true;
	for (size_t i = 0; i < n; ++i)
		ok &= v(i).tag == origin.tag + (char)i && v(i).x == origin.x + (int)i && v(i).y == origin.y;
	CHECK(ok);
}

TEST_CASE("user_types_usage: A struct in a multiple result")
{
	const size_t n = 100;
	skepu::Vector<Pt> v(n);
	skepu::Vector<int> f(n);
	m_both(v, f);
	v.updateHost(); f.updateHost();
	bool ok = true;
	for (size_t i = 0; i < n; ++i)
		ok &= fold_val(v(i)) == fold_val(fill_val(p0, i)) && f(i) == fold_val(v(i));
	CHECK(ok);
}

TEST_CASE("user_types_usage: A matrix of structs as random access")
{
	const size_t rows = 9, cols = 9;
	skepu::Matrix<Pt> m(rows, cols), t(rows, cols);
	for (size_t i = 0; i < rows * cols; ++i) m.data()[i] = fill_val(p0, i);
	m_at(t, m);
	t.updateHost();
	bool ok = true;
	for (size_t i = 0; i < rows; ++i)
		for (size_t j = 0; j < cols; ++j)
			ok &= fold_val(t(i, j)) == fold_val(m(j, i));
	CHECK(ok);
}

TEST_CASE("user_types_usage: 2D overlap of structs, and a uniform struct in a 1D overlap", "[skip-hybrid]")
{
	const size_t rows = 12, cols = 15;
	skepu::Matrix<Pt> m(rows, cols), r(rows, cols);
	for (size_t i = 0; i < rows * cols; ++i) m.data()[i] = fill_val(p0, i);
	o_2d.setOverlap(1, 0);
	o_2d.setEdgeMode(skepu::Edge::Duplicate);
	o_2d(r, m);
	r.updateHost();
	bool ok = true;
	for (long i = 0; i < (long)rows; ++i)
		for (long j = 0; j < (long)cols; ++j)
		{
			const long up = i > 0 ? i - 1 : 0, down = i + 1 < (long)rows ? i + 1 : rows - 1;
			ok &= fold_val(r(i, j)) == fold_val(comb_val(comb_val(m(up, j), m(i, j)), m(down, j)));
		}
	CHECK(ok);

	const size_t n = 100;
	skepu::Vector<Pt> v(n), o(n);
	for (size_t i = 0; i < n; ++i) v(i) = fill_val(p0, i);
	o_uniform.setOverlap(1);
	o_uniform.setEdgeMode(skepu::Edge::Duplicate);
	o_uniform(o, v, fill_val(p0, 7));
	o.updateHost();
	ok = true;
	for (size_t i = 0; i < n; ++i)
		ok &= fold_val(o(i)) == fold_val(comb_val(comb_val(v(i > 0 ? i - 1 : 0), v(i)), fill_val(p0, 7)));
	CHECK(ok);
}
}
