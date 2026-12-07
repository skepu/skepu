#pragma once
#include "../../external/catch2/catch.hpp"
#include <skepu>

// Checks of the skeletons for a user type T. T needs, found by argument-dependent lookup:
//   T fill_val(T, size_t i)    a value from an index (members set by distinct formulas)
//   int fold_val(T)            a weighted sum of all members
//   T comb_val(T, T)           commutative and associative (sum, or maximum for narrow members)
// The host computes the expected values with the same functions.
namespace ut
{
inline int val(size_t i, int k) { return (int)((i * 3 + k) % 7) + 1; }
int plus_i(int a, int b) { return a + b; }

template<typename T> T gen(skepu::Index1D i) { T r{}; return fill_val(r, i.i); }
template<typename T> T gen2(skepu::Index2D i) { T r{}; return fill_val(r, i.row * 13 + i.col); }
template<typename T> int fold_of(T x) { return fold_val(x); }
template<typename T> T plusu(T e, T u) { return comb_val(e, u); }
template<typename T> T rot(skepu::Index1D i, const skepu::Vec<T> v) { return v[(i.i + 1) % v.size]; }
template<typename T> T ov(skepu::Region1D<T> r) { return comb_val(comb_val(r(-1), r(0)), r(1)); }
template<typename T> T pr(T v, T h) { return comb_val(v, h); }
template<typename T> int size_of(T) { return (int)sizeof(T); }
template<typename T> T comb_of(T a, T b) { return comb_val(a, b); }

template<typename T> T mk(size_t i) { T r{}; return fill_val(r, i); }
template<typename T> int fo(T x) { return fold_val(x); }
template<typename T> T co(T a, T b) { return comb_val(a, b); }

template<typename T>
void check_map()
{
	auto m_gen = skepu::Map<0>(gen<T>);
	auto m_fold = skepu::Map<1>(fold_of<T>);
	auto m_plusu = skepu::Map<1>(plusu<T>);
	auto m_rot = skepu::Map<0>(rot<T>);
	auto m_size = skepu::Map<1>(size_of<T>);
	const size_t n = 1000;
	skepu::Vector<T> v(n), w(n), z(n);
	skepu::Vector<int> f(n), sizes(n);
	m_gen(v);
	m_fold(f, v);
	m_size(sizes, v);
	m_plusu(w, v, mk<T>(5));
	m_rot(z, v);
	v.updateHost(); w.updateHost(); z.updateHost(); f.updateHost(); sizes.updateHost();
	bool ok = true;
	for (size_t i = 0; i < n; ++i)
	{
		ok &= fo(v(i)) == fo(mk<T>(i));
		ok &= f(i) == fo(mk<T>(i));
		ok &= sizes(i) == (int)sizeof(T);
		ok &= fo(w(i)) == fo(co(mk<T>(i), mk<T>(5)));
		ok &= fo(z(i)) == fo(mk<T>((i + 1) % n));
	}
	CHECK(ok);
}

template<typename T>
void check_reductions()
{
	auto m_gen = skepu::Map<0>(gen<T>);
	auto r_comb = skepu::Reduce(comb_of<T>);
	auto mr_fold = skepu::MapReduce<1>(fold_of<T>, plus_i);
	auto mr_comb = skepu::MapReduce<1>(plusu<T>, comb_of<T>);
	auto s_comb = skepu::Scan(comb_of<T>);
	const size_t n = 1000;
	skepu::Vector<T> v(n), p(n);
	m_gen(v);
	T sum = mk<T>(0);
	int folds = fo(mk<T>(0));
	for (size_t i = 1; i < n; ++i) { sum = co(sum, mk<T>(i)); folds += fo(mk<T>(i)); }
	const T reduced = r_comb(v);
	CHECK(fo(reduced) == fo(sum));
	const int folded = mr_fold(v);
	CHECK(folded == folds);
	T expected = co(mk<T>(0), mk<T>(5));
	for (size_t i = 1; i < n; ++i) expected = co(expected, co(mk<T>(i), mk<T>(5)));
	const T mapreduced = mr_comb(v, mk<T>(5));
	CHECK(fo(mapreduced) == fo(expected));
	s_comb.setScanMode(skepu::ScanMode::Inclusive);
	s_comb(p, v);
	p.updateHost();
	T running = mk<T>(0);
	bool ok = fo(p(0)) == fo(running);
	for (size_t i = 1; i < n; ++i) { running = co(running, mk<T>(i)); ok &= fo(p(i)) == fo(running); }
	CHECK(ok);
}

template<typename T>
void check_overlap_pairs_matrix()
{
	auto m_gen = skepu::Map<0>(gen<T>);
	auto m_gen2 = skepu::Map<0>(gen2<T>);
	auto o = skepu::MapOverlap(ov<T>);
	auto p = skepu::MapPairs<1, 1>(pr<T>);
	const size_t n = 300;
	skepu::Vector<T> v(n), out(n);
	m_gen(v);
	o.setOverlap(1);
	o.setEdgeMode(skepu::Edge::Duplicate);
	o(out, v);
	out.updateHost();
	bool ok = true;
	for (size_t i = 0; i < n; ++i)
		ok &= fo(out(i)) == fo(co(co(mk<T>(i > 0 ? i - 1 : 0), mk<T>(i)), mk<T>(i + 1 < n ? i + 1 : n - 1)));
	CHECK(ok);

	const size_t rows = 17, cols = 23;
	skepu::Vector<T> col(rows), row(cols);
	skepu::Matrix<T> pairs(rows, cols), grid(rows, cols);
	m_gen(col); m_gen(row);
	p(pairs, col, row);
	m_gen2(grid);
	pairs.updateHost(); grid.updateHost();
	ok = true;
	for (size_t i = 0; i < rows; ++i)
		for (size_t j = 0; j < cols; ++j)
		{
			ok &= fo(pairs(i, j)) == fo(co(mk<T>(i), mk<T>(j)));
			ok &= fo(grid(i, j)) == fo(mk<T>(i * 13 + j));
		}
	CHECK(ok);
}
}
