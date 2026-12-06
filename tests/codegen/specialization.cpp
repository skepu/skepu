// skepu::KernelSpecialization: the same results from specialized and generic kernels, and builds only in its scope
#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <test_helper_automatic_setup.hpp>
#include <vector>

int mapped(skepu::Index1D i, int a, const skepu::Mat<int> m, int factor) { return a * factor + m(i.i % m.rows, i.i % m.cols); }
int near1(skepu::Region1D<int> r) { return r(-1) + 2 * r(0) - r(1); }
int near2(skepu::Region2D<int> r) { return r(-1, 0) + 2 * r(0, 0) - r(0, 1); }
int near4(skepu::Region4D<int> r, int factor) { return factor * (r(-1, 0, 0, 0) + r(0, 0, 0, 1)) + r(0, 0, 0, 0); }
int pooled(skepu::Pool2D<int> p)
{
	int sum = 0;
	for (int i = 0; i < p.si; ++i)
		for (int j = 0; j < p.sj; ++j)
			sum += p(i, j);
	return sum;
}
int multiply(int a, int b) { return a * b; }
int add(int a, int b) { return a + b; }
int larger(int a, int b) { return a > b ? a : b; }
int column_value(skepu::Index1D col, skepu::Slice1D<int> row) { return row(col.i); }
int bump(int a, int step) { return a + step; }

auto map_proxy = skepu::Map<1>(mapped);
auto overlap1 = skepu::MapOverlap(near1);
auto overlap_rows = skepu::MapOverlap(near1);
auto overlap2 = skepu::MapOverlap(near2);
auto overlap4 = skepu::MapOverlap(near4);
auto pool = skepu::MapPool(pooled);
auto mapreduce = skepu::MapReduce<2>(multiply, add);
auto partial = skepu::MapReduce(column_value, add);
auto reduce = skepu::Reduce(add);
auto reduce_both = skepu::Reduce(add, larger);
auto scan = skepu::Scan(add);
auto pairs = skepu::MapPairs<1, 1>(multiply);
auto bumped = skepu::Map<1>(bump);

namespace
{
	template<typename C>
	void fill(C &c, int step)
	{
		skepu::external([&] { for (size_t i = 0; i < c.size(); ++i) c.getAddress()[i] = (int)((i * step) % 23) - 7; }, skepu::write(c));
	}

	template<typename C>
	void take(std::vector<long> &results, C &c)
	{
		c.flush();
		results.insert(results.end(), c.getAddress(), c.getAddress() + c.size());
	}

	// every skeleton once, on containers whose sizes follow from n
	std::vector<long> run(size_t n, int factor)
	{
		std::vector<long> results;
		skepu::Vector<int> a(n * 8), b(n * 8), c(n * 8), columns(n), horizontal(n + 3);
		skepu::Matrix<int> m(n, n + 1), out(n, n + 1), proxy(3, 5), pooled_out(n / 2, (n + 1) / 2), product(n * 8, n + 3);
		skepu::Tensor4<int> t(4, n, 3, 5), t_out(4, n, 3, 5);
		fill(a, 3); fill(b, 5); fill(m, 7); fill(proxy, 11); fill(t, 13); fill(horizontal, 3);

		map_proxy(c, a, proxy, factor);
		take(results, c);
		overlap1.setOverlap(1);
		overlap1.setEdgeMode(skepu::Edge::Duplicate);
		overlap1(c, a);
		take(results, c);
		overlap_rows.setOverlap(1);
		overlap_rows.setOverlapMode(skepu::Overlap::RowWise);
		overlap_rows.setEdgeMode(skepu::Edge::Cyclic);
		overlap_rows(out, m);
		take(results, out);
		overlap2.setOverlap(1, 1);
		overlap2.setEdgeMode(skepu::Edge::Pad);
		overlap2.setPad(2);
		overlap2(out, m);
		take(results, out);
		overlap4.setOverlap(1, 0, 0, 1);
		overlap4.setEdgeMode(skepu::Edge::Duplicate);
		overlap4(t_out, t, factor);
		take(results, t_out);
		pool.setPoolSizeAndStride(2);
		pool(pooled_out, m);
		take(results, pooled_out);
		results.push_back(mapreduce(a, b));
		partial(columns, m);
		take(results, columns);
		results.push_back(reduce(a));
		results.push_back(reduce_both(m));
		scan(c, a);
		take(results, c);
		pairs(product, a, horizontal);
		take(results, product);
		return results;
	}

	void setBackends(skepu::BackendSpec const &spec)
	{
		map_proxy.setBackend(spec); overlap1.setBackend(spec); overlap_rows.setBackend(spec); overlap2.setBackend(spec); overlap4.setBackend(spec);
		pool.setBackend(spec); mapreduce.setBackend(spec); partial.setBackend(spec); reduce.setBackend(spec); reduce_both.setBackend(spec);
		scan.setBackend(spec); pairs.setBackend(spec);
	}

	void resetBackends()
	{
		map_proxy.resetBackend(); overlap1.resetBackend(); overlap_rows.resetBackend(); overlap2.resetBackend(); overlap4.resetBackend();
		pool.resetBackend(); mapreduce.resetBackend(); partial.resetBackend(); reduce.resetBackend(); reduce_both.resetBackend();
		scan.resetBackend(); pairs.resetBackend();
	}

	std::vector<long> reference(size_t n, int factor)
	{
		setBackends(skepu::BackendSpec{skepu::Backend::Type::CPU});
		std::vector<long> results = run(n, factor);
		resetBackends();
		return results;
	}
}

TEST_CASE("specialized kernels give the results of generic ones", "[skip-hybrid]")
{
	const std::vector<long> expected = reference(12, 3);
	CHECK(run(12, 3) == expected);
	CHECK(skepu::KernelSpecialization::built() == 0);

	size_t built = 0;
	{
		skepu::KernelSpecialization specialization;
		CHECK(run(12, 3) == expected);
		built = skepu::KernelSpecialization::built();
#if !defined(SKEPU_OPENCL) && !defined(SKEPU_METAL)
		CHECK(built == 0);
#elif !defined(SKEPU_HYBRID) // (hybrid execution may give a device nothing)
		CHECK(built >= 12);  // a kernel or more of every skeleton
#endif
		// the same values use the kernels that are built, and a value of the program is not built in
		CHECK(run(12, 3) == expected);
		CHECK(run(12, 5) == reference(12, 5));
		CHECK(skepu::KernelSpecialization::built() == built);
	}

	CHECK(run(12, 3) == expected);
	// other sizes: the generic kernels
	CHECK(run(18, 3) == reference(18, 3));
	CHECK(skepu::KernelSpecialization::built() == built);

	// and built for them too in another scope
	skepu::KernelSpecialization specialization;
	CHECK(run(18, 3) == reference(18, 3));
	CHECK(run(12, 3) == expected);
}

TEST_CASE("values of the program are not built into a kernel", "[skip-hybrid]")
{
	const size_t n = 12;
	skepu::Vector<int> a(n * 8, 2), b(n * 8, 3), c(n * 8);
	skepu::Matrix<int> m(n, n + 1, 4), out(n, n + 1);

	// the pad of an overlap, the start values of reductions and of a scan, a uniform argument
	auto calls = [&](int value)
	{
		std::vector<long> results;
		overlap2.setOverlap(1, 1);
		overlap2.setEdgeMode(skepu::Edge::Pad);
		overlap2.setPad(value);
		overlap2(out, m);
		take(results, out);
		mapreduce.setStartValue(value);
		results.push_back(mapreduce(a, b));
		reduce.setStartValue(value);
		results.push_back(reduce(a));
		scan.setStartValue(value);
		scan.setScanMode(skepu::ScanMode::Exclusive);
		scan(c, a);
		take(results, c);
		bumped(c, a, value);
		take(results, c);
		return results;
	};

	skepu::KernelSpecialization specialization;
	calls(1);
	const size_t built = skepu::KernelSpecialization::built();
	const std::vector<long> results = calls(5);
	CHECK(skepu::KernelSpecialization::built() == built);

	setBackends(skepu::BackendSpec{skepu::Backend::Type::CPU});
	bumped.setBackend(skepu::BackendSpec{skepu::Backend::Type::CPU});
	CHECK(calls(5) == results);
	resetBackends();
	bumped.resetBackend();

	mapreduce.setStartValue(0);
	reduce.setStartValue(0);
	scan.setStartValue(0);
	scan.setScanMode(skepu::ScanMode::Inclusive);
}

// no host access between the calls: launches of several kernels of one instance are queued at the same time
TEST_CASE("queued launches keep their kernels and arguments")
{
	const size_t sizes[3] = {1000, 1001, 100000}, rounds = 200;
	skepu::Vector<int> a(sizes[0], 1), b(sizes[1], 2), c(sizes[2], 3);
	const size_t before = skepu::KernelSpecialization::built();
	{
		skepu::KernelSpecialization specialization;
		bumped(a, a, 0);
		bumped(b, b, 0);
	}
#if (defined(SKEPU_OPENCL) || defined(SKEPU_METAL)) && !defined(SKEPU_HYBRID)
	CHECK(skepu::KernelSpecialization::built() >= before + 2); // more with several devices
#endif
	for (size_t i = 0; i < rounds; ++i)
	{
		bumped(a, a, (int)i);       // specialized for its size
		bumped(b, b, 2 * (int)i);   // specialized for another
		bumped(c, c, 3 * (int)i);   // generic
	}
	a.flush();
	b.flush();
	c.flush();
	const int sum = (int)(rounds * (rounds - 1) / 2);
	size_t wrong = 0;
	for (size_t i = 0; i < a.size(); ++i) wrong += a(i) != 1 + sum;
	for (size_t i = 0; i < b.size(); ++i) wrong += b(i) != 2 + 2 * sum;
	for (size_t i = 0; i < c.size(); ++i) wrong += c(i) != 3 + 3 * sum;
	CHECK(wrong == 0);
}
