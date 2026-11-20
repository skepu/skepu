#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <tuple>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

// The constness of a sparse matrix concerns its values: a call may align a const input to the pattern of the call, and restores it
float plus_f(float a, float b) { return a + b; }
float add1_f(float a) { return a + 1; }
float first_of_row(skepu::Index1D i, const skepu::SparseMat<float> m) { return m.data[m.row_offsets[i.i]]; }

using Entries = std::vector<std::tuple<size_t, size_t, float>>;

static skepu::SparseMatrix<float> sparse(const Entries &entries)
{
	return skepu::SparseMatrix<float>::from_coo(2, 3, entries);
}

auto add_one = skepu::Map<1>(add1_f);
auto add_values = skepu::Map<2>(plus_f);
auto first_values = skepu::Map<0>(first_of_row);
auto union_sum = skepu::Map<2>(plus_f);
auto row_sums = skepu::Reduce(plus_f);

TEST_CASE("A const SparseMatrix as an input")
{
	const auto a = sparse({{0, 0, 1}, {0, 2, 2}, {1, 1, 3}});
	const auto b = sparse({{0, 0, 10}, {0, 2, 20}, {1, 1, 30}});
	skepu::SparseMatrix<float> inc(a.pattern()), sum(a.pattern());
	add_one(inc, a);
	add_values(sum, a, b);
	inc.values().flush();
	sum.values().flush();
	CHECK(inc.values()(0) == 2);
	CHECK(sum.values()(2) == 33);
}

TEST_CASE("A const SparseMatrix as a proxy and in a Reduce")
{
	const auto a = sparse({{0, 0, 1}, {0, 2, 2}, {1, 1, 3}});
	skepu::Vector<float> first(2), rows(2);
	first_values(first, a);
	row_sums(rows, a);
	first.flush();
	rows.flush();
	CHECK(first(0) == 1);
	CHECK(first(1) == 3);
	CHECK(rows(0) == 3);
	CHECK(rows(1) == 3);
}

TEST_CASE("A const SparseMatrix of another pattern is aligned for the call and restored")
{
	const auto a = sparse({{0, 0, 1}, {0, 2, 2}, {1, 1, 3}});
	const auto c = sparse({{0, 1, 5}});
	const auto pattern = a.pattern();
	const float *values = a.values().getAddress();
	union_sum.setSparsePolicy(skepu::SparsePolicy::Union);
	skepu::SparseMatrix<float> out;
	union_sum(out, a, c);
	CHECK(out.nnz() == 4);
	CHECK(a.pattern() == pattern);
	CHECK(a.values().getAddress() == values);
	CHECK(a.nnz() == 3);
	CHECK(c.nnz() == 1);
}

} // namespace
