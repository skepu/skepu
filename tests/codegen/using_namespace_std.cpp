// The SkePU headers included after `using namespace std;` must not be ambiguous with the standard library (std::bool_constant, std::get,
// std::conjunction, ...), or break it for types of SkePU.

#include "../../external/catch2/catch.hpp"
#include <map>
#include <tuple>
#include <type_traits>
#include <utility>

using namespace std;

#include <skepu>
#include <test_helper_automatic_setup.hpp>

namespace
{
	int add_one(int a)
	{
		return a + 1;
	}

	int sum_of(int a, int b)
	{
		return a + b;
	}

	auto increment = skepu::Map<1>(add_one);
	auto sum = skepu::Reduce(sum_of);
}

TEST_CASE("using namespace std: skeletons")
{
	skepu::Vector<int> v(10, 1), r(10);
	increment(r, v);
	r.flush();
	CHECK(r(0) == 2);
	const int total = sum(r);
	CHECK(total == 20);
}

TEST_CASE("using namespace std: the standard names are the standard ones")
{
	static_assert(is_same<bool_constant<true>, integral_constant<bool, true>>::value, "");
	static_assert(conjunction<true_type, true_type>::value, "");
	static_assert(!disjunction<false_type, false_type>::value, "");
	static_assert(is_same<index_sequence<0, 1>, make_index_sequence<2>>::value, "");
	auto t = make_tuple(1, 2.5, 'c');
	CHECK(get<1>(t) == 2.5);
}

TEST_CASE("using namespace std: structured bindings of standard types that hold SkePU types")
{
	map<int, skepu::Vector<int>> m;
	m.emplace(1, skepu::Vector<int>(3, 7));
	auto &&[key, vec] = *m.begin();
	CHECK(key == 1);
	CHECK(vec.size() == 3);

	pair<skepu::Vector<int>, int> p(skepu::Vector<int>(2, 1), 5);
	auto &[first, second] = p;
	CHECK(first.size() == 2);
	CHECK(second == 5);
}
