// A user function receives a skepu::Random<N> by value: a copy of the stream, positioned at the element, that is private to the invocation.
// The values of an element are a function of the state of the attached PRNG at the call and of the position of the element.

#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <skepu-lib/io.hpp>
#include <test_helper_automatic_setup.hpp>

namespace random_value_basic_part
{

int draw(skepu::Random<1> prng, int) { return prng.get() % 100; }
int draw_indexed(skepu::Index1D, skepu::Random<1> prng, int) { return prng.get() % 100; }
int draw_without_input(skepu::Random<1> prng) { return prng.get() % 100; }
int draw_pair(skepu::Random<1> prng, int, int) { return prng.get() % 100; }
int add(int a, int b) { return a + b; }
int draw_overlap_1d(skepu::Random<1> prng, skepu::Region1D<int>) { return prng.get() % 100; }
int draw_overlap_2d(skepu::Random<1> prng, skepu::Region2D<int>) { return prng.get() % 100; }

auto mapper = skepu::Map(draw);
auto mapper_indexed = skepu::Map(draw_indexed);
auto mapper_lambda = skepu::Map([](skepu::Random<1> prng, int) { return (int)(prng.get() % 100); });
auto mapper_reduce = skepu::MapReduce(draw, add);
auto mapper_reduce_zero = skepu::MapReduce(draw_without_input, add);
auto mapper_pairs = skepu::MapPairs(draw_pair);
auto overlap_1d = skepu::MapOverlap(draw_overlap_1d);
auto overlap_2d = skepu::MapOverlap(draw_overlap_2d);

TEST_CASE("random_value: Map")
{
	const size_t size{10};
	skepu::Vector<int> in(size, 0), out(size);
	skepu::PRNG prng, ref_prng;
	mapper.setPRNG(prng);
	mapper(out, in);
	skepu::external(skepu::read(out), [&] { for (size_t i = 0; i < size; ++i) CHECK(out(i) == ref_prng.get() % 100); });
	CHECK(prng.get() == ref_prng.get());
}

TEST_CASE("random_value: Map, indexed and lambda")
{
	const size_t size{10};
	skepu::Vector<int> in(size, 0), out(size), out_lambda(size);
	skepu::PRNG prng, ref_prng, lambda_prng;
	mapper_indexed.setPRNG(prng);
	mapper_indexed(out, in);
	mapper_lambda.setPRNG(lambda_prng);
	mapper_lambda(out_lambda, in);
	skepu::external(skepu::read(out, out_lambda), [&]
	{
		for (size_t i = 0; i < size; ++i)
		{
			const int expected = ref_prng.get() % 100;
			CHECK(out(i) == expected);
			CHECK(out_lambda(i) == expected);
		}
	});
}

TEST_CASE("random_value: MapReduce, MapPairs")
{
	const size_t size{20};
	skepu::Vector<int> in(size, 0);
	skepu::PRNG prng, ref_prng;
	mapper_reduce.setPRNG(prng);
	const auto reduced = mapper_reduce(in);
	int expected = 0;
	for (size_t i = 0; i < size; ++i)
		expected += ref_prng.get() % 100;
	CHECK(static_cast<bool>(reduced == expected));
	CHECK(prng.get() == ref_prng.get());

	skepu::PRNG zero_prng, zero_ref;
	mapper_reduce_zero.setPRNG(zero_prng);
	mapper_reduce_zero.setDefaultSize(size);
	const auto zero_reduced = mapper_reduce_zero();
	int zero_expected = 0;
	for (size_t i = 0; i < size; ++i)
		zero_expected += zero_ref.get() % 100;
	CHECK(static_cast<bool>(zero_reduced == zero_expected));

	skepu::Vector<int> v(4, 0), h(5, 0);
	skepu::Matrix<int> out(4, 5);
	skepu::PRNG pairs_prng, pairs_ref;
	mapper_pairs.setPRNG(pairs_prng);
	mapper_pairs(out, v, h);
	skepu::external(skepu::read(out), [&] { for (size_t i = 0; i < 4; ++i) for (size_t j = 0; j < 5; ++j) CHECK(out(i, j) == pairs_ref.get() % 100); });
}

TEST_CASE("random_value: MapOverlap")
{
	skepu::Vector<int> in(10, 0), out(10);
	skepu::PRNG prng, ref_prng;
	overlap_1d.setOverlap(1);
	overlap_1d.setPRNG(prng);
	overlap_1d(out, in);
	skepu::external(skepu::read(out), [&] { for (size_t i = 0; i < 10; ++i) CHECK(out(i) == ref_prng.get() % 100); });

	skepu::Matrix<int> in2(4, 5, 0), out2(4, 5);
	skepu::PRNG prng2, ref_prng2;
	overlap_2d.setOverlap(1, 1);
	overlap_2d.setPRNG(prng2);
	overlap_2d(out2, in2);
	skepu::external(skepu::read(out2), [&] { for (size_t i = 0; i < 4; ++i) for (size_t j = 0; j < 5; ++j) CHECK(out2(i, j) == ref_prng2.get() % 100); });
}

} // namespace random_value_basic_part

namespace random_value_positional_part
{

// Fewer values than declared, and more: the values of an element do not depend on the draws of the other elements
int draw_one_of_two(skepu::Random<2> prng, int) { return prng.get() % 100; }
int draw_second_of_one(skepu::Random<1> prng, int)
{
	prng.get();
	return prng.get() % 100;
}

auto fewer_draws = skepu::Map(draw_one_of_two);
auto more_draws = skepu::Map(draw_second_of_one);

// The value at a position of the sequence of a stream with the default seed
static int value_at(size_t position)
{
	skepu::PRNG stream;
	stream.forward(position);
	return stream.get() % 100;
}

TEST_CASE("random_value: a user function that draws fewer values than declared")
{
	const size_t size{10};
	skepu::Vector<int> in(size, 0), out(size);
	skepu::PRNG prng;
	fewer_draws.setPRNG(prng);
	fewer_draws(out, in);
	skepu::external(skepu::read(out), [&] { for (size_t i = 0; i < size; ++i) CHECK(out(i) == value_at(2 * i)); });
}

TEST_CASE("random_value: a user function that draws more values than declared")
{
	const size_t size{10};
	skepu::Vector<int> in(size, 0), out(size);
	skepu::PRNG prng;
	more_draws.setPRNG(prng);
	more_draws(out, in);
	skepu::external(skepu::read(out), [&] { for (size_t i = 0; i < size; ++i) CHECK(out(i) == value_at(i + 1)); });
}

} // namespace random_value_positional_part
