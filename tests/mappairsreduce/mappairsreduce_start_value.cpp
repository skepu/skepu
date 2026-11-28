#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

// The start value is the first operand of the reduction of every row or column of a MapPairsReduce, on every backend (it defaults to 0).

float pair(float v, float h) { return 0.375f * v - 0.25f * h + 2.f; }     // 1.75 for v = 0 and h = 1
float smallest(float a, float b) { return a < b ? a : b; }

auto pairs_min = skepu::MapPairsReduce<1, 1>(pair, smallest);

TEST_CASE("MapPairsReduce starts each row and each column from the start value")
{
	skepu::Vector<float> v(8, 0.f), h(2, 1.f), rows(8), cols(2);

	for (auto mode : { skepu::ReduceMode::RowWise, skepu::ReduceMode::ColWise })
	{
		skepu::Vector<float> &out = mode == skepu::ReduceMode::RowWise ? rows : cols;
		pairs_min.setReduceMode(mode);

		pairs_min.setStartValue(0.5f);       // the start value wins: min(0.5, 1.75)
		pairs_min(out, v, h);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == 0.5f);

		pairs_min.setStartValue(0.f);        // the default: min(0, 1.75)
		pairs_min(out, v, h);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == 0.f);

		pairs_min.setStartValue(10.f);       // the elements win: min(10, 1.75)
		pairs_min(out, v, h);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == 1.75f);
	}
}
