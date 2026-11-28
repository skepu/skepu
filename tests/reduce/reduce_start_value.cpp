#include "../../external/catch2/catch.hpp"

#include <skepu>
#include <test_helper_automatic_setup.hpp>

// The start value is the first operand of the reduction of every row or column of a Reduce of a matrix to a vector, on every backend (it defaults to 0).

float biggest(float a, float b) { return a > b ? a : b; }
float smallest(float a, float b) { return a < b ? a : b; }

auto maximum = skepu::Reduce(biggest);
auto minimum = skepu::Reduce(smallest);

TEST_CASE("Reduce of a matrix to a vector starts each row and each column from the start value")
{
	skepu::Matrix<float> m(4, 6, -0.3125f);
	skepu::Vector<float> rows(4), cols(6);

	for (auto mode : { skepu::ReduceMode::RowWise, skepu::ReduceMode::ColWise })
	{
		skepu::Vector<float> &out = mode == skepu::ReduceMode::RowWise ? rows : cols;
		maximum.setReduceMode(mode);
		minimum.setReduceMode(mode);

		maximum.setStartValue(7.f);          // the start value wins: max(7, -0.3125)
		maximum(out, m);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == 7.f);

		maximum.setStartValue(0.f);          // the default: max(0, -0.3125)
		maximum(out, m);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == 0.f);

		minimum.setStartValue(10.f);         // the elements win: min(10, -0.3125)
		minimum(out, m);
		out.flush();
		for (size_t i = 0; i < out.size(); ++i) CHECK(out(i) == -0.3125f);
	}
}
