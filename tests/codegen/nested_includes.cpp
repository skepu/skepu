// Library headers with skeletons that come through headers of the program: the precompiled program has their code before the include of the
// main file. No SkePU header is included before that.
#include "../../external/catch2/catch.hpp"
#include "nested/program.hpp"
#include <test_helper_automatic_setup.hpp>
// included again, directly
#include <skepu-lib/fill.hpp>

TEST_CASE("library functions called by a header of the program")
{
	skepu::Vector<float> y(NESTED_ELEMENTS);
	ramp(y);
	y.flush();
	for (size_t i = 0; i < y.size(); ++i)
		CHECK(y(i) == 2.0f * i + 1);

	skepu::Vector<int> values(NESTED_ELEMENTS);
	dice(values);
	values.flush();
	for (size_t i = 0; i < values.size(); ++i)
		CHECK((values(i) >= 1 && values(i) <= 6));
}

TEST_CASE("the DNN library through a header of the program", "[skip-hybrid]")
{
	const float loss = trained_loss();
	CHECK(loss > 0.0f);
	CHECK(loss < 10.0f);
}

TEST_CASE("library functions called by the main file")
{
	skepu::Matrix<int> m(4, 6);
	skepu::fill::identity(m, 3);
	m.flush();
	CHECK(m(2, 2) == 3);
	CHECK(m(2, 3) == 0);
}
