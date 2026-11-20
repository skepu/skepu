#include "../../external/catch2/catch.hpp"
#include <skepu>
#include <test_helper_automatic_setup.hpp>

// fused with the other programs of the test: nothing here is visible outside this file
namespace
{

// flush brings the host copy up to date and may release the device copies: representation, so it is callable on a const container
float add1_f(float a) { return a + 1; }
auto add1 = skepu::Map<1>(add1_f);

TEST_CASE("flush of a const container after a skeleton call")
{
	skepu::Vector<float> in(10, 1), out(10);
	skepu::Matrix<float> m_in(4, 4, 1), m_out(4, 4);
	add1(out, in);
	add1(m_out, m_in);
	const skepu::Vector<float> &v = out;
	const skepu::Matrix<float> &m = m_out;
	v.flush();
	m.flush(skepu::FlushMode::Dealloc);
	skepu::flush(v, m);
	CHECK(v(9) == 2);
	CHECK(m(3, 3) == 2);
}

} // namespace
