#include <skepu>

float f(skepu::Region1D<float> r) { return r(0); }

int main()
{
	const skepu::Vector<float> out(10);
	skepu::Vector<float> in(10, 1);
	auto m = skepu::MapOverlap(f);
	m.setOverlap(1);
	m(out, in);
}
