#include <skepu>

float f(skepu::Region1D<float> r, float k) { return r(0) * k; }

int main()
{
	skepu::Vector<float> out(10), in(10, 1), k(10, 2);
	auto m = skepu::MapOverlap(f);
	m.setOverlap(1);
	m(out, in, k);
}
