#include <skepu>

float f(skepu::Region1D<float> r, skepu::Pool1D<float> p) { return r(0) + p(0); }

int main()
{
	skepu::Vector<float> out(4), in(4, 1), v(4, 1);
	auto overlap = skepu::MapOverlap(f);
	overlap.setOverlap(1);
	overlap(out, in, v);
}
