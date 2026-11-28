#include <skepu>

float f(skepu::Region1D<float> r, skepu::MatRow<float> m) { return r(0) + m[0]; }

int main()
{
	skepu::Vector<float> out(4), in(4, 1);
	skepu::Matrix<float> m(4, 4, 1);
	auto overlap = skepu::MapOverlap(f);
	overlap.setOverlap(1);
	overlap(out, in, m);
}
