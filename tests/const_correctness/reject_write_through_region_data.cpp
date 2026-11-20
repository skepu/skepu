#include <skepu>

float f(skepu::Region1D<float> r)
{
	r.data[0] = 0;
	return 0;
}

int main()
{
	skepu::Vector<float> out(10), in(10, 1);
	auto m = skepu::MapOverlap(f);
	m.setOverlap(1);
	m(out, in);
}
