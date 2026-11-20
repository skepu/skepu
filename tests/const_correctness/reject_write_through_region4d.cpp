#include <skepu>

float f(skepu::Region4D<float> r)
{
	r(0, 0, 0, 0) = 0;
	return 0;
}

int main()
{
	skepu::Tensor4<float> out(4, 4, 4, 4), in(4, 4, 4, 4);
	auto m = skepu::MapOverlap(f);
	m.setOverlap(1, 1, 1, 1);
	m(out, in);
}
