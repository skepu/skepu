#include <skepu>

float f(skepu::Index4D o, skepu::Slice3D<float> s)
{
	s(o.j, o.k, o.l) = 0;
	return 0;
}

int main()
{
	skepu::Tensor4<float> out(2, 2, 2, 2), in(2, 2, 2, 2);
	skepu::Map<0>(f)(out, in);
}
