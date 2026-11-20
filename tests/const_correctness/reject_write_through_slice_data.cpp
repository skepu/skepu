#include <skepu>

// the data of a slice is a pointer to const elements
float f(skepu::Index4D, skepu::Slice1D<float> s)
{
	s.data[0] = 0;
	return 0;
}

int main()
{
	skepu::Tensor4<float> out(2, 2, 2, 2), in(2, 2, 2, 2);
	skepu::Map<0>(f)(out, in);
}
