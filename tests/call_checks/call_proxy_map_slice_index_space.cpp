#include <skepu>

float f(skepu::Slice1D<float> s) { return s(0); }

int main()
{
	// a slice of one axis of a Tensor4 is selected by the first three components of the index: a Vector output has one
	skepu::Vector<float> out(4);
	skepu::Tensor4<float> t(4, 4, 4, 4, 1);
	skepu::Map<0>(f)(out, t);
}
