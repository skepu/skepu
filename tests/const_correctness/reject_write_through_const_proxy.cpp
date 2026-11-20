#include <skepu>

float f(skepu::Index1D i, float a, const skepu::Vec<float> v)
{
	v(i.i) = 0;
	return a;
}

int main()
{
	skepu::Vector<float> in(10, 1), out(10), v(10, 3);
	skepu::Map<1>(f)(out, in, v);
}
