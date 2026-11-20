#include <skepu>

// the data of a proxy is a pointer to const elements, declared const or not
float f(skepu::Index1D i, float a, const skepu::Vec<float> v)
{
	v.data[i.i] = 0;
	return a;
}

int main()
{
	skepu::Vector<float> in(10, 1), out(10), v(10, 3);
	skepu::Map<1>(f)(out, in, v);
}
