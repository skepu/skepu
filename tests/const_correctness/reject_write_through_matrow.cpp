#include <skepu>

float f(skepu::Index1D, skepu::MatRow<float> r)
{
	r(0) = 0;
	return 0;
}

int main()
{
	skepu::Vector<float> out(4);
	skepu::Matrix<float> m(4, 4, 1);
	skepu::Map<0>(f)(out, m);
}
