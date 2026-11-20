#include <skepu>

float f(skepu::Index1D i, float k) { return k; }
float plus_f(float a, float b) { return a + b; }

int main()
{
	skepu::Vector<float> k(4, 2);
	auto m = skepu::MapReduce<0>(f, plus_f);
	m.setDefaultSize(4);
	m(k);
}
