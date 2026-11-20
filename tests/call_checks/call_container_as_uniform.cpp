#include <skepu>

float scale_f(float a, float k) { return a * k; }

int main()
{
	skepu::Vector<float> out(10), in(10, 1), k(10, 2);
	skepu::Map<1>(scale_f)(out, in, k);
}
