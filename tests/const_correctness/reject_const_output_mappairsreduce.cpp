#include <skepu>

float pair_f(float a, float b) { return a * b; }
float plus_f(float a, float b) { return a + b; }

int main()
{
	const skepu::Vector<float> out(4);
	skepu::Vector<float> v(4, 1), h(5, 2);
	skepu::MapPairsReduce<1, 1>(pair_f, plus_f)(out, v, h);
}
