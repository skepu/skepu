#include <skepu>

float add1_f(float a) { return a + 1; }

int main()
{
	skepu::Vector<int> out(10);
	skepu::Vector<float> in(10, 1);
	skepu::Map<1>(add1_f)(out, in);
}
