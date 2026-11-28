#include <skepu>

float add1_f(float a) { return a + 1; }

int main()
{
	skepu::Vector<float> out(10);
	skepu::Vector<int> in(10, 1);
	skepu::Map<1>(add1_f)(out.begin(), out.end(), in.begin());
}
