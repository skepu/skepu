#include <skepu>

float plus_f(float a, float b) { return a + b; }

int main()
{
	const skepu::Vector<float> out(4);
	skepu::Matrix<float> in(4, 4, 1);
	skepu::Reduce(plus_f)(out, in);
}
