#include <skepu>
#include <utility>

float add1_f(float a) { return a + 1; }

int main()
{
	skepu::Vector<float> out(10), in(10, 1);
	skepu::Map<1>(add1_f)(std::as_const(out).begin(), std::as_const(out).end(), in);
}
