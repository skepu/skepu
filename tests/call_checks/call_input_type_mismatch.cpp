#include <skepu>

#include <string>
float add1_f(float a) { return a + 1; }

int main()
{
	skepu::Vector<float> out(10);
	skepu::Vector<std::string> in(10);
	skepu::Map<1>(add1_f)(out, in);
}
