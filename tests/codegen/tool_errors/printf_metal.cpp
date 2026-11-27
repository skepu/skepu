// skepu-tool must refuse this for Metal: printf in a function that a user function calls.
#include <cstdio>
#include <skepu>

void greet() { printf("Hello, world!"); }
float greeted(float value) { greet(); return value; }

int main()
{
	skepu::Vector<float> in(4, 1.f), out(4);
	skepu::Map<1>(greeted)(out, in);
	return 0;
}
