#include <skepu>

float first(skepu::Region1D<float> r) { return r(0); }

int main()
{
	skepu::Vector<int> out(10);
	skepu::Vector<float> in(10, 1);
	skepu::MapOverlap(first)(out, in);
}
