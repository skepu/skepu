#include <skepu>

// [deprecated-random-reference] A stream by reference is deprecated: the program is built with the deprecation warning as an error
int draw(skepu::Random<1> &prng, int) { return prng.get() % 100; }

int main()
{
	skepu::Vector<int> in(10, 0), out(10);
	skepu::PRNG prng;
	auto mapper = skepu::Map(draw);
	mapper.setPRNG(prng);
	mapper(out, in);
}
