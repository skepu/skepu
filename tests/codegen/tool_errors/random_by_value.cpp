#include <skepu>

int draw(skepu::Random<1> prng, int) { return prng.get() % 100; }

auto mapper = skepu::Map(draw);

int main()
{
	skepu::Vector<int> in(10, 0), out(10);
	skepu::PRNG prng;
	mapper.setPRNG(prng);
	mapper(out, in);
}
