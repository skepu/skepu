#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/randomize.hpp>

template<typename T>
T mult(T a, T b)
{
	return a * b;
}

template<typename T>
T add(T a, T b)
{
	return a + b;
}


int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Dot product");
	
	const size_t size = args.get<size_t>("size");
	auto spec = args.backend();
	spec.setAsGlobal();
	args.done();
	
	auto dotprod = skepu::MapReduce(mult<float>, add<float>);
	dotprod.setBackend(spec);
	
	skepu::Vector<float> a(size), b(size);
	skepu::randomize::uniform(a, 0.f, 3.f);
	skepu::randomize::uniform(b, 0.f, 2.f);
	
	skepu::io::cout << a << "\n";
	skepu::io::cout << b << "\n";
	
	auto res = dotprod(a, b);
	
	skepu::io::cout << res << "\n";
	
	return 0;
}
