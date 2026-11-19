#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/util.hpp>

float f(float x)
{
	// Some arbitrary continuous function
	return -5.56 * pow(x, 4.f) + 1.34 * pow(x, 3.f) + 3.45 * x * x + 5 * x + 40;
}

float riemann(skepu::Index1D index, float start, float end, size_t samples, float offset)
{
	float dx = (end - start) / samples;
	float x = start + (index.i + offset) * dx;
	return f(x) * dx;
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Riemann sum of a function");
	
	const float start = args.get<float>("start");
	const float end = args.get<float>("end");
	const size_t samples = args.get<size_t>("samples");
	args.backend().setAsGlobal();
	args.done();
	
	skepu::io::cout << "Integral from " << start << " to " << end << " in " << samples << " samples...\n";
	
	auto integral = skepu::MapReduce<0>(riemann, skepu::util::add<float>);
	integral.setDefaultSize(samples);
	
	auto sum = integral(start, end, samples, 0.5);
	
	skepu::io::cout << "Integral from " << start << " to " << end << " = " << sum << "\n";
	
	return 0;
}

