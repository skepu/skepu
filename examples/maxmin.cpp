#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/randomize.hpp>

struct MaxMin
{
	float max;
	float min;
};

MaxMin preprocess(float val)
{
	MaxMin res;
	res.max = val;
	res.min = val;
	return res;
}

MaxMin max_min_f(MaxMin a, MaxMin b)
{
	MaxMin res;
	res.max = (a.max > b.max) ? a.max : b.max;
	res.min = (a.min < b.min) ? a.min : b.min;
	return res; 
}

void find_max_min(skepu::Vector<float> floats)
{
	auto maxmin = skepu::MapReduce(preprocess, max_min_f);
	maxmin.setStartValue({-INFINITY, INFINITY});
	MaxMin result = maxmin(floats);
	
	skepu::io::cout << "Max: " << result.max << "\n";
	skepu::io::cout << "Min: " << result.min << "\n";
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Maximum and minimum of a vector");
	
	const size_t size = args.get<size_t>("size");
	args.backend().setAsGlobal();
	args.done();
	
	skepu::Vector<float> floats(size);
	skepu::randomize::uniform(floats, 0.f, 10000.f);

	skepu::io::cout << "Input: " << floats << "\n";

	find_max_min(floats);
	
	return 0;
}

