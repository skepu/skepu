#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/util.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/randomize.hpp>

template<typename T, typename U>
U avg(skepu::Index1D index, T sum)
{
	return (U)sum / (index.i + 1);
}


auto prefix_sum = skepu::Scan(skepu::util::add<int>);
auto average = skepu::Map(avg<int, float>);

void cma(skepu::Vector<int> &in, skepu::Vector<float> &out)
{
	prefix_sum(in, in);
	average(out, in);
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Cumulative moving average");
	
	const size_t size = args.get<size_t>("size");
	args.backend().setAsGlobal();
	args.done();
	
	skepu::Vector<int> in(size);
	skepu::Vector<float> out(size);
	skepu::randomize::uniform(in, 0, 10);
	
	if (size <= 50)
		skepu::io::cout << "Elements: " << in << "\n";
	
	cma(in, out);
	
	if (size <= 50)
		skepu::io::cout << "Cumulative moving average: " << out << "\n";
	else
		skepu::io::cout << "Average: " << out[size-1] << "\n";
	
	return 0;
}
