#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/util.hpp>
#include <skepu-lib/io.hpp>

int monte_carlo_sample(skepu::Random<2> &random)
{
  float x = random.getNormalized();
  float y = random.getNormalized();
  
  // check if (x,y) is inside region
  return ((x*x + y*y) < 1) ? 1 : 0;
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Monte Carlo estimate of pi");
	
	const size_t samples = args.get<size_t>("samples");
	args.backend().setAsGlobal();
	args.done();
	
	skepu::io::cout << "Samples: " << samples << "\n";

	auto montecarlo = skepu::MapReduce<0>(monte_carlo_sample, skepu::util::add<int>);
  
    skepu::PRNG prng;
    montecarlo.setPRNG(prng);
	montecarlo.setDefaultSize(samples);

	double pi = (double)montecarlo() / samples * 4;
	
  skepu::io::cout << pi << "\n";
	
	return 0;
}
