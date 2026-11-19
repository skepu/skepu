/*
 * Taylor series calculation, natural log(1+x)  sum(1:N) (((-1)^(i+1))/i)*x^i
 */
 
#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/util.hpp>

float nth_term(skepu::Index1D index, float x)
{
  int k = index.i + 1;
  float temp_x = pow(x, k);
  int sign = (k % 2 == 0) ? -1 : 1;
  return sign * temp_x / k;
}

int main(int argc, char *argv[])
{
  skepu::args::Parser args(argc, argv, "Taylor series");

  float x = args.get<float>("x-value");
  if (x <= 0) { skepu::io::cout << "Enter x-value larger than 0\n"; exit(1); }
  size_t N = args.get<size_t>("number-of-terms");
  args.backend().setAsGlobal();
  args.done();

  auto taylor = skepu::MapReduce<0>(nth_term, skepu::util::add<float>);
  taylor.setDefaultSize(N);

  skepu::io::cout << "Result: ln(" << x << ") = " << taylor(x - 1) << "\n";
  return 0;
}
