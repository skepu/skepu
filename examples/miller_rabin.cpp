#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/util.hpp>
#include <skepu-lib/io.hpp>

static long pow_mod(long a, long x, long n)
{
  long r = 1;
  while (x)
  {
    if ((x & 1) == 1)
      r = a * r % n;
    x >>= 1;
    a = a * a % n;
  }
  return r;
}

[[skepu::userconstant]] constexpr int DEFAULT_ACCURACY = 5;

// Whether the base a shows that n = d * 2^s + 1 is composite
static bool is_witness(long a, long d, int s, long n)
{
  long x = pow_mod(a, d, n);
  if (x == 1 || x == n - 1)
    return false;
  for (int r = 1; r < s; ++r)
  {
    x = pow_mod(x, 2, n);
    if (x == n - 1)
      return false;
  }
  return true;
}

int isprime(skepu::Index1D index, skepu::Random<DEFAULT_ACCURACY> prng)
{
  // Remap from [0 n) to [4 n+4)
  int n = index.i + 4;

  // n - 1 = d * 2^s with d odd
  int s = 0;
  long d = n - 1;
  for (; !(d & 1); d >>= 1)
    ++s;

  bool composite = !(n & 1);
  for (int i = 0; i < DEFAULT_ACCURACY; ++i)
  {
    // every element draws all its numbers, so that the stream is the same on all backends
    long a = (prng.get() % (n-3)) + 2;
    if (!composite)
      composite = is_witness(a, d, s, n);
  }

  // n is probably prime
  return !composite;
}


/*
 * Return the number of primes less than or equal to n, by virtue of brute
 * force.  There are much faster ways of computing this number, but we'll
 * use it to test the primality function.
 *
 */
static int pi(int n)
{
  auto prime_counter = skepu::MapReduce<0>(isprime, skepu::util::add<int>);
  prime_counter.setDefaultSize(n - 2);
  
  skepu::PRNG prng;
  prime_counter.setPRNG(prng);
  
  int r = prime_counter();

  return r;
}

int main(int argc, char *argv[])
{
  skepu::args::Parser args(argc, argv, "Miller-Rabin primality test");
  
	args.backend().setAsGlobal();
	args.done();
  
  int expected[] = {4, 25, 168, 1229, 9592, 78498, 664579};

  for (int n = 10, e = 0; n <= 10000000; n *= 10, ++e)
  {
    int primes = pi(n-2)+2;
    skepu::io::cout << "There are " << primes << " primes less than " << n;

    if (primes == expected[e]) skepu::io::cout << "\n";
    else skepu::io::cout << " --- FAIL, expecteded " << expected[e] << "\n";
  }
  
  return 0;
}
