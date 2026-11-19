// MapPool in 1D on distributed containers. Same output on a single node and on any number of processes, with any backend.

#include <iostream>
#include <skepu>

int pool_sum(skepu::Pool1D<int> p)
{
	int sum = 0;
	for (int i = 0; i < p.si; ++i)
		sum += p(i) * (i + 1);
	return sum;
}

int pool_max_indexed(skepu::Index1D index, skepu::Pool1D<int> p, int k)
{
	int best = p(0);
	for (int i = 0; i < p.si; ++i)
		best = p(i) > best ? p(i) : best;
	return best + (int)(index.i) * k;
}

skepu::multiple<int, float> pool_sum_and_mean(skepu::Pool1D<int> p)
{
	int sum = 0;
	for (int i = 0; i < p.si; ++i)
		sum += p(i);
	return skepu::ret(sum, (float)sum / p.si);
}

int fill(skepu::Index1D i, int base) { return (int)((i.i * i.i * 7 + i.i * 3) % 23) - 9 + base; }

template<typename C>
static unsigned long long checksum(C &c)
{
	c.flush();
	unsigned long long h = 17;
	for (size_t i = 0; i < c.size(); ++i)
		h = h * 31 + (unsigned long long)(long long)(c.getAddress()[i] * 8);
	return h;
}

static void pools(const size_t n)
{
	skepu::Vector<int> in(n);
	skepu::Map<0>(fill)(in, 0);
	auto sum = skepu::MapPool(pool_sum);
	auto indexed = skepu::MapPool(pool_max_indexed);
	auto both = skepu::MapPool(pool_sum_and_mean);

	for (int pool : {1, 2, 3, 5, 16})
		for (int stride : {1, 2, pool})
		{
			if ((size_t)pool > n)
				continue;
			const size_t out_size = 1 + (n - pool) / stride;
			skepu::Vector<int> out(out_size), out2(out_size), sums(out_size);
			skepu::Vector<float> means(out_size);

			sum.setPoolSize(pool);
			sum.setStride(stride);
			sum(out, in);
			indexed.setPoolSize(pool);
			indexed.setStride(stride);
			indexed(out2, in, 3);
			both.setPoolSize(pool);
			both.setStride(stride);
			both(sums, means, in);

			std::cout << "n=" << n << " pool=" << pool << " stride=" << stride << " " << checksum(out) << " " << checksum(out2) << " " << checksum(sums)
				<< " " << checksum(means) << "\n";
		}

	// an input that is larger than the windows need, and an output that is smaller than the input allows
	if (n >= 10)
	{
		skepu::Vector<int> short_out(n / 4);
		sum.setPoolSizeAndStride(3);
		sum(short_out, in);
		std::cout << "short output " << checksum(short_out) << "\n";
	}
}

int main()
{
	for (size_t n : {1, 2, 7, 16, 37, 64, 101})
		pools(n);
	return 0;
}
