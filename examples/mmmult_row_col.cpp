#include <iostream>
#include <cmath>
#include <algorithm>
#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/randomize.hpp>

// The results of a GPU may differ from those of the host in the last digits (for example by fused multiply-add)
static bool differs(float a, float b)
{
	return std::abs(a - b) > 1e-5f * std::max(1.0f, std::max(std::abs(a), std::abs(b)));
}


template<typename T>
T mmmult_f(const skepu::MatRow<T> ar, const skepu::MatCol<T> bc)
{
	T res = 0;
	for (size_t k = 0; k < ar.cols; ++k)
		res += ar(k) * bc(k);
	return res;
}

// A helper function to calculate dense matrix-matrix product. Used to verify that the SkePU output is correct.
template<typename T>
void directMM(skepu::Matrix<T> &lhs, skepu::Matrix<T> &rhs, skepu::Matrix<T> &res)
{
	int rows  = res.size_i();
	int cols  = res.size_j();
	int inner = lhs.total_cols();
	
	for (int i = 0; i < rows; ++i)
		for (int j = 0; j < cols; ++j)
		{
			T sum{};
			for (int k = 0; k < inner; ++k)
				sum += lhs(i, k) * rhs(k, j);
			
			res(i, j) = sum;
		}
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Matrix-matrix multiplication with row and column proxies");
	
	size_t height = args.get<size_t>("height");
	size_t width = args.get<size_t>("width");
	size_t inner = args.get<size_t>("inner");
	args.backend().setAsGlobal();
	args.done();
	
	skepu::Matrix<float> lhs(height, inner), rhs(inner, width), res(height, width), res2(height, width);
	skepu::randomize::uniform(lhs, 3.f, 9.f);
	skepu::randomize::uniform(rhs, 0.f, 9.f);
	
	skepu::external(skepu::read(lhs,rhs),[&]
	{
		std::cout << "lhs: " << lhs << "\n";
		std::cout << "rhs: " << rhs << "\n";
	});

	skepu::external(
		skepu::read(lhs,rhs),
		[&]{
			directMM(lhs, rhs, res2);
		},
		skepu::write(res2));
		
	auto mmprod = skepu::Map(mmmult_f<float>);
	mmprod(res, lhs, rhs);
	
	skepu::io::cout << "res: " << res << "\n\nres2: " << res2 << "\n";
	
	skepu::external(skepu::read(res, res2), [&]
	{
		for (size_t i = 0; i < height; i++)
				for (size_t j = 0; j < width; j++)
					if (differs(res(i, j), res2(i, j)))
						std::cout << "Output error at index (" << i << "," << j << "): "
							<< res2(i, j) << " vs " << res(i, j) << "\n";
	});

	return 0;
}
