#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/randomize.hpp>

// Full-proxy variant
template<typename T>
T mmmult_f(skepu::Index2D idx, const skepu::Mat<T> lhs, const skepu::Mat<T> rhs)
{
	T res = 0;
	for (size_t i = 0; i < lhs.cols; ++i)
		res += lhs(idx.row, + i) * rhs(i, + idx.col);
	return res;
}

// Partial proxy-view variant
template<typename T>
T mmmult_rowcol_f(const skepu::MatRow<T> ar, const skepu::MatCol<T> bc)
{
	T res = 0;
	for (size_t k = 0; k < ar.cols; ++k)
		res += ar(k) * bc(k);
	return res;
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Matrix-matrix multiplication");
	size_t height = args.get<size_t>("height");
	size_t width = args.get<size_t>("width");
	size_t inner = args.get<size_t>("inner");
	args.backend().setAsGlobal();
	args.done();
	
	skepu::Matrix<float> lhs(height, inner), rhs(inner, width), res(height, width);
	skepu::randomize::uniform(lhs, 3.f, 9.f);
	skepu::randomize::uniform(rhs, 0.f, 9.f);
	
	skepu::io::cout << "lhs: " << lhs << "\n";
	skepu::io::cout << "rhs: " << rhs << "\n";
	
	auto mmprod = skepu::Map(mmmult_f<float>);
	mmprod(res, lhs, rhs);
	
	auto mmprod_rowcol = skepu::Map(mmmult_rowcol_f<float>);
	mmprod_rowcol(res, lhs, rhs);

	return 0;
}
