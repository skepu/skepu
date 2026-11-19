#include <iostream>
#include <vector>

#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>

skepu::Vector<float> generate(float start, float stop, size_t samples)
{
	auto gen_even = skepu::Map<0>([](skepu::Index1D idx, float start, float delta)
	{
		return start + idx.i * delta;
	});
	float delta = (stop - start) / (samples - 1);
	skepu::Vector<float> values(samples, "X");
	gen_even(values, start, delta);
	return values;
}

skepu::Vector<float> horner_eval(skepu::Vector<float> &coeffs, skepu::Vector<float> &x_vals)
{
	size_t degree = coeffs.size() - 1;
	auto muladd = skepu::Map<2>([](float a, float b, float c)
	{
		return a * b + c;
	});

	skepu::Vector<float> res(x_vals.size(), "Res", coeffs[degree]);
	SKEPU_TRACE_SNAPSHOT(res);
	
	for (int i = degree-1; i >= 0; --i)
	{
		SKEPU_TRACE_SCOPE("Iteration");
		muladd(res, res, x_vals, coeffs.elem(i));
		SKEPU_TRACE_SNAPSHOT(res);
	}
	return res;
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Polynomial evaluation with Horner's scheme");
	const int degree = args.get<int>("degree");
	if (degree < 0)
	{
		skepu::io::cout << "The degree must not be negative\n";
		exit(1);
	}

	std::vector<float> coefficients(degree + 1);
	for (int i = degree; i >= 0; --i)
		coefficients[i] = args.get<float>("coefficient" + std::to_string(i));
	const size_t samples = args.get<size_t>("samples");
	args.backend().setAsGlobal();
	args.done();

	skepu::Vector<float> coeffs(degree + 1, "Coeffs");
	skepu::external("Read coeffs", [&]
	{
		for (int i = 0; i <= degree; ++i)
			coeffs(i) = coefficients[i];
	}, skepu::write(coeffs));

	skepu::Vector<float> x_vals = generate(0, 10, samples);
	skepu::io::cout << " X: " << x_vals << "\n";
	skepu::Vector<float> res = horner_eval(coeffs, x_vals);
	skepu::io::cout << "Values: " << res  << "\n";

	return 0;
}
