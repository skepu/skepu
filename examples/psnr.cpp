/*!
* PSNR (Peak Signal to Noise Ratio): The PSNR represents a measure of the peak error between the compressed and the original image.
* It is closely related to MSE which represents the cumulative squared error between the compressed and the original image.
*/

#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/util.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/randomize.hpp>

[[skepu::userconstant]] constexpr int
	MAX = 255,
	NOISE = 10;

float diff_squared(int a, int b)
{
	return (a - b) * (a - b);
}

template<typename T>
T clamp_sum(T a, T b)
{
	T temp = a + b;
	return temp < 0 ? 0 : (temp > MAX ? MAX : temp);
}

float psnr(skepu::Matrix<int> &img, skepu::Matrix<int> noise)
{
	auto clamped_sum = skepu::Map(clamp_sum<int>);
	auto squared_diff_sum = skepu::MapReduce(diff_squared, skepu::util::add<float>);
	skepu::Matrix<int> comp_img = skepu::container_like(img);
	
	clamped_sum(comp_img, img, noise);
	
	float mse = squared_diff_sum(img, comp_img) / (img.size_i() * img.size_j());
	return 10 * log10((MAX * MAX) / mse);
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Peak signal-to-noise ratio of a noisy image");
	const size_t rows = args.get<size_t>("rows");
	const size_t cols = args.get<size_t>("cols");
	args.backend().setAsGlobal();
	args.done();
	
	skepu::Matrix<int> img(rows, cols), noise(rows, cols);
	skepu::randomize::uniform(img, 0, MAX);
	skepu::randomize::uniform(noise, -NOISE, NOISE);
	
	skepu::io::cout << "Actual image: " << img << "\n";
	float psnrval = psnr(img, noise);
	skepu::io::cout << "PSNR of two images: " << psnrval << "\n";
	
	return 0;
}
