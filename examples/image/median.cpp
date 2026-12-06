#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/filter.hpp>

#include "png_io.hpp"

int main(int argc, char* argv[])
{
	skepu::args::Parser args(argc, argv, "Median filter of an image");
	const std::string inputFileName = args.get<std::string>("input-image");
	const std::string outputFileName = args.get<std::string>("output-image");
	const int radius = args.get<int>("radius");
	args.backend().setAsGlobal();
	args.done();
	
	auto calculateMedian = skepu::MapOverlap(skepu::filter::median_kernel);
	calculateMedian.setEdgeMode(skepu::Edge::Duplicate);
	
	std::stringstream ss;
	ss << (2 * radius + 1) << "x" << (2 * radius + 1);
	std::string outputFileNamePad = outputFileName + ss.str() + ".png";
	
	skepu::Matrix<skepu::filter::RGBPixel> inputImg;
	ReadPngFileToMatrix(inputImg, inputFileName);
	skepu::Matrix<skepu::filter::RGBPixel> outputMatrix(inputImg.total_rows(), inputImg.total_cols());
	
	calculateMedian.setOverlap(radius, radius);
	calculateMedian(outputMatrix, inputImg);

	skepu::io::cout << "Inputfile : " << inputFileName << "\n";
	skepu::io::cout << "Filtersize : " << (2 * radius + 1) << "x" << (2 * radius + 1) << "\n";
	
	WritePngFileMatrix(outputMatrix, outputFileNamePad);
	
	return 0;
}
