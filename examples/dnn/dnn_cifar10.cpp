// CIFAR-10 classification with the SkePU DNN library.
//
// Usage: dnn_cifar10 model batch_size learning_rate epochs [backend] [--train N] [--test N] [--adam] [--gray]
//
// Expects the CIFAR-10 binary version in ./data/cifar-10-batches-bin/.
// Sequential build (no precompiler):
//   clang++ -std=c++20 -O3 -I ../../skepu-headers/src -Wno-attributes dnn_cifar10.cpp -o dnn_cifar10
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <chrono>

#define SKEPU_ENABLE_EXCEPTIONS

#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/benchmark.hpp>
#include <skepu-lib/ml.hpp>

#include "cifar10.hpp"

using namespace skepu::dnn;

// ---- Standardization of the channels with the statistics of the training set

// The mean and standard deviation of each channel (the last extent of a sample)
struct ChannelStats
{
	std::vector<float> mean, stddev;
};

// Sums of one channel (double: the sums of a data set are large)
double channel_sum(skepu::Index4D index, float v, int channel)
{
	return (int)index.l == channel ? (double)v : 0.0;
}

double channel_square_sum(skepu::Index4D index, float v, int channel)
{
	return (int)index.l == channel ? (double)v * (double)v : 0.0;
}

double add_double(double a, double b) { return a + b; }

auto skel_channel_sum = skepu::MapReduce<1>(channel_sum, add_double);
auto skel_channel_square_sum = skepu::MapReduce<1>(channel_square_sum, add_double);

// The statistics of (height, width, channels) images, made in one pass over the batches. They are results of reductions, so every
// process of an MPI program has them.
static ChannelStats channel_stats(const skepu::dnn::Dataset<float> &data, size_t height, size_t width, size_t channels, size_t batch_size = 256)
{
	std::vector<double> sums(channels, 0.0), square_sums(channels, 0.0);
	batch_size = std::min(batch_size, data.samples);
	for (size_t first = 0; first < data.samples; first += batch_size)
	{
		const size_t count = std::min(batch_size, data.samples - first);
		skepu::Tensor4<float> x(count, height, width, channels, "statistics batch"), y(count, 1, 1, data.label_size, "statistics batch labels");
		skepu::external_chunks("Load batch", [&](skepu::Chunk4D<float> cx, skepu::Chunk4D<float> cy) { data.fill(first, cx, cy); }, skepu::write(x, y));
		for (size_t c = 0; c < channels; ++c)
		{
			sums[c] += static_cast<double>(skel_channel_sum(x, (int)c));
			square_sums[c] += static_cast<double>(skel_channel_square_sum(x, (int)c));
		}
	}
	const double count = (double)data.samples * height * width;
	ChannelStats stats{std::vector<float>(channels), std::vector<float>(channels)};
	for (size_t c = 0; c < channels; ++c)
	{
		stats.mean[c] = sums[c] / count;
		stats.stddev[c] = std::sqrt(square_sums[c] / count - (double)stats.mean[c] * stats.mean[c]);
	}
	return stats;
}

// The data set with each channel standardized: (value - mean) / deviation, made on the rows that a process reads
static skepu::dnn::Dataset<float> standardized(const skepu::dnn::Dataset<float> &data, const ChannelStats &stats)
{
	skepu::dnn::Dataset<float> result = data;
	result.fill = [parent = data.fill, stats](size_t first, skepu::Chunk4D<float> x, skepu::Chunk4D<float> y)
	{
		parent(first, x, y);
		if (x.size_l() != stats.mean.size())
			SKEPU_ERROR("standardized: " << stats.mean.size() << " channel statistics for " << x.size_l() << " channels");
		for (size_t k = 0; k < x.size(); ++k)
			x.data()[k] = (x.data()[k] - stats.mean[k % stats.mean.size()]) / stats.stddev[k % stats.mean.size()];
	};
	return result;
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "CIFAR-10 classification. The model is small (2 conv layers and a dense layer) or big (3 conv layers and 2 dense layers)");
	const std::string model_name = args.get<std::string>("model");
	const size_t batch_size = args.get<size_t>("batch_size");
	const float learning_rate = args.get<float>("learning_rate");
	const int epochs = args.get<int>("epochs");
	const size_t max_train = args.named<size_t>("train", 0, "use only the first N training samples (0: all)");
	const size_t max_test = args.named<size_t>("test", 0, "use only the first N test samples (0: all)");
	const Opt optimizer = args.flag("adam", "use Adam instead of SGD (with a smaller learning rate, e.g. 0.001)") ? Opt::Adam : Opt::SGD;
	const bool gray = args.flag("gray", "read the images as grayscale (32x32x1)");
	args.backend().setAsGlobal();
	args.done();

	const std::string data_path = "../data/cifar-10-batches-bin/";
	std::vector<std::string> train_files;
	for (int i = 1; i <= 5; ++i) train_files.push_back(data_path + "data_batch_" + std::to_string(i) + ".bin");

	// Each process reads its own rows of every batch. The channels are standardized with the statistics of the training set.
	const size_t channels = gray ? 1 : cifar10::CHANNELS;
	const auto train_raw = cifar10::dataset(train_files, max_train, gray);
	const auto test_raw = cifar10::dataset({data_path + "test_batch.bin"}, max_test, gray);
	auto stats = channel_stats(train_raw, cifar10::IMAGE_SIZE, cifar10::IMAGE_SIZE, channels);
	const auto train = standardized(train_raw, stats), test = standardized(test_raw, stats);

	skepu::io::cout << "CIFAR-10: " << train.samples << " training samples, " << test.samples << " test samples\n";

	auto build_small = [&]
	{
		return SequentialModel(Dimensions{batch_size, 32, 32, channels})
			<< Conv2D(16).kernel(3, 3).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU) // 30x30
			<< MaxPooling2D().kernel(2, 2)                                                               // 15x15
			<< Conv2D(32).kernel(3, 3).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU) // 13x13
			<< MaxPooling2D().kernel(2, 2)                                                               // 6x6
			<< Flatten()
			<< Dense(cifar10::NUM_CLASSES).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
	};
	auto build_big = [&]
	{
		return SequentialModel(Dimensions{batch_size, 32, 32, channels})
			<< Conv2D(32).kernel(3, 3).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU) // 30x30
			<< MaxPooling2D().kernel(2, 2)                                                               // 15x15
			<< Conv2D(64).kernel(3, 3).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU) // 13x13
			<< MaxPooling2D().kernel(2, 2)                                                               // 6x6
			<< Conv2D(64).kernel(3, 3).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU) // 4x4
			<< Flatten()
			<< Dense(64).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU)
			<< Dense(cifar10::NUM_CLASSES).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
	};

	auto run = [&](auto model)
	{
		model.init();
		model.configure(Loss::CategoricalCrossEntropy, optimizer);
		skepu::io::cout << model.summary();

		auto train_time = skepu::benchmark::measureExecTime([&]
		{
			model.fit(train, epochs, learning_rate, 0.1, "cifar10", true);
		});
		const double train_seconds = std::chrono::duration<double>(train_time).count();

		skepu::Matrix<int> confusion(cifar10::NUM_CLASSES, cifar10::NUM_CLASSES, "Confusion Matrix", 0);
		auto score = model.evaluate(test, &confusion);
		skepu::io::cout << "Test loss: " << std::get<0>(score) << " Test accuracy: " << std::get<1>(score) << "\n";
		skepu::io::cout << "Training time: " << train_seconds << " s\n";
		skepu::io::cout << "Confusion matrix (rows: actual, columns: predicted):\n" << confusion << "\n";
		skepu::io::cout << "Classes:";
		for (auto name : cifar10::class_names) skepu::io::cout << " " << name;
		skepu::io::cout << "\n";
	};

	if (model_name == "small") run(build_small());
	else if (model_name == "big") run(build_big());
	else { skepu::io::cout << "Unknown model '" << model_name << "'\n"; return 1; }
	return 0;
}
