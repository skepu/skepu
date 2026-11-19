// Minimal loader for the CIFAR-10 binary version (https://www.cs.toronto.edu/~kriz/cifar.html).
// Each record is 3073 bytes: 1 label byte followed by 3 x 1024 pixel bytes in channel-first (R, G, B) order.
// The images are floats in [0, 1] in the layout of SkePU-DNN: (height, width, channel).
// The channels are standardized in dnn_cifar10.cpp.
#pragma once

#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <skepu>
#include <skepu-lib/ml.hpp>

namespace cifar10 {

constexpr size_t IMAGE_SIZE = 32;
constexpr size_t CHANNELS = 3;
constexpr size_t NUM_CLASSES = 10;
constexpr size_t RECORD_SIZE = 1 + CHANNELS * IMAGE_SIZE * IMAGE_SIZE;

static const char *class_names[NUM_CLASSES] = {
	"airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"
};

// CIFAR-10 as a Dataset: each part reads its own records of a batch when the batch is needed. The files are the batch files in order;
// up to max_count samples are used (0: all). The images are (32, 32, 3), or (32, 32, 1) with `gray`, the luma of the pixels. The labels
// are one-hot.
inline skepu::dnn::Dataset<float> dataset(const std::vector<std::string> &files, size_t max_count = 0, bool gray = false)
{
	struct Files
	{
		std::vector<std::ifstream> streams;
		std::vector<size_t> begin; // the number of the first sample of each file, and the number of samples at the end
	};
	auto state = std::make_shared<Files>();
	state->begin.push_back(0);
	for (const std::string &file : files)
	{
		state->streams.emplace_back(file, std::ios::binary);
		if (!state->streams.back())
		{
			std::cerr << "CIFAR-10: cannot open " << file << "\n";
			exit(1);
		}
		state->streams.back().seekg(0, std::ios::end);
		state->begin.push_back(state->begin.back() + (size_t)state->streams.back().tellg() / RECORD_SIZE);
	}

	skepu::dnn::Dataset<float> result;
	result.samples = max_count > 0 ? std::min(max_count, state->begin.back()) : state->begin.back();
	result.label_size = NUM_CLASSES;
	const size_t channels = gray ? 1 : CHANNELS;
	result.fill = [state, channels, gray](size_t first, skepu::Chunk4D<float> x, skepu::Chunk4D<float> y)
	{
		if (x.size_j() != IMAGE_SIZE || x.size_k() != IMAGE_SIZE || x.size_l() != channels || y.size_l() != NUM_CLASSES)
		{
			std::cerr << "CIFAR-10: the batch buffers must be " << IMAGE_SIZE << " x " << IMAGE_SIZE << " x " << channels << " images and " << NUM_CLASSES << " classes\n";
			exit(1);
		}
		std::fill(y.data(), y.data() + y.size(), 0.f);
		std::vector<uint8_t> raw;
		for (size_t row = 0; row < x.size_i();)
		{
			const size_t sample = first + x.origin_i() + row;
			size_t f = 0;
			while (sample >= state->begin[f + 1])
				++f;
			const size_t run = std::min(x.size_i() - row, state->begin[f + 1] - sample);
			raw.resize(run * RECORD_SIZE);
			std::ifstream &in = state->streams[f];
			in.seekg((sample - state->begin[f]) * RECORD_SIZE);
			in.read(reinterpret_cast<char *>(raw.data()), raw.size());
			if (in.fail())
			{
				std::cerr << "CIFAR-10: file error\n";
				exit(1);
			}
			for (size_t r = 0; r < run; ++r, ++row)
			{
				const uint8_t *rec = raw.data() + r * RECORD_SIZE;
				y.data()[row * NUM_CLASSES + rec[0]] = 1.f;
				float *image = x.data() + row * IMAGE_SIZE * IMAGE_SIZE * channels;
				for (size_t i = 0; i < IMAGE_SIZE * IMAGE_SIZE; ++i)
				{
					const float red = rec[1 + i] / 255.f, green = rec[1 + IMAGE_SIZE * IMAGE_SIZE + i] / 255.f, blue = rec[1 + 2 * IMAGE_SIZE * IMAGE_SIZE + i] / 255.f;
					if (gray)
						image[i] = 0.2989f * red + 0.5870f * green + 0.1140f * blue;
					else
					{
						image[i * 3] = red;
						image[i * 3 + 1] = green;
						image[i * 3 + 2] = blue;
					}
				}
			}
		}
	};
	return result;
}

} // namespace cifar10
