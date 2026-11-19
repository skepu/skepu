/*
    Copyright (c) 2013, Taiga Nomi and the respective contributors
    All rights reserved.
    Use of this source code is governed by a BSD-style license that can be found
    in the LICENSE file.
*/
#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>

#include <skepu>
#include <skepu-lib/ml.hpp>

namespace mnist {
	using label_t = int;//size_t;
	using float_t = float;
	using vec_t = skepu::Vector<float>;


namespace detail {


template <typename T>
T *reverse_endian(T *p) {
  std::reverse(reinterpret_cast<char *>(p),
               reinterpret_cast<char *>(p) + sizeof(T));
  return p;
}

inline bool is_little_endian() {
  int x = 1;
  return *reinterpret_cast<char *>(&x) != 0;
}

struct mnist_header {
  uint32_t magic_number;
  uint32_t num_items;
  uint32_t num_rows;
  uint32_t num_cols;
};

inline void mnist_error(std::string err)
{
	std::cerr << err << "\n";
	exit(1);
}

inline void parse_mnist_header(std::ifstream &ifs, mnist_header &header)
{
  ifs.read(reinterpret_cast<char *>(&header.magic_number), 4);
  ifs.read(reinterpret_cast<char *>(&header.num_items), 4);
  ifs.read(reinterpret_cast<char *>(&header.num_rows), 4);
  ifs.read(reinterpret_cast<char *>(&header.num_cols), 4);

  if (is_little_endian()) {
    reverse_endian(&header.magic_number);
    reverse_endian(&header.num_items);
    reverse_endian(&header.num_rows);
    reverse_endian(&header.num_cols);
  }

  if (header.magic_number != 0x00000803 || header.num_items <= 0)
		detail::mnist_error("MNIST label-file format error");

  if (ifs.fail() || ifs.bad())
		detail::mnist_error("file error");
}

}  // namespace detail

/**
 * parse MNIST database format labels with rescaling/resizing
 * http://yann.lecun.com/exdb/mnist/
 *
 * @param label_file [in]  filename of database (i.e.train-labels-idx1-ubyte)
 * @param labels     [out] parsed label data
 **/
template <typename Label = label_t>
inline skepu::Vector<Label> parse_mnist_labels(const std::string &label_file) {
  std::ifstream ifs(label_file.c_str(), std::ios::in | std::ios::binary);

  if (ifs.bad() || ifs.fail())
    detail::mnist_error("failed to open file:" + label_file);

  uint32_t magic_number, num_items;

  ifs.read(reinterpret_cast<char *>(&magic_number), 4);
  ifs.read(reinterpret_cast<char *>(&num_items), 4);

  if (detail::is_little_endian()) {  // MNIST data is big-endian format
    detail::reverse_endian(&magic_number);
    detail::reverse_endian(&num_items);
  }

  if (magic_number != 0x00000801 || num_items <= 0)
    detail::mnist_error("MNIST label-file format error");

	skepu::Vector<Label> labels(num_items, "MNIST-labels");
	// every part reads the labels of its own rows: the file has one byte for each, after 8 bytes of header
	skepu::external_chunks("Parse MNIST labels", [&](skepu::Chunk1D<Label> chunk)
	{
		std::vector<uint8_t> bytes(chunk.size_i());
		ifs.seekg(8 + chunk.origin_i());
		ifs.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
		if (ifs.fail())
			detail::mnist_error("file error");
		for (size_t i = 0; i < bytes.size(); ++i)
			chunk.data()[i] = static_cast<Label>(bytes[i]);
	}, skepu::write(labels));
	return labels;
}

/**
 * parse MNIST database format images with rescaling/resizing
 * http://yann.lecun.com/exdb/mnist/
 * - if original image size is WxH, output size is
 *(W+2*x_padding)x(H+2*y_padding)
 * - extra padding pixels are filled with scale_min
 *
 * @param image_file [in]  filename of database (i.e.train-images-idx3-ubyte)
 * @param images     [out] parsed image data
 * @param scale_min  [in]  min-value of output
 * @param scale_max  [in]  max-value of output
 * @param x_padding  [in]  adding border width (left,right)
 * @param y_padding  [in]  adding border width (top,bottom)
 *
 * [example]
 * scale_min=-1.0, scale_max=1.0, x_padding=1, y_padding=0
 *
 * [input]       [output]
 *  64  64  64   -1.0 -0.5 -0.5 -0.5 -1.0
 * 128 128 128   -1.0  0.0  0.0  0.0 -1.0
 * 255 255 255   -1.0  1.0  1.0  1.0 -1.0
 *
 **/
inline skepu::Tensor4<float> parse_mnist_images(
	const std::string &image_file,
	float_t scale_min, float_t scale_max
)
{
  if (scale_min >= scale_max)
    detail::mnist_error("scale_max must be greater than scale_min");

  std::ifstream ifs(image_file.c_str(), std::ios::in | std::ios::binary);

  if (ifs.bad() || ifs.fail())
    detail::mnist_error("failed to open file:" + image_file);

  detail::mnist_header header;
  detail::parse_mnist_header(ifs, header);

	skepu::Tensor4<float> images(header.num_items, header.num_rows, header.num_cols, 1, "MNIST-images");
	// every part reads the images of its own rows: the file has rows x cols bytes for each, after 16 bytes of header
	skepu::external_chunks("Parse MNIST images", [&](skepu::Chunk4D<float> chunk)
	{
		const size_t pixels = (size_t)header.num_rows * header.num_cols;
		std::vector<uint8_t> bytes(chunk.size_i() * pixels);
		ifs.seekg(16 + chunk.origin_i() * pixels);
		ifs.read(reinterpret_cast<char *>(bytes.data()), bytes.size());
		if (ifs.fail())
			detail::mnist_error("file error");
		for (size_t k = 0; k < bytes.size(); ++k)
			chunk.data()[k] = (bytes[k] / float_t(255)) * (scale_max - scale_min) + scale_min;
	}, skepu::write(images));
	return images;
}




/**
 * MNIST as a Dataset: each part reads its own samples of a batch from the files when the batch is needed. The images are scaled
 * to [scale_min, scale_max] and fill the model's input in order; the labels are one-hot.
 *
 * @param max_samples [in]  use only the first samples (0: all)
 **/
inline skepu::dnn::Dataset<float> dataset(
	const std::string &image_file, const std::string &label_file,
	float_t scale_min, float_t scale_max, size_t max_samples = 0, size_t classes = 10)
{
  if (scale_min >= scale_max)
    detail::mnist_error("scale_max must be greater than scale_min");

  auto images = std::make_shared<std::ifstream>(image_file.c_str(), std::ios::in | std::ios::binary);
  auto labels = std::make_shared<std::ifstream>(label_file.c_str(), std::ios::in | std::ios::binary);
  if (images->bad() || images->fail())
    detail::mnist_error("failed to open file:" + image_file);
  if (labels->bad() || labels->fail())
    detail::mnist_error("failed to open file:" + label_file);

  detail::mnist_header header;
  detail::parse_mnist_header(*images, header);

  uint32_t magic_number, num_items;
  labels->read(reinterpret_cast<char *>(&magic_number), 4);
  labels->read(reinterpret_cast<char *>(&num_items), 4);
  if (detail::is_little_endian()) {
    detail::reverse_endian(&magic_number);
    detail::reverse_endian(&num_items);
  }
  if (magic_number != 0x00000801 || num_items != header.num_items)
    detail::mnist_error("MNIST label-file format error, or not as many labels as images");

  skepu::dnn::Dataset<float> result;
  result.samples = max_samples > 0 ? std::min<size_t>(max_samples, header.num_items) : header.num_items;
  result.label_size = classes;
  const size_t pixels = (size_t)header.num_rows * header.num_cols;
  result.fill = [images, labels, pixels, scale_min, scale_max, classes](size_t first, skepu::Chunk4D<float> x, skepu::Chunk4D<float> y)
  {
    const size_t at = first + x.origin_i();
    std::vector<uint8_t> image_bytes(x.size_i() * pixels), label_bytes(x.size_i());
    images->seekg(16 + at * pixels);
    images->read(reinterpret_cast<char *>(image_bytes.data()), image_bytes.size());
    labels->seekg(8 + at);
    labels->read(reinterpret_cast<char *>(label_bytes.data()), label_bytes.size());
    if (images->fail() || labels->fail())
      detail::mnist_error("file error");
    for (size_t k = 0; k < image_bytes.size(); ++k)
      x.data()[k] = (image_bytes[k] / float_t(255)) * (scale_max - scale_min) + scale_min;
    std::fill(y.data(), y.data() + y.size(), 0.f);
    for (size_t i = 0; i < label_bytes.size(); ++i)
    {
      if (label_bytes[i] >= classes)
        detail::mnist_error("a label is not below the number of classes");
      y.data()[i * classes + label_bytes[i]] = 1.f;
    }
  };
  return result;
}


}  // namespace mnist
