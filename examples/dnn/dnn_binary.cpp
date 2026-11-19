// Binary classification with the SkePU DNN library: the MNIST digits 0 and 1 (a single sigmoid output, binary cross-entropy).
//
// The data preparation is SkePU too: the images of the two classes are counted with a MapReduce (so that every process knows the
// count) and copied to new tensors in a skepu::external section; the binary labels are 0 for the first class and 1 for the second.
//
// Usage: dnn_binary batch_size learning_rate epochs [backend] [--train N] [--test N]
//
// Sequential build (no precompiler):
//   clang++ -std=c++20 -O2 -I ../../skepu-headers/src -Wno-attributes dnn_binary.cpp -o dnn_binary
#include <iostream>
#include <string>
#include <tuple>

#define SKEPU_ENABLE_EXCEPTIONS

#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/util.hpp>
#include <skepu-lib/ml.hpp>

#include "mnist.hpp"

// The first n samples of a data set in tensors (a copy)
float take_element(skepu::Index4D index, skepu::Ten4<float> src)
{
	return src(index.i, index.j, index.k, index.l);
}

auto skel_take = skepu::Map<0>(take_element);

static skepu::Tensor4<float> take(skepu::Tensor4<float> &src, size_t n, std::string label)
{
	skepu::Tensor4<float> dst(n, src.size_j(), src.size_k(), src.size_l(), label);
	skel_take(dst, src);
	return dst;
}

// Is the label one of the two classes?
int in_the_two_classes(int label, int class_a, int class_b)
{
	return (label == class_a || label == class_b) ? 1 : 0;
}

// The images and labels of the two classes only, with the labels 0 (class_a) and 1 (class_b)
std::tuple<skepu::Tensor4<float>*, skepu::Tensor4<float>*>
binary_class(skepu::Tensor4<float> &images, skepu::Vector<mnist::label_t> &labels, int class_a, int class_b)
{
	auto count_classes = skepu::MapReduce<1>(in_the_two_classes, skepu::util::add<int>);
	const int count = static_cast<int>(count_classes(labels, class_a, class_b));

	auto *filtered_images = new skepu::Tensor4<float>(count, images.size_j(), images.size_k(), images.size_l(), "Filtered Images");
	auto *filtered_labels = new skepu::Tensor4<float>(count, 1, 1, 1, "Filtered Labels");

	skepu::external("Binary Classification Filtering", skepu::read(images, labels), [&]
	{
		int index = 0;
		for (size_t i = 0; i < labels.size_i(); i++)
		{
			if (labels(i) != class_a && labels(i) != class_b)
				continue;
			for (size_t h = 0; h < images.size_j(); h++)
				for (size_t w = 0; w < images.size_k(); w++)
					for (size_t c = 0; c < images.size_l(); c++)
						(*filtered_images)(index, h, w, c) = images(i, h, w, c);
			(*filtered_labels)(index, 0, 0, 0) = (labels(i) == class_a) ? 0 : 1;
			index++;
		}
	}, skepu::write(*filtered_images, *filtered_labels));

	return { filtered_images, filtered_labels };
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Binary classification of the MNIST digits 0 and 1");
	const size_t batch_size = args.get<size_t>("batch_size");
	const float learning_rate = args.get<float>("learning_rate");
	const size_t epochs = args.get<size_t>("epochs");
	const size_t max_train = args.named<size_t>("train", 0, "use only the first N training images of the two classes (0: all)");
	const size_t max_test = args.named<size_t>("test", 0, "use only the first N test images of the two classes (0: all)");
	auto spec = args.backend();
	spec.setCPUThreads(8);
	skepu::setGlobalBackendSpec(spec);
	args.done();

	using namespace skepu::dnn;
	auto model = SequentialModel(Dimensions{batch_size, 28, 28, 1})
		<< Conv2D(32).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::ReLU)
		<< MaxPooling2D().kernel(2, 2)
		<< Conv2D(64).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::ReLU)
		<< MaxPooling2D().kernel(2, 2)
		<< Conv2D(64).kernel(3, 3).weights(Init::Xavier_uniform).biases(Init::Zero)
		<< Flatten()
		<< Dense(128).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::ReLU)
		<< Dense(1).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::Sigmoid);

	model.init();
	skepu::io::cout << model.summary();

	const std::string data_path = "../data/mnist/";
	skepu::Tensor4<float> train_images_all = mnist::parse_mnist_images(data_path + "train-images.idx3-ubyte", 0, 1.0);
	skepu::Tensor4<float> test_images_all  = mnist::parse_mnist_images(data_path + "t10k-images.idx3-ubyte", 0, 1.0);
	skepu::Vector<mnist::label_t> train_labels_all = mnist::parse_mnist_labels(data_path + "train-labels.idx1-ubyte");
	skepu::Vector<mnist::label_t> test_labels_all  = mnist::parse_mnist_labels(data_path + "t10k-labels.idx1-ubyte");

	const int class_a = 0, class_b = 1;
	skepu::Tensor4<float> *train_images, *train_labels, *test_images, *test_labels;
	std::tie(train_images, train_labels) = binary_class(train_images_all, train_labels_all, class_a, class_b);
	std::tie(test_images, test_labels)   = binary_class(test_images_all,  test_labels_all,  class_a, class_b);

	// A shorter run: only the first images of the two classes
	if (max_train > 0 && max_train < train_images->size_i())
	{
		auto *images = new skepu::Tensor4<float>(take(*train_images, max_train, "train images"));
		auto *labels = new skepu::Tensor4<float>(take(*train_labels, max_train, "train labels"));
		train_images = images; train_labels = labels;
	}
	if (max_test > 0 && max_test < test_images->size_i())
	{
		auto *images = new skepu::Tensor4<float>(take(*test_images, max_test, "test images"));
		auto *labels = new skepu::Tensor4<float>(take(*test_labels, max_test, "test labels"));
		test_images = images; test_labels = labels;
	}

	skepu::io::cout << "Train images dimensions: "
		<< train_images->size_i() << " x " << train_images->size_j() << " x "
		<< train_images->size_k() << " x " << train_images->size_l() << "\n";

	const std::string name = "mnist_bce_" + std::to_string(batch_size);
	model.configure(Loss::BinaryCrossEntropy, Opt::SGD);
	model.fit(*train_images, *train_labels, epochs, learning_rate, 0.1, name, true);

	skepu::Matrix<int> confusion_matrix(2, 2, "Confusion Matrix", 0);
	auto score = model.evaluate(*test_images, *test_labels, &confusion_matrix);
	skepu::io::cout << "Test loss: " << std::get<0>(score) << " Test accuracy: " << std::get<1>(score) << "\n";
	skepu::io::cout << "Confusion matrix (rows: actual, columns: predicted): " << confusion_matrix << "\n";
	return 0;
}
