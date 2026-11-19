// Builds a SkePU-DNN model from a model file, trains it on MNIST, saves it (structure and trained
// parameters) and loads it again to check that the loaded model gives the same test accuracy.
//
// Usage: dnn_model_file model_file batch_size learning_rate epochs backend [--train-samples N] [--test-samples N] [--saved-model FILE]
//   e.g. dnn_model_file models/mnist_cnn.dnn 32 0.05 2 cpu --train-samples 3200 --test-samples 640 --saved-model trained.dnn
//
// Sequential build (no precompiler):
//   clang++ -std=c++20 -O2 -I ../../skepu-headers/src -Wno-attributes dnn_model_file.cpp -o dnn_model_file
#include <iostream>
#include <string>

#define SKEPU_ENABLE_EXCEPTIONS

#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/ml.hpp>

#include <skepu-lib/dnn/mnist.hpp>

using namespace skepu::dnn;

static skepu::Tensor4<float> onehot(skepu::Vector<mnist::label_t> &labels, size_t n)
{
	skepu::Tensor4<float> y(n, 1, 1, 10, "labels", 0.f);
	skepu::dnn::one_hot(y, labels); // (the first n labels)
	return y;
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Training a network that is read from a model file");
	const std::string model_file = args.get<std::string>("model_file");
	const size_t batch_size = args.get<size_t>("batch_size");
	const float learning_rate = args.get<float>("learning_rate");
	const int epochs = args.get<int>("epochs");
	const size_t max_train = args.named<size_t>("train-samples", 0, "use only the first training samples");
	const size_t max_test  = args.named<size_t>("test-samples", 0, "use only the first test samples");
	const std::string saved_file = args.named<std::string>("saved-model", "trained.dnn", "where the trained model is written");
	args.backend().setAsGlobal();
	args.done();

	const std::string data_path = "../data/mnist/";
	skepu::Tensor4<float> train_images = mnist::parse_mnist_images(data_path + "train-images.idx3-ubyte", 0, 1.0);
	skepu::Tensor4<float> test_images  = mnist::parse_mnist_images(data_path + "t10k-images.idx3-ubyte", 0, 1.0);
	skepu::Vector<mnist::label_t> train_labels = mnist::parse_mnist_labels(data_path + "train-labels.idx1-ubyte");
	skepu::Vector<mnist::label_t> test_labels  = mnist::parse_mnist_labels(data_path + "t10k-labels.idx1-ubyte");
	const size_t n_train = max_train ? std::min<size_t>(max_train, train_images.size_i()) : train_images.size_i();
	const size_t n_test  = max_test  ? std::min<size_t>(max_test,  test_images.size_i())  : test_images.size_i();
	skepu::Tensor4<float> train_x = skepu::dnn::take(train_images, n_train, "train images"), test_x = skepu::dnn::take(test_images, n_test, "test images");
	skepu::Tensor4<float> train_y = onehot(train_labels, n_train), test_y = onehot(test_labels, n_test);

	// Build the model from its description
	auto model = load_model(model_file, batch_size);
	skepu::io::cout << model.summary();

	model.configure(Loss::CategoricalCrossEntropy, Opt::SGD);
	model.fit(train_x, train_y, epochs, learning_rate, 0.1, "model_file", true);
	auto score = model.evaluate(test_x, test_y);
	skepu::io::cout << "Test accuracy of the trained model: " << std::get<1>(score) << "\n";

	// Save, load again (the loaded model is ready for inference) and compare
	model.save(saved_file);
	auto loaded = load_model(saved_file, batch_size);
	loaded.configure(Loss::CategoricalCrossEntropy, Opt::SGD);
	auto loaded_score = loaded.evaluate(test_x, test_y);
	skepu::io::cout << "Test accuracy of the model loaded from " << saved_file << ": " << std::get<1>(loaded_score) << "\n";
	return 0;
}
