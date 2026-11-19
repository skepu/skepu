// Toy classification on a data set that is generated on the device: no data files, so it also works as a
// quick check of a backend (PRNG kernels, Map with random numbers, training end to end).
//
// Each sample is a random integer class c in [0, classes), given to the network as a single input value;
// the target is the one-hot vector of c. A small MLP learns this mapping.
//
// Usage: dnn_artificial batch_size learning_rate epochs [backend] [--classes N] [--train N]
//
// Sequential build (no precompiler):
//   clang++ -std=c++20 -O2 -I ../../skepu-headers/src -Wno-attributes dnn_artificial.cpp -o dnn_artificial
#include <iostream>
#include <string>

#define SKEPU_ENABLE_EXCEPTIONS

#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/ml.hpp>

using namespace skepu::dnn;

// A random class in [0, classes) for every sample
float random_class_uf(skepu::Random<1> &rand, int classes)
{
	return (int)(rand.getNormalized() * classes);
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Toy classification on data generated on the device: no data files");
	const size_t batch_size = args.get<size_t>("batch_size");
	const float learning_rate = args.get<float>("learning_rate");
	const int epochs = args.get<int>("epochs");
	const int classes = args.named<int>("classes", 5, "the number of classes");
	const size_t n_train = args.named<size_t>("train", 1024, "the number of training samples");
	args.backend().setAsGlobal();
	args.done();
	const size_t n_test = 256;

	auto generate_class = skepu::Map<0>(random_class_uf);
	skepu::PRNG prng(0);
	generate_class.setPRNG(prng);

	skepu::Tensor4<float> train_x(n_train, 1, 1, 1, "train classes"), train_y(n_train, 1, 1, classes, "train targets");
	skepu::Tensor4<float> test_x(n_test, 1, 1, 1, "test classes"), test_y(n_test, 1, 1, classes, "test targets");
	generate_class(train_x, classes);
	skepu::dnn::one_hot(train_y, train_x); // the classes are the elements of train_x
	generate_class(test_x, classes);
	skepu::dnn::one_hot(test_y, test_x);

	auto model = SequentialModel(Dimensions{batch_size, 1, 1, 1})
		<< Dense(32).weights(Init::He_uniform).biases(Init::Uniform).activation(Act::ReLU)
		<< Dense(32).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU)
		<< Dense(classes).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
	model.init();
	model.configure(Loss::CategoricalCrossEntropy, Opt::Adam);
	model.fit(train_x, train_y, epochs, learning_rate, 0.1, "artificial", true);

	auto score = model.evaluate(test_x, test_y);
	skepu::io::cout << "Test loss: " << std::get<0>(score) << " Test accuracy: " << std::get<1>(score) << "\n";
	return 0;
}
