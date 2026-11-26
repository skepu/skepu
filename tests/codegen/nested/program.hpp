#pragma once
// A header of the program that brings in library headers, one of them through a further header. The line numbers of its includes are past the
// includes of the main file.
//
//
//
//
//
//
//
//
//
//
#include "helpers.hpp"
#include <skepu-lib/ml.hpp>

// a model with the layers, the optimizer and the loss of the DNN library
inline float trained_loss()
{
	using namespace skepu::dnn;
	skepu::Tensor4<float> x(32, 1, 1, 1), y(32, 1, 1, 2);
	skepu::randomize::bernoulli(x, 0.5);   // the class of each sample
	skepu::dnn::one_hot(y, x);
	auto model = SequentialModel(Dimensions{8, 1, 1, 1})
		<< Dense(4).weights(Init::He_uniform).biases(Init::Zero).activation(Act::ReLU)
		<< Dense(2).weights(Init::Xavier_uniform).biases(Init::Zero).activation(Act::SoftMax);
	model.init();
	model.configure(Loss::CategoricalCrossEntropy, Opt::Adam);
	model.fit(x, y, 20, 0.05f, 0.f, "nested", false);
	return std::get<0>(model.evaluate(x, y));
}
