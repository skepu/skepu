#pragma once
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include <skepu>
#ifndef SKEPU_PRECOMPILED
[[maybe_unused]] static skepu::PrecompilerMarker startOf_DNN_Support_HPP;


float cross_entropy_batched_uf(
		skepu::Index1D index,
		skepu::Ten4<float> y,
		skepu::Ten4<float> s)
{
	size_t item = index.i;
	float epsilon = 1e-9;
	float res = 0;
	for (size_t i = 0; i < y.size_l; ++i)
		res += y(item, 0, 0, i) * log(s(item, 0, 0, i) + epsilon);
	return res;
}

int accuracy_batched_uf(
		skepu::Index1D index,
		skepu::Ten4<float> y,
		skepu::Ten4<float> s)
{
	size_t item = index.i;

	// Single output (binary classification): compare thresholded prediction
	if (y.size_l == 1)
	{
		int label = (y(item, 0, 0, 0) > 0.5f) ? 1 : 0;
		int pred  = (s(item, 0, 0, 0) > 0.5f) ? 1 : 0;
		return (label == pred) ? 1 : 0;
	}

	float max_y = -1e30f;
	float max_s = -1e30f;
	size_t argmax_y = 0;
	size_t argmax_s = 0;

	for (size_t i = 0; i < y.size_l; ++i)
	{
		float this_y = y(item, 0, 0, i);
		float this_s = s(item, 0, 0, i);
		if (this_y > max_y)
		{
			max_y = this_y;
			argmax_y = i;
		}
		if (this_s > max_s)
		{
			max_s = this_s;
			argmax_s = i;
		}
	}
	return (argmax_y == argmax_s) ? 1 : 0;
}


// Gradient of categorical cross-entropy w.r.t. the softmax output (dL/ds).
// The softmax layer's backward pass then applies the softmax Jacobian.
float cce_grad_uf(float pred, float gold) { return -gold / (pred + 1e-9f); }

// Works regardless of weights shape, i.e., on dense weight matrices,
// convolutional weight tensors, bias vectors
float update_params_uf(float old_weight, float gradient, float learning_rate)
{
	float val = old_weight - learning_rate * gradient;
#ifdef SKEPU_DNN_WEIGHT_CAP
	// Optional clipping of parameters (disabled by default)
	const float cap = SKEPU_DNN_WEIGHT_CAP;
	if (val > cap) val = cap;
	if (val < -cap) val = -cap;
#endif
	return val;
}

// Adam update of one parameter. m and v are the running first and second moment estimates of the
// gradient; corr1 = 1 - beta1^t and corr2 = 1 - beta2^t correct their initialization bias.
// Returns the new (parameter, m, v).
skepu::multiple<float, float, float>
adam_update_uf(float w, float g, float m, float v,
	float lr, float beta1, float beta2, float epsilon, float corr1, float corr2)
{
	float m_new = beta1 * m + (1.f - beta1) * g;
	float v_new = beta2 * v + (1.f - beta2) * g * g;
	float m_hat = m_new / corr1;
	float v_hat = v_new / corr2;
	float w_new = w - lr * m_hat / (sqrt(v_hat) + epsilon);
	return skepu::ret(w_new, m_new, v_new);
}

template <typename T> T sum_uf(T a, T b) { return a + b; }


// Initialization
float init_zero_uf() { return 0; }

template <typename T>
T init_random_uniform_uf(skepu::Random<1> &rand, T min, T max)
{
	T val = rand.getNormalized() * (max - min) + min;
	return val;
}


float propagate_loss_gradient_uf(
skepu::Index4D index,
skepu::Ten4<float> gradient,
skepu::Mat<float> weights)
{
	float sum = 0;
	for (size_t i = 0; i < gradient.size_l; ++i)
	{
		sum += gradient(index.i, 0, 0, i) * weights(index.l, i);
	}
	return sum;
}


/// binary cross entropy
/****************************** Binary Loss function *********************************************/

float binary_cross_entropy(skepu::Index1D index, skepu::Ten4<float> y, skepu::Ten4<float> y_pred) //s
{
	size_t item = index.i;

	float epsilon = 1e-9;
	float res = 0;
	float val = y_pred(item,0,0,0);

	if(val > 1.0 - epsilon){
		val = 1.0 - epsilon;
	}
	if(val < epsilon){
		val = epsilon;
	}
	res += y(item,0,0,0) * log(val) + (1 - y(item,0,0,0)) * log(1 - val);


	return res;
}

// backward
float BCE_grad_uf(skepu::Index4D index, skepu::Ten4<float> y_pred, skepu::Ten4<float> y ){
	size_t item = index.i;
	float epsilon = 1e-9;
	float val = y_pred(item,0,0,0);

	if(val > 1.0 - epsilon){
		val = 1.0 - epsilon; }
	if(val < epsilon){
		val = epsilon; }

	float numerator = val - y(item,0,0,0) ;
	float denominator = val * (1 - val);
	return numerator / denominator ;
}


// Forward

float flatmap_uf(float a) { return a; }


auto skel_flatmap = skepu::Map(flatmap_uf);

// The items before `skip` become 0: the sums of a batch that overlaps the previous one count only the new items
float mask_before_float_uf(skepu::Index1D index, float a, size_t skip) { return index.i >= skip ? a : 0.f; }
int mask_before_int_uf(skepu::Index1D index, int a, size_t skip) { return index.i >= skip ? a : 0; }
auto skel_mask_before_float = skepu::Map<1>(mask_before_float_uf);
auto skel_mask_before_int = skepu::Map<1>(mask_before_int_uf);

// The loss and the accuracy of a batch are a Map (per-sample values) followed by a Reduce. They could also be one
// MapReduce<0> each, e.g. skepu::MapReduce<0>(cross_entropy_batched_uf, sum_uf<float>), which avoids the temporary
// vector; the per-sample values are kept because evaluate() needs them to leave out the overlap of a remainder batch.
auto skel_cross_entropy_batched_loss_map = skepu::Map<0>(cross_entropy_batched_uf);
auto skel_accuracy_batched_map = skepu::Map<0>(accuracy_batched_uf);
auto skel_cross_entropy_batched_loss_reduce = skepu::Reduce(sum_uf<float>);
auto skel_accuracy_batched_reduce = skepu::Reduce(sum_uf<int>);

// Initialization
auto skel_init_zero = skepu::Map<0>(init_zero_uf);
auto skel_init_random_uniform = skepu::Map<0>(init_random_uniform_uf<float>);

// Backprop
auto skel_delta_cce = skepu::Map(cce_grad_uf);

auto skel_update_params = skepu::Map<2>(update_params_uf);

// Outputs: parameter, m, v. Elementwise inputs: parameter, gradient, m, v
auto skel_adam_update = skepu::Map<4>(adam_update_uf);


auto skel_propagate_loss_gradient         = skepu::Map(propagate_loss_gradient_uf);


// bce forward and back ward skel
// forward
auto skel_binary_cross_entropy_loss_map = skepu::Map<0>(binary_cross_entropy);
// back
auto skel_delta_bce = skepu::Map(BCE_grad_uf);

namespace skepu::dnn {
using Dimensions = std::tuple<size_t, size_t, size_t, size_t>;

enum class Level { Input, Hidden, Output };

enum class Init { Uniform, Zero, Xavier_uniform, Xavier_normal, He_uniform, He_normal };

enum class Act { None, ReLU, Sigmoid, TanH, SoftMax, LeakyReLU, ELU };

enum class Loss { CategoricalCrossEntropy, BinaryCrossEntropy };

enum class Opt { SGD, Adam};

using ModelType = float;

// Names used in model files
inline const char *to_string(Init i)
{
	switch (i)
	{
	case Init::Uniform: return "Uniform";
	case Init::Zero: return "Zero";
	case Init::Xavier_uniform: return "Xavier_uniform";
	case Init::Xavier_normal: return "Xavier_normal";
	case Init::He_uniform: return "He_uniform";
	case Init::He_normal: return "He_normal";
	}
	return "Uniform";
}

inline const char *to_string(Act a)
{
	switch (a)
	{
	case Act::None: return "None";
	case Act::ReLU: return "ReLU";
	case Act::Sigmoid: return "Sigmoid";
	case Act::TanH: return "TanH";
	case Act::LeakyReLU: return "LeakyReLU";
	case Act::ELU: return "ELU";
	case Act::SoftMax: return "SoftMax";
	}
	return "None";
}

inline bool init_from_string(const std::string &s, Init &out)
{
	for (Init i : {Init::Uniform, Init::Zero, Init::Xavier_uniform, Init::Xavier_normal, Init::He_uniform, Init::He_normal})
		if (s == to_string(i)) { out = i; return true; }
	return false;
}

inline bool act_from_string(const std::string &s, Act &out)
{
	for (Act a : {Act::None, Act::ReLU, Act::Sigmoid, Act::TanH, Act::SoftMax, Act::LeakyReLU, Act::ELU})
		if (s == to_string(a)) { out = a; return true; }
	return false;
}

// ---------------- labels: classes to one-hot vectors, and predictions to classes ----------------
//
// The labels of a classification are the n x 1 x 1 x C tensors of the one-hot vectors that the models are trained on and the predictions
// have the shape of; the datasets and the programs have the classes as numbers.
//
//   skepu::Tensor4<float> y = skepu::dnn::one_hot(classes, 10);   // classes: a vector (or tensor) of n class numbers, from 0 to 9
//   skepu::dnn::one_hot(y, classes);                              // the same, into a tensor that is made (the first y.size_i() classes)
//   skepu::Vector<int> predicted = skepu::dnn::argmax(scores);    // the class of each sample: the first largest element of its scores
//
// Both are skeleton calls: they work on all backends and on distributed containers, and the host does not touch the elements. The class
// numbers can be integers or floating-point numbers; one that is not an integer from 0 to C - 1 is an error (the check is a MapReduce, over
// all the classes that are given, also if more than n of them are).
namespace detail {

	template<typename T>
	float one_hot_element(skepu::Index4D index, skepu::Vec<T> classes)
	{
		return ((int)classes[index.i] == (int)index.l) ? 1.f : 0.f;
	}

	template<typename T>
	float one_hot_element_of_tensor(skepu::Index4D index, skepu::Ten4<T> classes)
	{
		return ((int)classes(index.i, 0, 0, 0) == (int)index.l) ? 1.f : 0.f;
	}

	template<typename T>
	int class_out_of_range(T cls, int num_classes)
	{
		return ((int)cls < 0 || (int)cls >= num_classes || (T)(int)cls != cls) ? 1 : 0;
	}

	inline int sum_of_ints(int a, int b) { return a + b; }

	// The first of the largest scores of the sample
	template<typename R>
	R argmax_of_scores(skepu::Index1D index, skepu::Ten4<float> scores)
	{
		R best = 0;
		float largest = scores(index.i, 0, 0, 0);
		for (size_t c = 1; c < scores.size_l; ++c)
			if (scores(index.i, 0, 0, c) > largest)
			{
				largest = scores(index.i, 0, 0, c);
				best = (R)c;
			}
		return best;
	}
}

// Fills out (n x 1 x 1 x C) with the one-hot vectors of the first n of the classes
template<typename T>
void one_hot(skepu::Tensor4<float> &out, skepu::Vector<T> &classes SKEPU_CALL_SITE_PARAM)
{
	SKEPU_TRACE_API("dnn.one_hot");
	if (out.size_j() != 1 || out.size_k() != 1)
		SKEPU_ERROR("skepu::dnn::one_hot: the labels must be n x 1 x 1 x classes, not " << out.size_i() << " x " << out.size_j() << " x " << out.size_k() << " x " << out.size_l());
	if (classes.size() < out.size_i())
		SKEPU_ERROR("skepu::dnn::one_hot: " << classes.size() << " classes for " << out.size_i() << " labels");

	auto check = skepu::MapReduce<1>(detail::class_out_of_range<T>, detail::sum_of_ints);
	check.setLabel("dnn::one_hot check");
	const int invalid = static_cast<int>(check(classes, (int)out.size_l()));
	if (invalid != 0)
		SKEPU_ERROR("skepu::dnn::one_hot: " << invalid << " of the classes are not integers from 0 to " << out.size_l() - 1);

	auto skel = skepu::Map<0>(detail::one_hot_element<T>);
	skel.setLabel("dnn::one_hot");
	skel(out, classes);
}

// For classes in a tensor (n x 1 x 1 x 1): on MPI a tensor is not a vector
template<typename T>
void one_hot(skepu::Tensor4<float> &out, skepu::Tensor4<T> &classes SKEPU_CALL_SITE_PARAM)
{
	SKEPU_TRACE_API("dnn.one_hot");
	if (out.size_j() != 1 || out.size_k() != 1)
		SKEPU_ERROR("skepu::dnn::one_hot: the labels must be n x 1 x 1 x classes, not " << out.size_i() << " x " << out.size_j() << " x " << out.size_k() << " x " << out.size_l());
	if (classes.size_j() != 1 || classes.size_k() != 1 || classes.size_l() != 1)
		SKEPU_ERROR("skepu::dnn::one_hot: the classes must be n x 1 x 1 x 1, not " << classes.size_i() << " x " << classes.size_j() << " x " << classes.size_k() << " x " << classes.size_l());
	if (classes.size_i() < out.size_i())
		SKEPU_ERROR("skepu::dnn::one_hot: " << classes.size_i() << " classes for " << out.size_i() << " labels");

	auto check = skepu::MapReduce<1>(detail::class_out_of_range<T>, detail::sum_of_ints);
	check.setLabel("dnn::one_hot check");
	const int invalid = static_cast<int>(check(classes, (int)out.size_l()));
	if (invalid != 0)
		SKEPU_ERROR("skepu::dnn::one_hot: " << invalid << " of the classes are not integers from 0 to " << out.size_l() - 1);

	auto skel = skepu::Map<0>(detail::one_hot_element_of_tensor<T>);
	skel.setLabel("dnn::one_hot");
	skel(out, classes);
}

// The one-hot labels (n x 1 x 1 x num_classes) of the n classes
template<typename T>
skepu::Tensor4<float> one_hot(skepu::Vector<T> &classes, size_t num_classes, std::string label = "one-hot labels" SKEPU_CALL_SITE_PARAM)
{
	SKEPU_TRACE_API("dnn.one_hot");
	skepu::Tensor4<float> out(classes.size(), 1, 1, num_classes, label, 0.f);
	one_hot(out, classes);
	return out;
}

// The class of each of the n samples of scores (n x 1 x 1 x C): the index of its first largest score (the integer type R is int by default)
template<typename R = int>
skepu::Vector<R> argmax(skepu::Tensor4<float> &scores, std::string label = "predicted classes" SKEPU_CALL_SITE_PARAM)
{
	SKEPU_TRACE_API("dnn.argmax");
	if (scores.size_j() != 1 || scores.size_k() != 1)
		SKEPU_ERROR("skepu::dnn::argmax: the scores must be n x 1 x 1 x classes, not " << scores.size_i() << " x " << scores.size_j() << " x " << scores.size_k() << " x " << scores.size_l());
	skepu::Vector<R> classes(scores.size_i(), label);
	auto skel = skepu::Map<0>(detail::argmax_of_scores<R>);
	skel.setLabel("dnn::argmax");
	skel(classes, scores);
	return classes;
}

// ---- Data sets: the data and its preparation belong to the program (examples/dnn); the model needs a Dataset or tensors.

namespace detail
{
	// Element index of the batch of samples [first, first + n) of a tensor data set. A sample is read in element order, so its shape may
	// differ from the batch's: (28, 28, 1) and (1, 28, 28).
	inline float batch_element(skepu::Index4D index, skepu::Ten4<float> src, size_t first, size_t batch_j, size_t batch_k, size_t batch_l)
	{
		const size_t sample = src.size_j * src.size_k * src.size_l;
		const size_t at = (first + index.i) * sample + (index.j * batch_k + index.k) * batch_l + index.l;
		return src(at / sample, (at / (src.size_k * src.size_l)) % src.size_j, (at / src.size_l) % src.size_k, at % src.size_l);
	}
}

static auto skel_batch = skepu::Map<0>(detail::batch_element);

// A data set as the model sees it: its size and a function that fills the batch buffers. The format is the program's:
// examples/dnn/mnist.hpp and cifar10.hpp make Datasets. The model also takes tensors.
template<typename T = float>
struct Dataset
{
	size_t samples = 0;
	size_t label_size = 0; // elements of the label of a sample

	// Fills x and y, chunks of the batch buffers, with the samples [first + x.origin_i(), first + x.origin_i() + x.size_i()) of the
	// data set. Called on every part, for the rows that it owns; x.origin_i() == y.origin_i().
	std::function<void(size_t first, Chunk4D<T> x, Chunk4D<T> y)> fill;

	Dataset subset(size_t offset, size_t count) const
	{
		if (offset + count > this->samples)
			SKEPU_ERROR("SkePU-DNN: the subset [" << offset << ", " << offset + count << ") is outside the data set of " << this->samples << " samples");
		Dataset result;
		result.samples = count;
		result.label_size = this->label_size;
		result.fill = [parent = this->fill, offset](size_t first, Chunk4D<T> x, Chunk4D<T> y) { parent(offset + first, x, y); };
		return result;
	}
};

struct DebugSink {
	template <typename T> DebugSink &operator<<(T const &) { return *this; }
};

static DebugSink debugSink;

#ifdef DNN_DEBUG
static auto &dnn_debug = std::cout;
#else
static auto &dnn_debug = debugSink;
#endif
}

[[maybe_unused]] static skepu::PrecompilerMarker endOf_DNN_Support_HPP;
#endif // SKEPU_PRECOMPILED
