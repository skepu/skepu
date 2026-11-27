#pragma once
#include <skepu>
#ifndef SKEPU_PRECOMPILED
[[maybe_unused]] static skepu::PrecompilerMarker startOf_Activation_HPP;

[[maybe_unused]] static const bool dnnActivationBefore = skepu::setBuildAtFirstLaunch(true);


float sigmoid_uf(float x)
{
	return 1 / (1 + exp(-x)); // or tanh
}

// Backward pass: x is the pre-activation input, g the incoming gradient
float sigmoid_backward_uf(float x, float g)
{
	float sigma_x = sigmoid_uf(x);
	return g * sigma_x * (1 - sigma_x);
}

// ReLU, leaky ReLU (slope 0.01 for negative inputs) and ELU (alpha = 1).
// The backward functions take the pre-activation input x and the incoming gradient g.
float relu_uf(float x) { return (x > 0) ? x : 0; }

float relu_prime_uf(float x, float g)
{
	return (x > 0) ? g : 0;
}

float leaky_relu_uf(float x) { return (x > 0) ? x : 0.01f * x; }

float leaky_relu_backward_uf(float x, float g)
{
	return (x > 0) ? g : 0.01f * g;
}

float elu_uf(float x) { return (x > 0) ? x : exp(x) - 1.0f; }

float elu_backward_uf(float x, float g)
{
	return (x > 0) ? g : g * exp(x);
}

float tanh_uf(float x) { return tanh(x); }

// Backward pass: x is the pre-activation input, g the incoming gradient
float tanh_backward_uf(float x, float g)
{
	float t = tanh(x);
	return g * (1 - t * t);
}


// SoftMax over the last axis in three steps: the maximum of each row, its sum of exponentials, and the elements
float new_softmax_uf_1(skepu::Index4D index, skepu::Slice3D<float> input)
{
	float max_value = input(index.j, index.k, 0);

	for(size_t i = 0; i < input.size_k; i++){
		if( input(index.j, index.k, i) > max_value ){
			max_value = input(index.j, index.k, i);
		}
	}

	return max_value;
}

float new_softmax_uf_2(skepu::Index4D index, skepu::Slice3D<float> input, skepu::Slice3D<float> max_vals)
{
	float sum = 0;
	for (size_t l = 0; l < input.size_k; l++){
		sum += exp(input(index.j, index.k, l) - max_vals(index.j, index.k, 0));
	}
	return sum;
}

float new_softmax_uf_3(skepu::Index4D index, float x, skepu::Slice3D<float> sums, skepu::Slice3D<float> max_vals)
{
	return exp(x - max_vals(index.j, index.k, 0)) / sums(index.j, index.k, 0);
}

// SoftMax over the last axis in one function: each element finds the maximum and the sum of its row
float softmax_row_uf(skepu::Index4D index, skepu::Slice3D<float> input)
{
	float max_value = input(index.j, index.k, 0);
	for (size_t l = 1; l < input.size_k; l++)
		if (input(index.j, index.k, l) > max_value)
			max_value = input(index.j, index.k, l);

	float sum = 0;
	for (size_t l = 0; l < input.size_k; l++)
		sum += exp(input(index.j, index.k, l) - max_value);
	return exp(input(index.j, index.k, index.l) - max_value) / sum;
}

/****************************** Softmax derivative  *********************************************/

// The incoming gradient times the Jacobian of SoftMax, for the row of the element; output: the result of the forward pass
float softmax_backward_uf(skepu::Index4D index, skepu::Slice3D<float> gradient, skepu::Slice3D<float> output)
{
	float res = 0.0;
	for (size_t j = 0; j < output.size_k; ++j)
	{
		float derivative;
		if (index.l == j)
			derivative = output(index.j, index.k, index.l) * ((float) 1.0 - output(index.j, index.k, index.l));
		else
			derivative = -output(index.j, index.k, index.l) * output(index.j, index.k, j);
		res += derivative * gradient(index.j, index.k, j);
	}
	return res;
}


auto skel_act_sigmoid = skepu::Map(sigmoid_uf);
auto skel_act_relu = skepu::Map(relu_uf);


auto new_softmax_skel_1 = skepu::Map<0>(new_softmax_uf_1);
auto new_softmax_skel_2 = skepu::Map<0>(new_softmax_uf_2);
auto new_softmax_skel_3 = skepu::Map<1>(new_softmax_uf_3);

auto skel_softmax_row = skepu::Map<0>(softmax_row_uf);

auto skel_softmax_backward = skepu::Map<0>(softmax_backward_uf);

auto skel_act_tanh = skepu::Map(tanh_uf);
auto skel_act_leaky_relu = skepu::Map(leaky_relu_uf);
auto skel_act_elu = skepu::Map(elu_uf);


auto skel_act_sigmoid_prime = skepu::Map(sigmoid_backward_uf);
auto skel_act_relu_prime = skepu::Map(relu_prime_uf);
auto skel_act_tanh_prime = skepu::Map(tanh_backward_uf);
auto skel_act_leaky_relu_backward = skepu::Map(leaky_relu_backward_uf);
auto skel_act_elu_backward = skepu::Map(elu_backward_uf);


namespace skepu::dnn::impl
{
	template <typename T = float>
	class Activation : public Layer<T>
	{
	public:
	Activation(Act arg_act) : Layer<T>() { this->m_act = arg_act; }

	// Move constructor
	Activation(Activation<T> &&source) = default;

	void setup(Dimensions input_size) override
	{
		this->m_vals.setLabel(this->label() + " Activation values");
		this->m_temp_vals.setLabel(this->label() + " Activation temporaries");
		this->m_temp_backprop.setLabel(this->label() + " Activation gradients");
		this->m_row_max.setLabel(this->label() + " SoftMax row max");

		this->m_output_size = input_size;


		if (this->m_act == Act::SoftMax)
		{
			this->m_temp_vals.init(
				std::get<0>(this->m_output_size),
				std::get<1>(this->m_output_size),
				std::get<2>(this->m_output_size),
				1
			);
			this->m_row_max.init(
				std::get<0>(this->m_output_size),
				std::get<1>(this->m_output_size),
				std::get<2>(this->m_output_size),
				1
			);
		}

		if (this->m_act == Act::SoftMax)
		{
			this->m_temp_backprop.init(
				std::get<0>(this->m_output_size), std::get<1>(this->m_output_size),
				std::get<2>(this->m_output_size), std::get<3>(this->m_output_size)
			);
		}

		Layer<T>::setup(input_size);
	}

	Tensor4<T> *forward(Tensor4<T> *inputs, bool /*is_training*/=false) override
	{
		Tensor4<T> *target = (this->m_in_place) ? inputs : &this->m_vals;

		if (this->m_act == Act::ReLU)
		{
			skel_act_relu.setLabel(this->label() + " ReLU");
			skel_act_relu(*target, *inputs);
		}
		else if (this->m_act == Act::Sigmoid)
		{
			skel_act_sigmoid.setLabel(this->label() + " Sigmoid");
			skel_act_sigmoid(*target, *inputs);
		}
		else if (this->m_act == Act::SoftMax && this->m_one_kernel && target != inputs)
		{
			skel_softmax_row.setLabel(this->label() + " SoftMax");
			skel_softmax_row(*target, *inputs);
		}
		else if (this->m_act == Act::SoftMax)
		{
			new_softmax_skel_1(this->m_row_max, *inputs);
			new_softmax_skel_2(this->m_temp_vals, *inputs, this->m_row_max);
			new_softmax_skel_3(*target, *inputs, this->m_temp_vals, this->m_row_max);
		}
		else if (this->m_act == Act::TanH)
		{
			skel_act_tanh.setLabel(this->label() + " TanH");
			skel_act_tanh(*target, *inputs);
		}
		else if (this->m_act == Act::LeakyReLU)
		{
			skel_act_leaky_relu.setLabel(this->label() + " LeakyReLU");
			skel_act_leaky_relu(*target, *inputs);
		}
		else if (this->m_act == Act::ELU)
		{
			skel_act_elu.setLabel(this->label() + " ELU");
			skel_act_elu(*target, *inputs);
		}
		return target;
	}

	Tensor4<T> *backward(Tensor4<T> *inputs, Tensor4<T> *gradient, Tensor4<T> */*y*/) override
	{
		Tensor4<T> *target = gradient;

		if (this->m_act == Act::ReLU)
		{
			skel_act_relu_prime.setLabel(this->label() + " ReLU derivative");
			skel_act_relu_prime(*target, *inputs, *gradient);
		}
		else if (this->m_act == Act::Sigmoid)
		{
			skel_act_sigmoid_prime.setLabel(this->label() + " Sigmoid derivative");
			skel_act_sigmoid_prime(*target, *inputs, *gradient);
		}
		else if (this->m_act == Act::SoftMax)
		{
			// Output must not alias the incoming gradient: each output element reads the whole input row
			target = &this->m_temp_backprop;
			skel_softmax_backward.setLabel(this->label() + " SoftMax derivative");
			skel_softmax_backward(*target, *gradient, this->m_vals);
		}
		else if (this->m_act == Act::TanH)
		{
			skel_act_tanh_prime.setLabel(this->label() + " TanH derivative");
			skel_act_tanh_prime(*target, *inputs, *gradient);
		}
		else if (this->m_act == Act::LeakyReLU)
		{
			skel_act_leaky_relu_backward.setLabel(this->label() + " LeakyReLU derivative");
			skel_act_leaky_relu_backward(*target, *inputs, *gradient);
		}
		else if (this->m_act == Act::ELU)
		{
			skel_act_elu_backward.setLabel(this->label() + " ELU derivative");
			skel_act_elu_backward(*target, *inputs, *gradient);
		}

		return target;
	}

	// SoftMax in one kernel, for rows that are short: its work grows with the square of the row length
	void fuse_softmax()
	{
		this->m_one_kernel = std::get<3>(this->m_output_size) <= 64;
	}

	std::string describe() const override { return ""; } // part of the description of the preceding layer

	std::string summary() override
	{
		std::ostringstream os;
		os << Layer<T>::summary();
		os << "Activation layer: ";
		if (this->m_act == Act::ReLU)
			os << "ReLU";
		else if (this->m_act == Act::Sigmoid)
			os << "Sigmoid";
		else if (this->m_act == Act::SoftMax)
			os << "SoftMax";
		else if (this->m_act == Act::TanH)
			os << "TanH";
		else if (this->m_act == Act::LeakyReLU)
			os << "LeakyReLU";
		else if (this->m_act == Act::ELU)
			os << "ELU";
		os << (this->m_in_place ? " (in-place) " : " (not in-place) ");
		return os.str();
	}

	private:
	Tensor4<T> m_temp_vals, m_temp_backprop;
	Tensor4<T> m_row_max;
	bool m_one_kernel = false;
	};
}

[[maybe_unused]] static const bool dnnActivationRestore = skepu::setBuildAtFirstLaunch(dnnActivationBefore);
[[maybe_unused]] static skepu::PrecompilerMarker endOf_Activation_HPP;
#endif // SKEPU_PRECOMPILED
