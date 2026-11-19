#pragma once
#include <skepu>
#ifndef SKEPU_PRECOMPILED
[[maybe_unused]] static skepu::PrecompilerMarker startOf_Flatten_HPP;


float flatten_uf(float x) { return x; }

namespace skepu::dnn::impl
{
template <typename T = float>
class Flatten : public Layer<T>
{
public:
	Flatten() : Layer<T>() {}
	Flatten(Flatten &&) = default;
	~Flatten() override = default;

	void setup(Dimensions input_size) override
	{
		this->m_vals.setLabel(this->label() + " Flatten values");
		this->m_temp.setLabel(this->label() + " Flatten gradient");

		this->m_output_size = {
			std::get<0>(input_size), 1, 1,
			std::get<1>(input_size) * std::get<2>(input_size) * std::get<3>(input_size)
		};

		if (this->m_layer_level != Level::Input)
		{
			this->m_temp.init(
				std::get<0>(input_size), std::get<1>(input_size),
				std::get<2>(input_size), std::get<3>(input_size)
			);
		}

		Layer<T>::setup(input_size);
	}

	Tensor4<T> *forward(Tensor4<T> *inputs, bool /*is_training*/=false) override
	{
		skel_flatmap.setLabel(this->label() + " Flatten forward");
		skel_flatmap(this->m_vals, *inputs);
		return &this->m_vals;
	}

	Tensor4<T> *backward(Tensor4<T> */*inputs*/, Tensor4<T> *gradient, Tensor4<T> */*y*/) override
	{
		// (as the first layer it has no layer before it to give the gradient to: m_temp is not made, and a skeleton call on an
		// empty tensor stops OpenCL)
		if (this->m_layer_level == Level::Input)
			return &this->m_temp;

		skel_flatmap.setLabel(this->label() + " Flatten backward");
		skel_flatmap(this->m_temp, *gradient);


		return &this->m_temp;
	}

	std::string describe() const override { return "Flatten" + this->common_attributes(false); }

	std::string summary() override
	{
		std::stringstream os;
		os << Layer<T>::summary();
		os << "Flatten layer ";
		return os.str();
	}

private:

	Tensor4<T> m_temp;
};
}

namespace skepu::dnn
{
	template <typename T = float, typename... Args>
	impl::Flatten<T> Flatten(Args &&...args)
	{
		return impl::Flatten<T>(std::forward<Args>(args)...);
	}
}

[[maybe_unused]] static skepu::PrecompilerMarker endOf_Flatten_HPP;
#endif // SKEPU_PRECOMPILED
