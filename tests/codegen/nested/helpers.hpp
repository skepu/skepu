#pragma once

#define NESTED_ELEMENTS 100

#include <skepu-lib/fill.hpp>
#include <skepu-lib/randomize.hpp>
#include <skepu-lib/blas.hpp>

// y = 2 x + y for x = 0, 1, 2, ... and y = 1
inline void ramp(skepu::Vector<float> &y)
{
	skepu::Vector<float> x(NESTED_ELEMENTS);
	skepu::fill::strided(x, 0.f, 1.f);
	skepu::fill::value(y, 1.f);
	skepu::blas::axpy(NESTED_ELEMENTS, 2.f, x, 1, y, 1);
}

inline void dice(skepu::Vector<int> &values)
{
	skepu::randomize::uniform(values, 1, 6);
}
