// When skeleton instances build their OpenCL kernels
#pragma once

#include <utility>

namespace skepu
{
	namespace impl
	{
		inline bool &buildAtFirstLaunch()
		{
#ifdef SKEPU_BUILD_AT_FIRST_LAUNCH
			static bool enabled = true;
#else
			static bool enabled = false;
#endif
			return enabled;
		}
	}

	// Skeleton instances that are made from here on build their OpenCL kernels at their first call, not when they are made. Off unless
	// SKEPU_BUILD_AT_FIRST_LAUNCH is defined. Returns the setting before.
	inline bool setBuildAtFirstLaunch(bool enable) { return std::exchange(impl::buildAtFirstLaunch(), enable); }
}
