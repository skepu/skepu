#pragma once
#include <cstdlib>
#include <string>

// Sets or unsets an environment variable for a scope; the previous state is restored on exit, also when a check throws.
class ScopedEnv
{
public:
	ScopedEnv(const char *name, const char *value): name(name)
	{
		if (const char *old = std::getenv(name))
		{
			had = true;
			previous = old;
		}
		if (value)
			setenv(name, value, 1);
		else
			unsetenv(name);
	}

	ScopedEnv(const ScopedEnv &) = delete;
	ScopedEnv &operator=(const ScopedEnv &) = delete;

	~ScopedEnv()
	{
		if (had)
			setenv(name.c_str(), previous.c_str(), 1);
		else
			unsetenv(name.c_str());
	}

private:
	std::string name, previous;
	bool had = false;
};
