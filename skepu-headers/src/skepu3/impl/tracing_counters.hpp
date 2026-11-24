// tracing_counters.hpp — what the host did during a skeleton call: CPU time, page faults, context switches and, where the system allows, hardware counters.
//
// Proof of concept. A call of the CPU or OpenMP backend takes a sample when its event starts and another when it ends (see Tracer::startEvent and Tracer::call), so
// no skeleton code is involved. It is off unless SKEPU_TRACE_COUNTERS is set in the environment (the reads cost microseconds, which distorts calls that
// are that short).
//
// Sources, by platform (what a platform does not have is left out of the trace, and header.counters says what the values are from):
//   clock_gettime(CLOCK_PROCESS_CPUTIME_ID)  CPU time of all threads of the process (POSIX, also macOS): with the wall time, how many threads were busy
//   getrusage(RUSAGE_SELF)                   page faults, context switches (POSIX; macOS has the fields, with less to say)
//   perf_event_open                          Linux, if kernel.perf_event_paranoid allows it: cycles, instructions, cache and branch misses, an event of each
//                                            thread of the process, found in /proc/self/task at each sample. (One event with `inherit` does not do: it counts the
//                                            threads that a parallel region makes only in part while they are made.) The first sample makes the OpenMP threads
//                                            first, so that they are there to be counted; a thread that is made later counts from the sample that finds it.
//                                            On a hybrid CPU an event counts on the cores of one kind only, so each thread has an event for each kind, and
//                                            the time that each was counting says how long the thread ran on that kind of core.
//
// Standard library and POSIX only.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#include <unistd.h>
#define SKEPU_TRACE_COUNTERS_POSIX 1
#endif
#if defined(__linux__)
#include <dirent.h>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#define SKEPU_TRACE_COUNTERS_PERF 1
#endif
#if defined(__APPLE__)
#include <libproc.h>
#ifdef RUSAGE_INFO_V4   // cycles and instructions of the process: macOS 10.12 and later
#define SKEPU_TRACE_COUNTERS_RUSAGE 1
#endif
#endif

namespace skepu
{
	namespace tracing
	{
		namespace counters
		{
			struct Sample
			{
				long long wall_ns = 0;
				long long process_cpu_ns = 0;
				long minor_faults = 0, major_faults = 0, voluntary_switches = 0, involuntary_switches = 0;
				// cycles, instructions, cache misses, branch misses; negative if the event is not available
				long long perf[4] = {-1, -1, -1, -1};
				// Where the threads ran, on a CPU with cores of different kinds (a hybrid CPU): the time that the threads were running, and what they did on each kind
				long long enabled_ns = 0;
				struct CoreType { long long running_ns = 0, instructions = 0, cycles = 0; } core[4];
			};

			inline bool enabled()
			{
				static const bool on = [] { const char *v = std::getenv("SKEPU_TRACE_COUNTERS"); return v && *v && std::string(v) != "0"; }();
				return on;
			}

			inline long long nanoseconds(clockid_t clock)
			{
				timespec t;
				return clock_gettime(clock, &t) == 0 ? (long long)t.tv_sec * 1000000000LL + t.tv_nsec : -1;
			}

#ifdef SKEPU_TRACE_COUNTERS_RUSAGE
			// whether proc_pid_rusage has given cycles or instructions: it gives zeros on a virtual machine and where the CPU has no counters for it
			inline std::atomic<bool> &rusageWorked()
			{
				static std::atomic<bool> worked{false};
				return worked;
			}
#endif

#ifdef SKEPU_TRACE_COUNTERS_PERF
			// The events of the threads of the process. A thread that has ended keeps its count.
			struct ThreadEvents
			{
				struct Event { int counter, pmu, fd; };   // the counter (0..3), the kind of core (the index in pmus), the file descriptor
				std::mutex mutex;
				std::map<long, std::vector<Event>> fds;   // for each thread, each event that the system gives
				std::vector<uint64_t> pmus;                // on a hybrid CPU the type of each kind of core (P and E cores count apart); else just 0
				std::vector<std::string> pmuNames;         // cpu_core and cpu_atom on a hybrid Intel CPU; else cpu
				bool started = false;
				bool worked = false;   // an event has been opened
				int error = 0;         // errno of the last one that was not
			};

			// not destroyed: the trace is written when the program exits
			inline ThreadEvents &threadEvents()
			{
				static ThreadEvents &events = *new ThreadEvents;
				return events;
			}

			inline void findPmus(ThreadEvents &events)
			{
				// the generic hardware events of a hybrid CPU count on the performance cores only: a thread that runs on an efficiency core counts nothing. An event of each
				// kind of core (the type in the upper half of the config) counts where the thread runs, and the counts are added.
				for (const char *name : {"cpu_core", "cpu_atom"})
				{
					std::string path = std::string("/sys/devices/") + name + "/type";
					if (FILE *f = std::fopen(path.c_str(), "r"))
					{
						unsigned type = 0;
						if (std::fscanf(f, "%u", &type) == 1)
						{
							events.pmus.push_back(type);
							events.pmuNames.push_back(name);
						}
						std::fclose(f);
					}
				}
				if (events.pmus.empty())
				{
					events.pmus.push_back(0);
					events.pmuNames.push_back("cpu");
				}
			}

			inline void openThreadEvents(ThreadEvents &events, long tid)
			{
				static const uint64_t configs[4] = {PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS, PERF_COUNT_HW_CACHE_MISSES, PERF_COUNT_HW_BRANCH_MISSES};
				auto &list = events.fds[tid];
				for (size_t k = 0; k < events.pmus.size() && k < 4; ++k)
					for (int i = 0; i < 4; ++i)
					{
						perf_event_attr attr = {};
						attr.type = PERF_TYPE_HARDWARE;
						attr.size = sizeof(attr);
						attr.config = configs[i] | (events.pmus[k] << 32);
						attr.exclude_kernel = 1;   // the least that kernel.perf_event_paranoid=2 allows
						attr.exclude_hv = 1;
						// the time that the thread was enabled and the time that the event was counting: an event counts only on the cores of its kind
						attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
						const int fd = (int)syscall(SYS_perf_event_open, &attr, (pid_t)tid, -1, -1, 0);
						if (fd >= 0)
						{
							list.push_back({i, (int)k, fd});
							events.worked = true;
						}
						else
							events.error = errno;
					}
			}

			// An event for each thread that has none (called with the mutex held)
			inline void findThreads(ThreadEvents &events)
			{
				if (!events.started)
				{
					events.started = true;
					findPmus(events);
#ifdef _OPENMP
					// the threads of OpenMP are made at the first parallel region: make them before they are looked for (a region with nothing in it may be removed)
					std::atomic<int> arrived{0};
					#pragma omp parallel
					{
						arrived.fetch_add(1);
					}
#endif
				}
				if (DIR *dir = opendir("/proc/self/task"))
				{
					while (dirent *entry = readdir(dir))
					{
						char *end = nullptr;
						const long tid = std::strtol(entry->d_name, &end, 10);
						if (end != entry->d_name && *end == '\0' && !events.fds.count(tid) && events.fds.size() < 512)
							openThreadEvents(events, tid);
					}
					closedir(dir);
				}
			}
#endif

			/// A sample. Reading the hardware counters of every thread takes tens of microseconds, so the times are taken after that at the start of an interval and before it at
			/// the end: the cost is outside the interval.
			inline Sample take(bool atStart)
			{
				Sample s;
				auto hardware = [&s] {
#ifdef SKEPU_TRACE_COUNTERS_PERF
					ThreadEvents &events = threadEvents();
					std::lock_guard<std::mutex> lock(events.mutex);
					findThreads(events);
					for (const auto &thread : events.fds)
						for (const auto &event : thread.second)
						{
							unsigned long long reading[3] = {0, 0, 0};   // the count, the time enabled, the time counting
							if (read(event.fd, reading, sizeof(reading)) != (ssize_t)sizeof(reading))
								continue;
							const long long value = (long long)reading[0];
							s.perf[event.counter] = std::max(0LL, s.perf[event.counter]) + value;
							if (event.counter == 0 && event.pmu == 0) s.enabled_ns += (long long)reading[1];
							if (event.counter == 0) s.core[event.pmu].cycles += value;
							if (event.counter == 1)
							{
								s.core[event.pmu].instructions += value;
								s.core[event.pmu].running_ns += (long long)reading[2];
							}
						}
#elif defined(SKEPU_TRACE_COUNTERS_RUSAGE)
					rusage_info_v4 info;
					if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&info) == 0 && (info.ri_cycles > 0 || info.ri_instructions > 0))
					{
						s.perf[0] = (long long)info.ri_cycles;
						s.perf[1] = (long long)info.ri_instructions;
						rusageWorked() = true;
					}
#endif
				};
				auto times = [&s] {
#ifdef SKEPU_TRACE_COUNTERS_POSIX
					s.wall_ns = nanoseconds(CLOCK_MONOTONIC);
					s.process_cpu_ns = nanoseconds(CLOCK_PROCESS_CPUTIME_ID);
					rusage usage;
					if (getrusage(RUSAGE_SELF, &usage) == 0)
					{
						s.minor_faults = usage.ru_minflt;
						s.major_faults = usage.ru_majflt;
						s.voluntary_switches = usage.ru_nvcsw;
						s.involuntary_switches = usage.ru_nivcsw;
					}
#endif
				};
				if (atStart) { hardware(); times(); }
				else         { times(); hardware(); }
				return s;
			}

			/// Where the values come from, for the header of the trace (call it after a sample has been taken)
			template<typename Json>
			inline Json describe()
			{
				Json out = Json::object();
				out["calls"] = "host backends (CPU, OpenMP, Hybrid): the values are those of the whole process during the call";
#ifdef SKEPU_TRACE_COUNTERS_POSIX
				out["cpu_time_us"] = "clock_gettime(CLOCK_PROCESS_CPUTIME_ID): CPU time of all threads; busy_threads is this over the wall time of the call (a thread that waits in a spin loop is busy)";
				out["faults_switches"] = "getrusage(RUSAGE_SELF): page faults and context switches of the process";
#endif
#ifdef SKEPU_TRACE_COUNTERS_PERF
				ThreadEvents &events = threadEvents();
				std::lock_guard<std::mutex> lock(events.mutex);
				if (events.worked)
				{
					std::string kinds;
					for (uint64_t pmu : events.pmus) kinds += (kinds.empty() ? "" : ", ") + std::to_string(pmu);
					out["hardware"] = std::string("perf_event_open, an event of each thread of the process, user space only (cycles, instructions, cache misses, branch misses); PMU types: ")
						+ kinds + (events.pmus.size() > 1
							? " (a hybrid CPU: the cores of each type count apart, and the counts are added; p_core_share is the part of the time of the threads on the performance cores,"
							  " ipc_p_core and ipc_e_core are the IPC on each kind, and coverage, if below 1, is the part of the time that the events were counting)"
							: "");
				}
				else
					out["hardware"] = std::string("not available: perf_event_open failed (") + std::strerror(events.error) + "); kernel.perf_event_paranoid may need to be 2 or less";
#elif defined(SKEPU_TRACE_COUNTERS_RUSAGE)
				if (rusageWorked())
					out["hardware"] = "proc_pid_rusage(RUSAGE_INFO_V4): cycles and instructions of the whole process, with the threads that have ended; cache and branch misses are not available on macOS without privileges";
				else
					out["hardware"] = "not available: proc_pid_rusage gave no cycles or instructions";
#else
				out["hardware"] = "not available on this system";
#endif
				return out;
			}

			/// The values of one interval as `{name: value}` pairs, to go into the event of a call. Names that the system cannot give are left out.
			template<typename Json>
			inline Json difference(const Sample &a, const Sample &b)
			{
				Json out = Json::object();
				const double wall = (double)(b.wall_ns - a.wall_ns), cpu = (double)(b.process_cpu_ns - a.process_cpu_ns);
				if (a.wall_ns > 0)
				{
					out["cpu_time_us"] = cpu / 1000.0;
					// how many threads were busy on average: 1 for a sequential call, near the number of threads for a parallel one that scales
					if (wall > 0) out["busy_threads"] = cpu / wall;
					out["minor_faults"] = b.minor_faults - a.minor_faults;
					out["major_faults"] = b.major_faults - a.major_faults;
					out["voluntary_switches"] = b.voluntary_switches - a.voluntary_switches;
					out["involuntary_switches"] = b.involuntary_switches - a.involuntary_switches;
				}
				static const char *names[4] = {"cycles", "instructions", "cache_misses", "branch_misses"};
				for (int i = 0; i < 4; ++i)
					if (a.perf[i] >= 0 && b.perf[i] >= 0)
						out[names[i]] = b.perf[i] - a.perf[i];
				if (out.contains("cycles") && out.contains("instructions") && out["cycles"].template get<long long>() > 0)
					out["ipc"] = out["instructions"].template get<double>() / out["cycles"].template get<double>();
#ifdef SKEPU_TRACE_COUNTERS_PERF
				// On a CPU with cores of different kinds: how much of the time of the threads was on the performance cores (p_core_share), the IPC on each kind (the same
				// work takes more cycles on an efficiency core, and the cycles of the two are not of the same length), and how much of the time the events were
				// counting (coverage: below 1, the counts are short of what the threads did)
				ThreadEvents &events = threadEvents();
				std::lock_guard<std::mutex> lock(events.mutex);
				const double enabled = (double)(b.enabled_ns - a.enabled_ns);
				if (events.pmus.size() > 1 && enabled > 0 && a.perf[1] >= 0)
				{
					double counting = 0;
					for (size_t k = 0; k < events.pmus.size() && k < 4; ++k)
					{
						const double running = (double)(b.core[k].running_ns - a.core[k].running_ns);
						const double instructions = (double)(b.core[k].instructions - a.core[k].instructions), cycles = (double)(b.core[k].cycles - a.core[k].cycles);
						counting += running;
						const std::string &name = events.pmuNames[k];
						if (name == "cpu_core") out["p_core_share"] = running / enabled;
						const char *key = name == "cpu_core" ? "ipc_p_core" : name == "cpu_atom" ? "ipc_e_core" : nullptr;
						if (key && cycles > 0) out[key] = instructions / cycles;
					}
					if (counting / enabled < 0.98) out["coverage"] = counting / enabled;
				}
#endif
				return out;
			}
		}
	}
}
