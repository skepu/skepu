// tracing_threads.hpp — when each thread of the program was running, and on which CPU (SKEPU_TRACE_THREADS).
//
// Linux and macOS; elsewhere a program has no thread runs and the header says so. The program needs no changes: the threads are looked at from the outside.
//
// Linux: each thread has a software sampling event that fires at a fixed period of the time that the thread is running (task clock, user space only, so that
// kernel.perf_event_paranoid=2 allows it), and a sample has the time, the thread and the CPU. A thread that sleeps has no samples, so what is between
// the runs of a thread is where it was not running (it waited, or the system ran something else). A thread that spins is running.
//
//   SKEPU_TRACE_THREADS=<period in microseconds>    1, or no number, is 200. The time of a start or an end of a run is as good as the period.
//
// What it gives (see TRACE_FORMAT.md, Threads): `thread_run` events {thread, start, end, cpu}, a run being the samples of one thread on one CPU that follow
// each other, and in the header the threads, the CPUs (the kind of core and which core) and what the sampling lost.
//
// One event with `inherit` for all the threads would do, but the kernel does not map the buffer of such an event, so each thread has an event and a buffer
// of its own. A thread is found when it exists (the threads of OpenMP are made at the start, the first parallel region), and a thread that is made later runs
// unobserved until the next look, which is every few milliseconds.
//
// macOS: there is no way to sample a thread from outside, so a helper thread polls the threads of the task every period (task_threads, and thread_info for the
// state of each). A thread is running when its state is running, which includes a thread that is ready but has no CPU. The CPU of a run is not known (-1), and
// a run shorter than the period may be missed; the ends of a run are good to a period. A poll takes a few microseconds for each thread.
//
// Standard library, POSIX, and on macOS the Mach interface.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <dirent.h>
#include <linux/perf_event.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#define SKEPU_TRACE_THREADS_PERF 1
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <unistd.h>
#define SKEPU_TRACE_THREADS_MACH 1
#endif

namespace skepu
{
	namespace tracing
	{
		namespace threads
		{
			/// The period of the sampling in microseconds if the program is to be sampled (SKEPU_TRACE_THREADS), else 0.
			inline long period_us()
			{
				static const long period = [] {
					const char *v = std::getenv("SKEPU_TRACE_THREADS");
					if (!v || !*v || std::string(v) == "0") return 0L;
					const long p = std::atol(v);
					return p > 1 ? std::min(p, 100000L) : 200L;
				}();
				return period;
			}

			struct Run
			{
				long index;                // the number of the thread in the trace: in the order that the threads are first seen
				long long start_ns, end_ns;   // CLOCK_MONOTONIC
				int cpu;
			};

#ifdef SKEPU_TRACE_THREADS_PERF
			struct Sampler
			{
				long tid = 0;
				long index = 0;
				int fd = -1;
				perf_event_mmap_page *meta = nullptr;
				char *data = nullptr;
				size_t size = 0, mapped = 0;
				// the run that is going on: its first and last sample
				bool running = false;
				long long first_ns = 0, last_ns = 0;
				int cpu = -1;
			};

			struct State
			{
				std::mutex mutex;
				std::condition_variable wake;
				std::map<long, Sampler> samplers;
				std::vector<Run> pending;               // the runs that are over, for the tracer to write
				std::vector<long> thread_tids;          // by index
				long long offset_us = 0;                // steady clock minus the time of the trace
				long period_ns = 0;
				unsigned long long lost = 0;            // records that the buffers did not have room for
				unsigned long long runs_total = 0;
				bool truncated = false;
				bool started = false, stopping = false;
				long self_tid = 0;                      // the thread that looks at the others: it is not one of the threads of the program
				int error = 0;                          // errno of the last event that could not be opened
				bool worked = false;
				std::thread drainer;
			};

			// not destroyed: the trace is written when the program exits
			inline State &state()
			{
				static State &s = *new State;
				return s;
			}

			inline long long steady_ns()
			{
				timespec t;
				clock_gettime(CLOCK_MONOTONIC, &t);
				return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
			}

			constexpr size_t kMaxRuns = 4000000;    // a trace that has more is cut off (header.thread_sampling.truncated)
			constexpr size_t kDataPages = 16;       // the buffer of a thread: 64 KB, 2000 samples; it is emptied every few milliseconds

			inline void closeRun(State &s, Sampler &t)
			{
				if (!t.running)
					return;
				t.running = false;
				if (s.pending.size() >= kMaxRuns) { s.truncated = true; return; }
				// the first sample comes one period into the run, the last is the end of it
				s.pending.push_back(Run{t.index, t.first_ns - s.period_ns, t.last_ns, t.cpu});
				++s.runs_total;
			}

			inline void sample(State &s, Sampler &t, long long time_ns, int cpu)
			{
				if (t.running && cpu == t.cpu && time_ns - t.last_ns <= s.period_ns * 3 / 2)
				{
					t.last_ns = time_ns;
					return;
				}
				closeRun(s, t);
				t.running = true;
				t.first_ns = t.last_ns = time_ns;
				t.cpu = cpu;
			}

			/// Empties the buffer of a thread (with the mutex held).
			inline void drain(State &s, Sampler &t)
			{
				const uint64_t head = __atomic_load_n(&t.meta->data_head, __ATOMIC_ACQUIRE);
				uint64_t tail = t.meta->data_tail;
				while (tail < head)
				{
					const size_t at = tail % t.size;
					char copy[128];
					const char *record = t.data + at;
					size_t length = reinterpret_cast<const perf_event_header *>(record)->size;
					if (length > sizeof copy || length < sizeof(perf_event_header)) { tail = head; break; }   // nothing that this reads is longer
					if (at + length > t.size)        // the record wraps around the end of the buffer
					{
						const size_t first = t.size - at;
						std::memcpy(copy, t.data + at, first);
						std::memcpy(copy + first, t.data, length - first);
						record = copy;
					}
					const perf_event_header *header = reinterpret_cast<const perf_event_header *>(record);
					if (header->type == PERF_RECORD_SAMPLE)
					{
						// the order of sample_type: TID (pid, tid), TIME, CPU (cpu, reserved)
						const uint32_t *words = reinterpret_cast<const uint32_t *>(record + sizeof(perf_event_header));
						uint64_t time;
						std::memcpy(&time, words + 2, sizeof time);
						sample(s, t, (long long)time, (int)words[4]);
					}
					else if (header->type == PERF_RECORD_LOST)
					{
						uint64_t lost;
						std::memcpy(&lost, record + sizeof(perf_event_header) + 8, sizeof lost);
						s.lost += lost;
					}
					tail += length;
				}
				__atomic_store_n(&t.meta->data_tail, tail, __ATOMIC_RELEASE);
			}

			inline void openSampler(State &s, long tid)
			{
				Sampler t;
				t.tid = tid;
				perf_event_attr attr = {};
				attr.type = PERF_TYPE_SOFTWARE;
				attr.size = sizeof(attr);
				attr.config = PERF_COUNT_SW_TASK_CLOCK;
				attr.sample_period = (uint64_t)s.period_ns;
				attr.sample_type = PERF_SAMPLE_TID | PERF_SAMPLE_TIME | PERF_SAMPLE_CPU;
				attr.exclude_kernel = 1;      // the least that kernel.perf_event_paranoid=2 allows
				attr.exclude_hv = 1;
				attr.use_clockid = 1;         // the clock of the trace (steady_clock is CLOCK_MONOTONIC)
				attr.clockid = CLOCK_MONOTONIC;
				t.fd = (int)syscall(SYS_perf_event_open, &attr, (pid_t)tid, -1, -1, 0);
				if (t.fd < 0) { s.error = errno; s.samplers[tid] = t; return; }
				const size_t page = (size_t)sysconf(_SC_PAGESIZE);
				t.size = page * kDataPages;
				t.mapped = t.size + page;
				void *map = mmap(nullptr, t.mapped, PROT_READ | PROT_WRITE, MAP_SHARED, t.fd, 0);
				if (map == MAP_FAILED)
				{
					s.error = errno;
					close(t.fd);
					t.fd = -1;
					s.samplers[tid] = t;
					return;
				}
				t.meta = static_cast<perf_event_mmap_page *>(map);
				t.data = static_cast<char *>(map) + page;
				t.index = (long)s.thread_tids.size();
				s.thread_tids.push_back(tid);
				s.worked = true;
				s.samplers[tid] = t;
			}

			/// The threads that have no event yet get one (with the mutex held).
			inline void findThreads(State &s)
			{
				if (DIR *dir = opendir("/proc/self/task"))
				{
					while (dirent *entry = readdir(dir))
					{
						char *end = nullptr;
						const long tid = std::strtol(entry->d_name, &end, 10);
						if (end != entry->d_name && *end == '\0' && tid != s.self_tid && !s.samplers.count(tid) && s.samplers.size() < 512)
							openSampler(s, tid);
					}
					closedir(dir);
				}
			}

			inline void look(State &s)
			{
				findThreads(s);
				const long long now = steady_ns();
				for (auto &entry : s.samplers)
				{
					Sampler &t = entry.second;
					if (t.fd < 0)
						continue;
					drain(s, t);
					// a thread that has not been sampled for a while is not running: its run is over, and can be written
					if (t.running && now - t.last_ns > s.period_ns * 4)
						closeRun(s, t);
				}
			}

			/// Starts the sampling: an event for each thread now, and a thread of the tracer that looks at them every few milliseconds.
			/// `offset_us` is the steady clock minus the time of the trace.
			inline void start(long long offset_us)
			{
				if (period_us() == 0)
					return;
				State &s = state();
				std::lock_guard<std::mutex> lock(s.mutex);
				if (s.started)
					return;
				s.started = true;
				s.offset_us = offset_us;
				s.period_ns = period_us() * 1000;
#ifdef _OPENMP
				// the threads of OpenMP are made at the first parallel region: make them before they are looked for (a region with nothing in it may be removed)
				std::atomic<int> arrived{0};
				#pragma omp parallel
				{
					arrived.fetch_add(1);
				}
#endif
				look(s);
				s.drainer = std::thread([&s] {
					std::unique_lock<std::mutex> lock(s.mutex);
					s.self_tid = (long)syscall(SYS_gettid);
					while (!s.stopping)
					{
						s.wake.wait_for(lock, std::chrono::milliseconds(5));
						if (s.stopping)
							break;
						look(s);
					}
				});
			}

			/// Stops the sampling and ends the runs that are going on (the tracer calls it before it writes the last events).
			inline void stop()
			{
				State &s = state();
				{
					std::lock_guard<std::mutex> lock(s.mutex);
					if (!s.started || s.stopping)
						return;
					s.stopping = true;
				}
				s.wake.notify_all();
				if (s.drainer.joinable())
					s.drainer.join();
				std::lock_guard<std::mutex> lock(s.mutex);
				for (auto &entry : s.samplers)
					if (entry.second.fd >= 0)
					{
						drain(s, entry.second);
						closeRun(s, entry.second);
						munmap(entry.second.meta, entry.second.mapped);
						close(entry.second.fd);
						entry.second.fd = -1;
					}
			}

			/// The runs that are over, taken from the sampling (times of the trace, in microseconds).
			inline std::vector<Run> take(long long &offset_us)
			{
				State &s = state();
				std::lock_guard<std::mutex> lock(s.mutex);
				offset_us = s.offset_us;
				std::vector<Run> runs;
				runs.swap(s.pending);
				return runs;
			}

			inline bool sampling()
			{
				State &s = state();
				std::lock_guard<std::mutex> lock(s.mutex);
				return s.started;
			}

			// ── The header ────────────────────────────────────────────────────────────

			inline std::string readFile(const std::string &path)
			{
				std::string text;
				if (FILE *f = std::fopen(path.c_str(), "r"))
				{
					char buffer[256];
					size_t n;
					while ((n = std::fread(buffer, 1, sizeof buffer, f)) > 0)
						text.append(buffer, n);
					std::fclose(f);
				}
				while (!text.empty() && (text.back() == '\n' || text.back() == ' '))
					text.pop_back();
				return text;
			}

			/// The CPUs of a list such as "0-15" or "0-3,8-11".
			inline std::vector<int> cpuList(const std::string &text)
			{
				std::vector<int> cpus;
				size_t at = 0;
				while (at < text.size())
				{
					size_t comma = text.find(',', at);
					const std::string part = text.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
					const size_t dash = part.find('-');
					const int from = std::atoi(part.c_str()), to = dash == std::string::npos ? from : std::atoi(part.c_str() + dash + 1);
					for (int c = from; c <= to; ++c)
						cpus.push_back(c);
					if (comma == std::string::npos)
						break;
					at = comma + 1;
				}
				return cpus;
			}

			/// What the header of the trace says: the threads, the CPUs, and how the sampling went. `Json` is nlohmann::json.
			template<typename Json>
			inline Json describeThreads()
			{
				State &s = state();
				std::lock_guard<std::mutex> lock(s.mutex);
				Json out = Json::array();
				for (size_t i = 0; i < s.thread_tids.size(); ++i)
					out.push_back(Json{{"index", i}, {"tid", s.thread_tids[i]}, {"main", s.thread_tids[i] == (long)getpid()}});
				return out;
			}

			template<typename Json>
			inline Json describeCpus()
			{
				Json out = Json::array();
				const std::vector<int> performance = cpuList(readFile("/sys/devices/cpu_core/cpus")), efficiency = cpuList(readFile("/sys/devices/cpu_atom/cpus"));
				for (int cpu = 0; cpu < 4096; ++cpu)
				{
					const std::string directory = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
					if (access(directory.c_str(), F_OK) != 0)
						break;
					const std::string core = readFile(directory + "/topology/core_id");
					if (core.empty())
						continue;      // a CPU that is off
					Json entry = Json{{"cpu", cpu}, {"core", std::atoi(core.c_str())}};
					const std::string package = readFile(directory + "/topology/physical_package_id");
					if (!package.empty()) entry["package"] = std::atoi(package.c_str());
					if (std::find(performance.begin(), performance.end(), cpu) != performance.end()) entry["type"] = "P";
					else if (std::find(efficiency.begin(), efficiency.end(), cpu) != efficiency.end()) entry["type"] = "E";
					out.push_back(entry);
				}
				return out;
			}

			template<typename Json>
			inline Json describeSampling()
			{
				State &s = state();
				std::lock_guard<std::mutex> lock(s.mutex);
				Json out = Json::object();
				out["period_us"] = period_us();
				out["method"] = "perf_event_open: a software task-clock sampling event on each thread, user space only; a run is the samples of a thread on one CPU that follow each other; "
					"a thread that sleeps has no samples; the start of a run is one period before its first sample";
				if (!s.worked)
					out["available"] = std::string("not available: perf_event_open failed (") + std::strerror(s.error) + "); kernel.perf_event_paranoid may need to be 2 or less";
				out["lost_records"] = s.lost;
				if (s.truncated) out["truncated"] = true;
				return out;
			}
#elif defined(SKEPU_TRACE_THREADS_MACH)
			constexpr size_t kMaxRuns = 4000000;    // a trace that has more is cut off (header.thread_sampling.truncated)

			struct Sampler
			{
				long index = 0;
				bool running = false;
				bool seen = false;               // in the last poll
				long long poll_ns = 0;           // the time of the last poll that saw the thread
				long long first_ns = 0;          // the start of the run that is going on: halfway between the poll before the first one that saw it running, and that
				long long last_ns = 0;           // the last poll that saw it running
			};

			struct State
			{
				std::mutex mutex;
				std::condition_variable wake;
				std::map<uint64_t, Sampler> samplers;      // by the id of the thread
				std::vector<Run> pending;                  // the runs that are over, for the tracer to write
				std::vector<uint64_t> thread_ids;          // by index
				uint64_t main_id = 0;                      // the thread that was made first: the main thread
				uint64_t self_id = 0;                      // the thread that polls: it is not one of the threads of the program
				long long offset_us = 0;                   // steady clock minus the time of the trace
				long long period_ns = 0;
				unsigned long long polls = 0, late = 0;    // late: a poll that came more than two periods after the one before
				long long first_poll_ns = 0, last_poll_ns = 0, poll_cost_ns = 0;
				bool truncated = false;
				bool started = false, stopping = false;
				bool worked = false;
				int error = 0;                             // the kern_return_t of the last call that failed
				std::thread poller;
			};

			// not destroyed: the trace is written when the program exits
			inline State &state()
			{
				static State &s = *new State;
				return s;
			}

			// the clock of the trace: std::chrono::steady_clock, which is not CLOCK_MONOTONIC on macOS
			inline long long steady_ns()
			{
				return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
			}

			inline void closeRun(State &s, Sampler &t, long long end_ns)
			{
				if (!t.running)
					return;
				t.running = false;
				if (s.pending.size() >= kMaxRuns) { s.truncated = true; return; }
				s.pending.push_back(Run{t.index, t.first_ns, std::max(t.first_ns, end_ns), -1});
			}

			inline bool threadId(thread_act_t thread, uint64_t &id)
			{
				thread_identifier_info_data_t info;
				mach_msg_type_number_t count = THREAD_IDENTIFIER_INFO_COUNT;
				if (thread_info(thread, THREAD_IDENTIFIER_INFO, (thread_info_t)&info, &count) != KERN_SUCCESS)
					return false;
				id = info.thread_id;
				return true;
			}

			/// One look at the threads (with the mutex held).
			inline void poll(State &s)
			{
				const long long now = steady_ns();
				thread_act_array_t list = nullptr;
				mach_msg_type_number_t count = 0;
				const kern_return_t result = task_threads(mach_task_self(), &list, &count);
				if (result != KERN_SUCCESS)
				{
					s.error = result;
					return;
				}
				s.worked = true;
				if (s.polls++ == 0)
					s.first_poll_ns = now;
				s.last_poll_ns = now;
				for (auto &entry : s.samplers)
					entry.second.seen = false;
				// the main thread is the one that was made first: the lowest id, found at the first poll, is index 0
				std::vector<std::pair<uint64_t, bool>> found;
				for (mach_msg_type_number_t i = 0; i < count; ++i)
				{
					uint64_t id;
					thread_basic_info_data_t info;
					mach_msg_type_number_t size = THREAD_BASIC_INFO_COUNT;
					if (threadId(list[i], id) && id != s.self_id
						&& thread_info(list[i], THREAD_BASIC_INFO, (thread_info_t)&info, &size) == KERN_SUCCESS)
						found.push_back({id, info.run_state == TH_STATE_RUNNING && !(info.flags & TH_FLAGS_IDLE)});
					mach_port_deallocate(mach_task_self(), list[i]);
				}
				vm_deallocate(mach_task_self(), (vm_address_t)list, count * sizeof(thread_act_t));
				if (s.samplers.empty() && !found.empty())
				{
					s.main_id = std::min_element(found.begin(), found.end())->first;
					s.samplers[s.main_id].index = 0;
					s.thread_ids.push_back(s.main_id);
				}
				for (const auto &f : found)
				{
					if (!s.samplers.count(f.first) && s.samplers.size() < 512)
					{
						s.samplers[f.first].index = (long)s.thread_ids.size();
						s.thread_ids.push_back(f.first);
					}
					auto it = s.samplers.find(f.first);
					if (it == s.samplers.end())
						continue;
					Sampler &t = it->second;
					const long long before = t.poll_ns > 0 ? t.poll_ns : now - s.period_ns;
					if (f.second)
					{
						if (!t.running)
						{
							t.running = true;
							t.first_ns = (before + now) / 2;
						}
						t.last_ns = now;
					}
					else if (t.running)
						closeRun(s, t, (t.last_ns + now) / 2);
					t.poll_ns = now;
					t.seen = true;
				}
				// a thread that has ended is not running
				for (auto &entry : s.samplers)
					if (!entry.second.seen && entry.second.running)
						closeRun(s, entry.second, (entry.second.last_ns + now) / 2);
				s.poll_cost_ns += steady_ns() - now;
			}

			/// Starts the sampling: a thread of the tracer that polls the others every period. `offset_us` is the steady clock minus the time of the trace.
			inline void start(long long offset_us)
			{
				if (period_us() == 0)
					return;
				State &s = state();
				std::lock_guard<std::mutex> lock(s.mutex);
				if (s.started)
					return;
				s.started = true;
				s.offset_us = offset_us;
				s.period_ns = period_us() * 1000;
#ifdef _OPENMP
				// the threads of OpenMP are made at the first parallel region: make them before they are looked at (a region with nothing in it may be removed)
				std::atomic<int> arrived{0};
				#pragma omp parallel
				{
					arrived.fetch_add(1);
				}
#endif
				poll(s);
				s.poller = std::thread([&s] {
					std::unique_lock<std::mutex> lock(s.mutex);
					thread_act_t self = mach_thread_self();
					threadId(self, s.self_id);
					mach_port_deallocate(mach_task_self(), self);
					auto next = std::chrono::steady_clock::now();
					const auto period = std::chrono::nanoseconds(s.period_ns);
					while (!s.stopping)
					{
						next += period;
						if (s.wake.wait_until(lock, next, [&s] { return s.stopping; }))
							break;
						const long long before = steady_ns();
						if (before - std::chrono::duration_cast<std::chrono::nanoseconds>(next.time_since_epoch()).count() > 2 * s.period_ns)
						{
							++s.late;
							next = std::chrono::steady_clock::now();   // do not catch up with polls that are all at once
						}
						poll(s);
					}
				});
			}

			/// Stops the sampling and ends the runs that are going on (the tracer calls it before it writes the last events).
			inline void stop()
			{
				State &s = state();
				{
					std::lock_guard<std::mutex> lock(s.mutex);
					if (!s.started || s.stopping)
						return;
					s.stopping = true;
				}
				s.wake.notify_all();
				if (s.poller.joinable())
					s.poller.join();
				std::lock_guard<std::mutex> lock(s.mutex);
				const long long now = steady_ns();
				for (auto &entry : s.samplers)
					closeRun(s, entry.second, now);
			}

			/// The runs that are over, taken from the sampling (times of the trace, in microseconds).
			inline std::vector<Run> take(long long &offset_us)
			{
				State &s = state();
				std::lock_guard<std::mutex> lock(s.mutex);
				offset_us = s.offset_us;
				std::vector<Run> runs;
				runs.swap(s.pending);
				return runs;
			}

			inline bool sampling()
			{
				State &s = state();
				std::lock_guard<std::mutex> lock(s.mutex);
				return s.started;
			}

			template<typename Json>
			inline Json describeThreads()
			{
				State &s = state();
				std::lock_guard<std::mutex> lock(s.mutex);
				Json out = Json::array();
				for (size_t i = 0; i < s.thread_ids.size(); ++i)
					out.push_back(Json{{"index", i}, {"tid", s.thread_ids[i]}, {"main", s.thread_ids[i] == s.main_id}});
				return out;
			}

			/// macOS does not say which CPU a thread ran on
			template<typename Json> inline Json describeCpus() { return Json::array(); }

			template<typename Json>
			inline Json describeSampling()
			{
				State &s = state();
				std::lock_guard<std::mutex> lock(s.mutex);
				Json out = Json::object();
				out["period_us"] = period_us();
				out["method"] = "mach: a thread of the tracer polls task_threads and thread_info every period; a thread is running if its state is running (a thread that is ready and "
					"has no CPU too); the CPU is not known (cpu is -1); a run shorter than the period may be missed; the start and the end of a run are good to a period";
				if (!s.worked)
					out["available"] = std::string("not available: task_threads failed (kern_return_t ") + std::to_string(s.error) + ")";
				out["polls"] = s.polls;
				out["late_polls"] = s.late;
				// the time between polls is longer than the period when the threads of the program keep the thread of the tracer from running
				if (s.polls > 0)
					out["mean_poll_us"] = (double)s.poll_cost_ns / 1000.0 / (double)s.polls;
				if (s.polls > 1)
					out["mean_interval_us"] = (double)(s.last_poll_ns - s.first_poll_ns) / 1000.0 / (double)(s.polls - 1);
				if (s.truncated) out["truncated"] = true;
				return out;
			}
#else
			inline void start(long long) {}
			inline void stop() {}
			inline std::vector<Run> take(long long &offset_us) { offset_us = 0; return {}; }
			inline bool sampling() { return false; }
			template<typename Json> inline Json describeThreads() { return Json::array(); }
			template<typename Json> inline Json describeCpus() { return Json::array(); }
			template<typename Json> inline Json describeSampling()
			{
				Json out = Json::object();
				out["period_us"] = period_us();
				out["available"] = "not available on this system";
				return out;
			}
#endif
		}
	}
}
