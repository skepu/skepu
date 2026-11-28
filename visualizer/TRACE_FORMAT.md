# The trace format

What `SKEPU_TRACING` writes (`skepu3/impl/tracing.h`, `tracing.hpp`) and what SkeVU and the analysis server read: a JSON array of
events, in the order in which they were recorded (a trace is written when the program ends, or by `SKEPU_TRACE_FLUSH()`).
`tests/codegen/tracing_skeletons.cpp` checks the parts of it that are described here, on every backend.

A trace is a JSON array of events, or an object `{ data, header }` whose `data` is that array (the key can be anywhere in the
object). The header has what is known about the run as a whole, in sections: `files` (the hash of each source file, below), `instances`,
`devices`, `mpi` and `clock` (below). SkeVU reads both forms; a trace that is an array has no header.

The object may have `notes`, the user's comments, which SkeVU writes with Notes > Save Trace with Notes and reads back; the tracer does not write it. It is an
array of `{ uid, anchor, text, tint }`. `uid`, a string, names the note and may be left out. `anchor` names the node of the graph that the note is on: `{ type, label, traceIndex }`, the type and label of the node and
the index in `data` of its event; `{ root: true }`, the program; `{ fusion }`, the id of a fusion group. `tint` is a colour tag: `neutral`, `red`, `orange`,
`yellow`, `green`, `blue` or `purple`. Of an MPI program the notes are those of the full trace.

The tracer writes the object with `data` first, one event per line, and the header last (`{"data":[\n<event>,\n...\n],"header":{...}}`).
The file is complete after every flush, and a flush adds to it: events older than the newest 1024 are not rewritten. The tracer flushes by
itself when many events wait. A rename (`relabel`) reaches only the newest 1024 events; a container renamed later keeps its old name in
older events. SkeVU shows a compact trace pretty-printed in the code view.

The section `files` maps the path of each source file that the events name (their `file`) to the SHA-256 of its contents, in hexadecimal, so
that a viewer that gets the sources from somewhere else (an editor) can tell whether it has the version that was run. The hash of a file with
a call of a skeleton is made by the precompiler, of the file as it was compiled; the files of the other events (`external`, regions, snapshots)
are hashed by the tracer when the trace is written, if the file can be read from where the program runs (otherwise it has no entry).

Times are microseconds since the first event of the program. An event that takes time has `start` and `end`; one that
happens at a moment has `time`. Every event has the `region` it happened in, if any (the innermost
`SKEPU_TRACE_SCOPE`; regions nest per thread, so an event of a thread that did not open the region, such as
the CPU part of a hybrid call, has none), and most have `label`, `file` and `line` (`file` is empty and `line` is 0
for the host code that is not compiled as C++20, which has no `std::source_location`).

skepu-tool puts a region at the start of the functions of the program that make events (they use skeletons or containers, or call such
functions; not `main`, constructors, constexpr functions, or the functions that a user function calls), so the nesting of the events
follows the calls of the program (`-no-trace-regions` turns it off). Such a region is in the trace only if it has two events or more. One that
has none is not there; the event of one that has one is in the region around it. A region that is in the trace has the regions around it in the
trace too, also if it holds nothing else. Regions that the program marks (`SKEPU_TRACE_SCOPE`, the library calls) are always there.

## Containers

`allocation` and `deallocation` (`object_id`, `label`, `time`, `elements`, `element_size`, `element_type`): a Vector, Matrix or Tensor gets an id when it is constructed and
the label it was given (`skepu::Vector<float> v(n, "v")`); one without a label is `Vector #id` or `Matrix #id` (the id
counts in order of creation, so the name is the same in every run). The id belongs to the data: `swap` and the move
constructor swap ids. A PRNG stream is also allocated (label `[Global PRNG]` for the default stream) and never freed.

`elements` is the number of elements on the host, `element_size` the size of one in bytes, `element_type` the type name as the compiler writes it (`float`,
`skepu::Vec<float, 3>`). The memory held is the product of the first two; the deallocation repeats the allocation's values. The viewer's memory plot adds the bytes at an allocation and
subtracts them at the deallocation. Traces from before these fields get made-up sizes in the viewer, and the plot says it is estimated.

The `allocation` of a container that the program declares as a variable (a statement in a block of the program's file) has `file` and `line`,
the place of the declaration (skepu-tool adds them with the name); the others have the `line` of the SkePU header and no `file`.
The temporaries of SkePU are labelled `Internal (...)`: `[Internal PRNG]` (the substreams that a device is given; an OpenCL Map has none, as its work items compute theirs), `Internal (reduce-temp)`,
`Internal (overlap-wrap)`, `Internal (transpose)`. Scalars (the result of a Reduce) have an id and no allocation.

A container whose life starts when it gets memory in an assignment (an empty one, or one that was moved from), or that wraps
memory it was given (`Vector(ptr, size)`), is allocated there; one that wraps memory ends with a `deallocation` like the others.

`copy` (`source`, `object_id` of the new or assigned container, `label` of it, `elements`, `start`, `end`): the copy constructor and the
assignment of a Vector, Matrix or Tensor (the elements are copied). It reads the source
(which is brought to the host first: a `transfer` inside the interval) and writes the destination. It has no `file` and `line`: the
constructor and the assignment operator have no place for them. A *move* has no event: the id goes with the data, so the call that
reads the moved container reads the id of the container that was moved from. The assignment
of an initializer list is an `external` event (label `assign`) that writes the container; as an operator
it cannot take the place of its call, so the event has none. (`Vector::randomize`, `Matrix::randomize` and `randomizeReal` are removed: the random fills
of `skepu::randomize` are skeleton calls inside regions of their own.)

Not traced: element access through `operator()` and `operator[]`, which is only coherent inside `skepu::external` (traced there) or with
`Vector::elem`; `load`, `save`; SparseMatrix.

## Calls

`skeleton_call`:

| field | meaning |
|---|---|
| `object_id`, `label` | the skeleton instance (its variable name, or what `setLabel` gave it), `file` and `line` where it was defined |
| `pattern` | `Map`, `MapReduce`, `Reduce 1D-Full` (a vector or a matrix to one value), `Reduce 1D-Partial` (rows or columns of a matrix to a vector), `Reduce 2D`, `Scan`, `MapOverlap 1D`, `MapOverlap RowWise`, `MapOverlap ColWise`, `MapOverlap 2D`/`3D`/`4D`, `MapPool 2D`/`3D`/`4D` (an overlap skeleton with a pool), `MapPairs`, `MapPairsReduce` |
| `elements` | the extents of the iteration space, **the same on every backend**: the output of a Map, MapReduce and Scan (a Map over a matrix is its element count, and the stride is taken into account); the input of a Reduce (`size`, or `[rows, cols]` of the matrix as it is read: for columns it is the transpose); the output of a MapOverlap and MapPool of 2 to 4 dimensions; the input of a MapOverlap 1D (RowWise and ColWise: `[rows, cols]`); `[Hsize, Vsize]` of a MapPairs |
| `elwise_inputs`, `proxy_inputs`, `scalar_inputs`, `outputs` | object ids. A call that reduces to a scalar has the ids of the scalars as outputs. A reduction of columns reads the matrix itself (not the transpose that SkePU makes) |
| `prng` | the id of the random stream, if the function draws numbers |
| `backend` | `CPU`, `OpenMP`, `OpenCL`, `Hybrid` |
| `threads` | CPU: 1; OpenMP and Hybrid: the threads of the call |
| `devices` | OpenCL and Hybrid: the devices that the call used |
| `parameters` | what is not the default (below) |
| `counters` | only if the program was run with `SKEPU_TRACE_COUNTERS=1`, and for calls on a host backend (CPU, OpenMP, Hybrid): what the host did during the call (below) |

The `start` and `end` of an OpenCL call are those of its kernels on the devices, from the first start to the last end, from their profiling; the host
does not wait for the call. Its transfers are `transfer` events of their own, timed on the host: they come before the `skeleton_call` in the trace and are
mostly outside its interval. A program that an earlier `skepu-tool` precompiled has the times of the host at the launch. The forwarding of a random
stream is before the call (`prng_forward`). A call on the Hybrid backend has the share of the work that the device did (`elements` is smaller than the
call), and no event for the CPU share.

### Random streams

`prng_forward` (`object_id` of the stream, `label`, `instance`, `substreams`, `steps`, `start`, `end`): what a skeleton whose user function
draws numbers does to its stream before the call starts. It splits what the call draws into substreams (one for a CPU call, one for each
thread or work item otherwise) and moves the stream past their numbers. `instance` is the `object_id` of the skeleton. `steps` is how many numbers the stream
moved, including those of elements that the call does not compute (the mirror mode of a MapOverlap); `substreams` counts those that draw.

A call has one event, also on several devices, before the `skeleton_call` that has the stream in `prng`. The events of a stream are in
order: each forwarding depends on the one before it, and a call on its forwarding. A MapOverlap in mirror mode that computes no element
has the event and no call. A Hybrid call has one for the share of the CPU and one for that of the device. On CUDA the events are inside
the interval of the call, one for each device and stream that it uses. Numbers that the host draws (`prng.get()`) and MPI programs have
no event.

### Definitions of the instances

The header has a section `instances`: where each skeleton instance that made a call, and its user functions, are defined in the source. The key is
the `object_id` of the instance (what its calls have), and it is written with the first call of the instance (an instance that makes no call is
not there; the precompiler gives the lines, see `definition` in the generated struct of a user function):

```json
"instances": { "1000": {
    "label": "dotp",
    "instance": { "file": "/src/a.cpp", "line": 12, "end_line": 13 },
    "user_functions": [ { "name": "mult", "kind": "function", "file": "/src/a.cpp", "line": 4, "end_line": 6 } ] } }
```

`instance` is the declaration of a skeleton variable, or the call of an anonymous skeleton (`"anonymous": true`: the same place as its
calls). `user_functions` are the functions that the skeleton was given, in order (a `MapReduce` has the map and the reduce function): `kind`
is `function` or `lambda`; a lambda has no name, and its lines are the lambda expression (on the line of the instance when it is
written in the declaration). The lines are those of the file as it was given to the precompiler (the same as `file` of a call), and `end_line` is the line of the
end of the declaration or the function. An instance in a library (`skepu-lib`) has its lines in the files of the library. In an MPI program only the first process has the table.
`tests/codegen/tracing_definitions.cpp` checks it.

### Parameters

The parameters of the skeleton that change what a call does, as they were when the call was made. Only what differs from the default is recorded:

| skeleton | key | default |
|---|---|---|
| Map | `strides`: one for each container argument, the outputs first | all 1 |
| MapReduce | `strides` (the inputs); `start_value` (a number) | all 1; 0 |
| Reduce | `mode`: `ColWise` (reduction of columns); `start_value` | RowWise; 0 |
| Scan | `mode`: `Exclusive`; `start_value` | Inclusive; 0 |
| MapOverlap | `overlap` (one for each dimension), `stride`, `edge` (`None`, `Cyclic`, `Pad`), `pad`, `update_mode` | stride 1; Duplicate; Normal |
| MapPool | `pool: true`, `pool_size`, `stride` (always) | |

The windows of a pool overlap when the stride is smaller than the pool size, and an element is then read by `prod(ceil(pool_size / stride))`
outputs; a MapOverlap element by `prod(ceil((2 * overlap + 1) / stride))`. That is what the fusion analysis uses for the cost of
recomputing a Map that is fused into them.

### Counters

With `SKEPU_TRACE_COUNTERS=1` in the environment, a call of the CPU, OpenMP or Hybrid backend has `counters`: the values of the whole process (all its threads) over the interval of the call, so a call that does little else than the work is the one that shows what the work did.

| Key | What it is |
|---|---|
| `cpu_time_us` | CPU time of all threads (`CLOCK_PROCESS_CPUTIME_ID`); `busy_threads` is this over the time of the call, so a thread that waits in a spin loop is busy |
| `minor_faults`, `major_faults`, `voluntary_switches`, `involuntary_switches` | page faults and context switches (`getrusage`) |
| `cycles`, `instructions`, `cache_misses`, `branch_misses`, `ipc` | hardware counters. Linux: `perf_event_open`, an event of each thread, user space only; on a hybrid CPU the cores of each type are counted apart and added; left out if the system does not allow them (`kernel.perf_event_paranoid` of 2 or less is needed). macOS: only `cycles`, `instructions` and `ipc`, of the whole process, from `proc_pid_rusage`; left out where it gives zeros (a virtual machine). Other systems: none |
| `p_core_share`, `ipc_p_core`, `ipc_e_core`, `coverage` | on a hybrid CPU: the part of the time of the threads that was on the performance cores, the IPC on each kind of core (the same work takes more cycles on an efficiency core), and, only if below 1, the part of the time that the events were counting |

`header.counters` says where the values come from (a text for `calls`, `cpu_time_us`, `faults_switches` and `hardware`; the last says why the hardware counters are not there, if they are not). A trace made without the switch has neither. The reads cost some microseconds, so the switch is off by default; they distort calls that short. SkeVU shows the counters in the info pane of a call (the mean over the iterations of a loop).

## Threads

With `SKEPU_TRACE_THREADS=<period in µs>` in the environment (1, or no number, is 200; Linux with `kernel.perf_event_paranoid` of 2 or less, and macOS) the tracer watches each thread of the program from outside, so that the program is not changed. On Linux a software sampling event on each thread (task clock, user space only) fires at a fixed period of the time that the thread is running, and a sample has the time, the thread and the CPU. A thread that sleeps has no samples, and one that spins is running. The samples of a thread on one CPU that follow each other are a **run**:

```json
{"type":"thread_runs","start":1034120,"time":1034120,"thread":[3,5,3],"after":[0,40,200],"duration":[860,300,540],"cpu":[12,4,13]}
```

The runs since the last flush are one `thread_runs` event, as parallel arrays (an event for each run would be more than five times the size): `thread[i]` is the index in `header.threads`, `after[i]` is the start of the run after the start of the one before it in the arrays (the runs are in the order of their starts; the first starts at `start`), `duration[i]` its length, and `cpu[i]` the number of the CPU. All are µs of the time of the other events. The start of a run is one period before its first sample, so a start or an end is as good as the period. A thread that goes on after it moved has a run on the new CPU that starts where the last one ended, and a thread that was not running has a gap. (A trace of an earlier version has an event `thread_run` for each run, `{thread, start, end, cpu}`, which SkeVU also reads.)

| Header | What it is |
|---|---|
| `threads` | `[{index, tid, main}]`, in the order that the threads were first sampled; the thread that watches the others is not one of them |
| `cpus` | `[{cpu, core, package, type}]` for each CPU: which core it is (CPUs of one core are the threads of the hyperthreading), and on a hybrid CPU `type`, `P` (performance) or `E` (efficiency) |
| `thread_sampling` | `period_us`, `method` (what the sampling is), `lost_records` (samples that a full buffer did not have room for), `truncated` if the trace was cut off at 4 million runs, and `available` (a text) if the sampling could not be started |

Each thread has an event and a buffer of its own (the kernel does not map the buffer of an event that the threads inherit); the threads of OpenMP are made when the tracer starts, and a thread that is made later is found within a few milliseconds. Calls shorter than a few periods have no runs that can be told apart. SkeVU shows the runs under the timeline, with a row for each thread (coloured by the kind of core) or for each CPU (coloured by the thread), and a tick where a thread moved to another CPU.

On macOS a thread of the tracer polls `task_threads` and `thread_info` every period instead: a thread is running while its state is running (a thread that is ready but has no CPU counts too), so a run is as good as the period at both ends and one that is shorter may be missed. The system does not say which CPU a thread ran on: `cpu` is -1, `header.cpus` is empty, and SkeVU shows the rows by thread only. `thread_sampling` has `polls`, `late_polls` (a poll that came more than two periods after the one before, because the thread of the tracer was not scheduled), `mean_interval_us` (the time between polls, which is the period unless the threads of the program use every CPU: with 15 threads on 15 CPUs it was 1.5 to 2 times the period, with 12 it was the period) and `mean_poll_us` (what a poll costs). The main thread is the one that was made first.

## Transfers and host access

`transfer` (`object_id`, `label`, `elements`, `direction`: `host-to-device`, `device-to-host` or `device-to-device` (CUDA), `backend`,
`buffer` and `device_index` of the buffer that is written or read, `start`, `end`): the elements that were
copied (a part of a container if a part was needed). `line` is the line in the SkePU header, not in the program. `start` and `end` are those of the
host's call. An OpenCL transfer also has `copy_start` and `copy_end`, when the device copied, from the profiling of the command: the rest of the call
waits, for earlier work of the device or for the call to return.

`element_access` (`object_id` of the value, `source` the container, `index`, `label`, `file`, `line`): `Vector::elem`.

`scalar_value` (`object_id` of the scalar, `value`, `time`): the value of a `skepu::Scalar` when it is made, automatically: the result of a reduction, a
container element that the program read, a norm. It comes before the call that outputs the scalar (the scalar is made before the call is recorded).
`value` is a number for the arithmetic types (integers exactly, a float as the shortest decimal number that reads back as it), and for a floating
point number that is not finite the string `"nan"`, `"inf"` or `"-inf"`; other types have no event. A scalar that is made from one other scalar
with `LogValue::Yes` (`blas::nrm2`: the square root of the sum) has the id of that one, and the later value is the value of the id; the result of an
operator (`sum / n`, a comparison, an operation of two scalars) has the ids of its operands and no event: the ids carry the dependences. SkeVU puts the value on the scalar node of the call's result, so the iterations of a repeated call give a series
that the info pane plots by iteration (one value for each result of a call that has several). In an MPI program the first process records it.
`external` (`label`, `file`, `line`, `start`, `end`, `outputs`, and the containers it reads as `proxy_inputs`): `skepu::external`, the output of a
scalar, and the operations above that write a container. `snapshot` (`data_file`), `region` (`region_depth`) and `virtual_container` (`object_ids`) are as the macros of the same name.

## Device memory and coherency

`device_allocation` and `device_deallocation` (`buffer`, `object_id`, `label`, `backend`: `OpenCL` or `CUDA`, `device_index`, `offset`,
`elements`, `element_size`, `element_type`, `time`): a buffer of device memory. It holds the part of the container `object_id` that starts
at its element `offset`, or is a temporary of a skeleton (no `object_id`). `buffer` numbers the buffers of the run, from 1. The memory
that a device holds at a time is that of the buffers allocated and not yet released. CUDA frees the memory of buffers when a device runs
out; such a buffer can be allocated again with its number.

`device_state` (`buffer`, `object_id`, `label`, `backend`, `device_index`, `state`, `time`): a change of the coherency state of a buffer.

| state | the buffer |
|---|---|
| `invalid` | does not hold the data. Every buffer starts so (there is no event); a buffer returns to it when the host or a host backend writes its container, a CUDA buffer also when another buffer is written |
| `valid` | holds the current data of its part: after a transfer to or from it |
| `modified` | was written by a kernel since: it is newer than the host |

The host copy of a part of a container is out of date while a buffer that covers it is `modified`. A buffer that is released or becomes
`invalid` while `modified` had data that nothing reads: it is overwritten, or the container is gone. The changes that a call makes are
before its `skeleton_call`, which is recorded when it ends.

The header section `devices` has the devices that have buffers: `[{backend, index, name, memory}]`, with `memory` in bytes.

An MPI program has none of these events. `tests/codegen/tracing_skeletons.cpp` checks them.

## Synchronizations

`synchronization` (`backend`, `device_index`, `cause`, `time`, and `object_ids`, `label`, `internal` where they apply): the host resumed at `time`
after it waited for a device, which had then done all the work that it had been given. There is an event only if the device had kernels since the
last one. OpenCL only; the queues are in order, so every blocking copy waits.

| `cause` | the wait | `object_ids` | recorded |
|---|---|---|---|
| `result` | for the result of a call, in host memory | the outputs of the call | after the `skeleton_call`; a single scalar result where the program first reads it, and only if the device has had no kernels since the call |
| `download` | a copy to the host | the container | after the `transfer` |
| `upload` | a copy to a device | the container | before the `transfer`; a copy that does not block: where the host waits for it, and only if the device has had no kernels since |
| `finish` | `clFinish`: `skepu::synchronize()`, or within a skeleton | none | |

`internal` (true) marks a wait within a skeleton, or for a temporary of SkePU.

## Kernel builds (OpenCL)

`kernel_compile` (`object_id` of the skeleton instance, `label` its name, `qualifier` which of its kernels if it has several, `backend`: `OpenCL`,
`device`, `options`, `source_bytes`, `ok`, `error` (the build log, if the build failed), `start`, `end`): the build of an OpenCL kernel for a device.
An instance builds its kernels when it is made, or at its first call (`skepu::setBuildAtFirstLaunch`), once for each device, and only the first instance of a kernel does (the others use it). The
`object_id` is the one of the instance's calls (`skeleton_call`). A kernel of the library (the transpose of a matrix) has no instance: no `object_id`,
and its name in `label`. The interval is from the creation of the program to the creation of the kernel object (on some platforms the program is
compiled there, not in `clBuildProgram`), up to the next build of the instance. A failed build is recorded before the program stops.
A kernel that `skepu::KernelSpecialization` builds belongs to the instance whose call launches it: its `qualifier` is `specialized` and the kernel's name, and
its `options` hold the constants.

SkeVU shows a build as a node (Trace > Include Kernel Builds) with a *setup* edge to the first call of its instance, a row of the timeline, and a bar in it.
A setup edge is not a flow of data: the call needs the kernel.

## MPI programs

A program built with the MPI backend (`skepu-tool -mpi`) writes one file for each process. File names: `skepu_trace.json` for the first
process (rank 0) and `skepu_trace.rank<k>.json` for the others (`%r` in `SKEPU_TRACE_FILE` is the rank). The files are
`{ header, data }`; the header has `mpi` (`rank`, `ranks`, `detail_rank`: 0, `role`: `full` or `lean`, `host`, `pid`) and `clock`: the
clock of the process against that of rank 0, measured at the start and at the end of the program (`start` and `end`, each with
`local_us`, the time of the process when it was measured, `offset_us`, what to add to a time of this process to get that of
rank 0, and `uncertainty_us`, half of the shortest round trip). Times in the files are those of each process.

**Rank 0** has the trace of the program: `allocation`, `deallocation`, `skeleton_call` and `external` as in a single node program, with the ids of the
distributed containers and `elements` for the whole call. A call also has `seq`, the number of the call among the calls of the program
(the same on every process: the processes make the same calls in the same order), and `mpi`: `rank`, `ranks`, `local_elements`,
`work_start` and `work_end` (what the node-level skeleton did on this process), `comm` (the communication that the call made:
`bytes_sent`, `bytes_received`, `time_us`, `collectives`) and `signature` (a hash of the pattern and the label: the processes must agree).
An `external` (a skepu::external call, also what printing a container with `skepu::io::cout` is) with a label and a place has the same `seq` and `mpi` as a call: rank 0 runs the code (its `work_start` and `work_end`), the
others wait for it, and the gather of the containers it reads comes `before` it and the scatter of those it writes `after` it. (A call without a label and
without containers is not recorded, as in a single node program.) `communication` is a collective operation: `comm_seq` (the same on every process), `seq` (the call it is in, 0 for none), `phase` (for a collective in a call: `before` its work, such as the rows that it needs, or `after`, such as the results that go back to their owners), `operation`
(`allgather`, `scatter`, `alltoallv`), `reason` (why the program does it: host access to a distributed container, `skepu::external`, the
rows that a MatRow argument needs, the layout of a call, the halo of an overlap), `object_ids`, `start`, `end`, `bytes_sent` and
`bytes_received` (the payload to and from other processes) and `ranks`.

**The other processes** have lean events only: `rank_call` (`seq`, `pattern`, `signature`, `start`, `end`, `work_start`, `work_end`,
`local_elements`, `comm`) and `rank_communication` (`comm_seq`, `seq`, `phase`, `operation`, `reason`, `start`, `end`, `bytes_sent`,
`bytes_received`), with no ids. Events of the same `seq` or `comm_seq` in the files are the same call or the same collective. The events
of the node-level library (the calls on the parts of the containers, the transfers of the parts) are not recorded.

A merged trace has the number of events of one process plus a constant number of events for each other process and each call:
nothing in it depends on the size of the problem. `tests/mpi/check_trace.py` checks what is said here.

### Merging the files (SkeVU, `script/backend/mpi.js`)

SkeVU merges the files of a program into the trace of rank 0 (its events, with their `idx`) and adds to each call and each collective what
every rank did, on the clock of rank 0 (the time of a rank plus the offset of its header, interpolated between the start and the end of the
program, so that a clock that runs fast or slow is followed):

* `rank_data`: one entry for each rank (`null` if its file is missing). For a call: `rank`, `start`, `end`, `work_start` and `work_end` (`null`
  for a rank that did no work), `local_elements`, `comm`. For a collective: `rank`, `start`, `end`, `bytes_sent`, `bytes_received`.
* `rank_summary`. For a call: `interval` (from the first start to the last end), `arrival_spread_us`, and `duration`, `work`, `comm_time`,
  `comm_bytes`, `local_elements` as `{ min, mean, max, argmax }`, `slowest_rank` and `imbalance` (the longest work divided by the mean over all ranks, where a rank that did no work counts as zero: 1 is balanced, and the number of ranks means that one rank does it all, as it does in an `external` call). For
  a collective: `interval`, `wait_us` (what each rank waited for the last one to arrive), `max_wait_us`, `last_arrival_rank`,
  `end_spread_us` (how far apart the ranks leave it: what is left of the misalignment of the clocks, for the collectives that no rank leaves before all have arrived (`allgather`); an `alltoallv` lets a rank leave early if it gets nothing from a late one, so the merge does not take its spread as a sign of misaligned clocks), and the bytes in total.

In the graph, a container of an MPI program is in two memory spaces: the tiles of the processes, which the elements of a skeleton are read
from, and the gathered copy, which the host (`external`, `element_access`) and a random access argument read. A `gather`, `allgather` or `bcast`
makes the copy and leaves the tiles as they were; a `scatter`, and an `alltoallv` after a call, make the tiles; a write of the container makes the
copy out of date. An exchange before a call (a halo, the rows of a MatRow) only reads.

The merge also says what is wrong with the files: a missing rank, a rank that makes another call or collective than rank 0
(`divergence`: the program does not do the same on all processes), more calls on a rank than on rank 0, and clocks that are not aligned well
(the collectives end more than 20 ms apart; a large allgather can end a few ms apart on a host with exact clocks, as MPI makes it in steps).

## Known limits

* The time of a call that is not on OpenCL is the time of its loop, without the synchronisation with the device before it (a
  `transfer` of its own).
* The host's own reads and writes through `operator[]` and `operator()` outside `skepu::external` do not leave events; a
  dependence through them is not in the trace, except that an OpenCL container they changed is transferred again.
* A call that was fused with `>>` or `||` is one call.
* Sequential programs that are not precompiled have no trace.
