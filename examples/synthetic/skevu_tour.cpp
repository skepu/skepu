// A program for SkeVU: a short run that has what the tool shows. Its blocks are nested trace scopes (regions), and between them it uses the skeletons
// (Map, MapOverlap, Reduce, MapReduce, Scan, MapPairs, MapPairsReduce, a call with scalar output), random numbers, containers read and written by the
// host (element accesses, updates, copies), external accesses, snapshots for the heat maps and iterations that the graph can aggregate.
// The data has no purpose: a trace of the program, recorded for each backend, is the example of the tool.
//
// Usage: skevu_tour size iterations backend
#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>
#include <skepu-lib/util.hpp>

float jitter(skepu::Random<1> random, float amplitude)
{
	return amplitude * (random.getNormalized() - 0.5f);
}

float ramp(skepu::Index1D index, float scale)
{
	return scale * (float)index.i;
}

float smooth(skepu::Region1D<float> r)
{
	return 0.25f * r(-1) + 0.5f * r(0) + 0.25f * r(1);
}

float laplace(skepu::Region2D<float> r)
{
	return 0.25f * (r(-1, 0) + r(1, 0) + r(0, -1) + r(0, 1));
}

float field(skepu::Index2D index, float scale)
{
	return scale * (float)(index.row + index.col);
}

float affinity(float a, float b)
{
	return a * b;
}

float mix(float a, float b, float weight)
{
	return a + weight * b;
}

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "A short run with the features that SkeVU shows");
	const size_t size = args.get<size_t>("size");
	const size_t iterations = args.get<size_t>("iterations");
	args.backend().setAsGlobal();
	args.done();

	auto init_ramp = skepu::Map<0>(ramp);
	auto noise = skepu::Map<0>(jitter);
	auto blend = skepu::Map<2>(mix);
	auto filter = skepu::MapOverlap(smooth);
	filter.setOverlap(1);
	filter.setEdgeMode(skepu::Edge::Duplicate);
	auto sum = skepu::Reduce(skepu::util::add<float>);
	auto dot = skepu::MapReduce(skepu::util::mul<float>, skepu::util::add<float>);
	auto prefix = skepu::Scan(skepu::util::add<float>);
	skepu::PRNG prng;
	noise.setPRNG(prng);

	SKEPU_TRACE_SCOPE("Tour");

	skepu::Vector<float> signal(size, "Signal");
	skepu::Vector<float> work(size, "Work");
	skepu::Vector<float> total(size, "Prefix sums");

	{ SKEPU_TRACE_SCOPE("Setup");
		skepu::Vector<float> samples(size, "Samples");
		skepu::external("Read samples", [&]
		{
			for (size_t i = 0; i < size; ++i)
				samples(i) = 0.01f * (float)i;
		}, skepu::write(samples));
		noise(work, 0.5f);
		blend(signal, samples, work, 1.0f);   // the samples are uploaded to the device
		SKEPU_TRACE_SNAPSHOT(signal);
	}

	{ SKEPU_TRACE_SCOPE("Smoothing");
		for (size_t i = 0; i < iterations; ++i)
		{
			SKEPU_TRACE_SCOPE("Iteration");
			filter(work, signal);
			blend(signal, signal, work, 0.5f);
			SKEPU_TRACE_SNAPSHOT(signal);
		}
	}

	{ SKEPU_TRACE_SCOPE("Statistics");
		skepu::Scalar<float> mean_sum = sum(signal);
		skepu::Scalar<float> energy = dot(signal, signal);
		prefix(total, signal);
		skepu::Scalar<float> first = signal.elem(0);
		skepu::Scalar<float> last = signal.elem(size - 1);
		signal.at(size / 2) = (float)first + (float)last;
		skepu::io::cout << "Sum " << mean_sum << ", energy " << energy << ", first " << first << ", last " << last << "\n";
	}

	{ SKEPU_TRACE_SCOPE("Grid");
		const size_t n = size < 64 ? size : 64;
		skepu::Matrix<float> a(n, n, "Grid A"), b(n, n, "Grid B");
		auto init_field = skepu::Map<0>(field);
		auto relax = skepu::MapOverlap(laplace);
		relax.setOverlap(1, 1);
		relax.setEdgeMode(skepu::Edge::Pad);
		relax.setPad(0.f);
		init_field(a, 0.1f);
		for (size_t i = 0; i < iterations; ++i)
		{
			SKEPU_TRACE_SCOPE("Relaxation");
			relax(b, a);
			relax(a, b);
			SKEPU_TRACE_SNAPSHOT(a);
		}
	}

	{ SKEPU_TRACE_SCOPE("Pairs");
		const size_t n = size < 128 ? size : 128;
		skepu::Vector<float> rows(n, "Rows"), columns(n, "Columns"), row_sums(n, "Row sums");
		skepu::Matrix<float> product(n, n, "Product");
		init_ramp(rows, 0.1f);
		init_ramp(columns, 0.2f);
		auto outer = skepu::MapPairs<1, 1>(affinity);
		auto reduce_pairs = skepu::MapPairsReduce<1, 1>(affinity, skepu::util::add<float>);
		outer(product, rows, columns);
		reduce_pairs(row_sums, rows, columns);
	}

	{ SKEPU_TRACE_SCOPE("Host code");
		skepu::Vector<float> copy = signal;
		skepu::external("Normalize", skepu::read(signal), [&]
		{
			float scale = 1.0f / (1.0f + copy[0]);
			for (size_t i = 0; i < copy.size(); ++i)
				copy[i] *= scale;
		}, skepu::write(copy));
		skepu::io::cout << "Checksum " << copy.at(size / 3) << "\n";
	}

	return 0;
}
