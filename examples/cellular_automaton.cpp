#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>

int main(int argc, char *argv[])
{
	skepu::args::Parser args(argc, argv, "Cellular automaton (Game of Life) on a grid");
	const float dim = args.get<float>("dim");
	const float size = args.get<float>("size");
	const float iters = args.get<float>("iterations");
	const float aliveRatio = args.get<float>("init-alive-ratio");
	args.backend().setAsGlobal();
	args.done();

	auto init_random = skepu::Map<0>([](skepu::Random<1> random, float aliveRatio)
	{
        return random.getNormalized() < aliveRatio ? 1 : 0;
	});

	if (dim == 1)
	{
    	skepu::Matrix<int> updateRules(2, 3, "Rules");
    	updateRules(0, 1) = true;
	
		auto update = skepu::MapOverlap([](skepu::Region1D<int> r, skepu::Mat<int> updateRules)
		{
			float newval = 0;
			for (int i = -r.oi; i <= r.oi; ++i)
				if (i != 0)
					newval += r(i) ? 1 : 0;
			return updateRules(r(0), newval) ? 1 : 0;
		});
		update.setOverlap(1);
		update.setEdgeMode(skepu::Edge::Pad);
		update.setPad(0);
		
		skepu::Vector<int> domainA(size, "A", 0), domainB(size, "B");
		SKEPU_TRACE_VIRTUAL_DATASET("Domain", domainA, domainB);
		
		init_random(domainA, aliveRatio);
		SKEPU_TRACE_SNAPSHOT(domainA);
		
		for (size_t i = 0; i < iters; i += 2)
		{
		    SKEPU_TRACE_SCOPE("Double-iteration");
			update(domainB, domainA, updateRules);
			update(domainA, domainB, updateRules);
			SKEPU_TRACE_SNAPSHOT(domainB);
			SKEPU_TRACE_SNAPSHOT(domainA);
		}
		
		skepu::io::cout << domainA << "\n";
		return 0;
	}
	else if (dim == 2)
	{
    	skepu::Matrix<int> updateRules(2, 9, "Rules");
    	// Each empty cell with three neighbors becomes populated.
    	updateRules(0, 3) = true;
    	// Each populated cell with two or three neighbors survives.
    	updateRules(1, 2) = true;
    	updateRules(1, 3) = true;
	
		auto update = skepu::MapOverlap([](skepu::Region2D<int> r, skepu::Mat<int> updateRules)
		{
			float newval = 0;
			for (int i = -r.oi; i <= r.oi; ++i)
				for (int j = -r.oj; j <= r.oj; ++j)
					if (!(i == 0 && j == 0))
						newval += r(i, j) ? 1 : 0;
			return updateRules(r(0, 0), newval) ? 1 : 0;
		});
		update.setOverlap(1, 1);
		update.setEdgeMode(skepu::Edge::Pad);
		update.setPad(0);
		
		skepu::Matrix<int> domainA(size, size, "A", 0), domainB(size, size, "B");
		SKEPU_TRACE_VIRTUAL_DATASET("Domain", domainA, domainB);
		
		init_random(domainA, aliveRatio);
		SKEPU_TRACE_SNAPSHOT(domainA);
		
		for (size_t i = 0; i < iters; ++i)
		{
			SKEPU_TRACE_SCOPE("Double-iteration");
			update(domainB, domainA, updateRules);
			update(domainA, domainB, updateRules);
			SKEPU_TRACE_SNAPSHOT(domainB);
			SKEPU_TRACE_SNAPSHOT(domainA);
		}
		
		skepu::io::cout << domainA << "\n";
		return 0;
	}
	
}
