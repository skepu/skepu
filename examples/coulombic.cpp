#include <iostream>
#include <cmath>

#include <skepu>
#include <skepu-lib/args.hpp>
#include <skepu-lib/io.hpp>

typedef struct _dim3
{
	size_t x;
	size_t y;
	size_t z;
} dimension3;

struct Atom
{
	float charge;
	float x, y, z;
};

std::ostream &operator<<(std::ostream &o, Atom &a)
{
	o << "Atom: [ x: " << a.x << " y: " << a.y << " z: " << a.z << " charge: " << a.charge << " ]\n";
	return o;
}

float coulombPotential_f(skepu::Index2D index, float energygridItem, const skepu::Vec<Atom> atoms, float gridspacing)
{
	float coory = gridspacing * index.col;
	float coorx = gridspacing * index.row;
	
	float energyvalx1 = 0;
	float energycomp1 = 0;
	size_t numatoms = atoms.size;
	for (size_t atomid = 0; atomid < numatoms; atomid ++)
	{
		float dy = coory - atoms.data[atomid].y;
		float dx = coorx - atoms.data[atomid].x;
		float s = atoms.data[atomid].charge / sqrt(dx*dx + dy*dy);
		
		float y = s - energycomp1;
		float t = energyvalx1 + y;
		energycomp1 = (t - energyvalx1)  - y;
		energyvalx1 = t;
	}
	return energygridItem + energyvalx1;
}

void initatoms(skepu::Vector<Atom> &atombuf)
{
	auto init = skepu::Map<0>([](skepu::Random<4> random)
	{
	    // Random atom: a charge in [-1, 1) and a position in the unit cube.
		Atom a;
		a.charge = random.getNormalized() * 2.0 - 1.0;
		a.x = random.getNormalized();
		a.y = random.getNormalized();
		a.z = random.getNormalized();
		return a;
	});
	init(atombuf);
}

const float gridspacing = 0.1;
const size_t matrixSize = 10;

auto coulombPotential = skepu::Map<1>(coulombPotential_f);

void coulombic(skepu::Matrix<float> &energy_out, skepu::Vector<Atom> &atombuf, skepu::BackendSpec *spec = nullptr)
{
	if (spec) coulombPotential.setBackend(*spec);
		
	skepu::Matrix<float> grid_in(matrixSize, matrixSize);
	coulombPotential(energy_out, grid_in, atombuf, gridspacing);
}

int main(int argc, char* argv[])
{
	skepu::args::Parser args(argc, argv, "Coulombic potential on a grid");
	
	const size_t atomcount = args.get<size_t>("input_size");
	auto spec = args.backend();
	spec.setAsGlobal();
	args.done();
	
	skepu::Vector<Atom> atoms(atomcount);
	skepu::Matrix<float> energy_out(matrixSize, matrixSize);
	
	initatoms(atoms);
	coulombic(energy_out, atoms, &spec);
	skepu::io::cout << "Energy out: " << energy_out << "\n";
	
	return 0;
}
