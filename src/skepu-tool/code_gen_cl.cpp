#include <regex>
#include "code_gen_cl.h"
#include "code_gen.h"

IndexCodeGen indexInitHelper_CL(UserFunction &uf)
{
	IndexCodeGen res;
	res.dim = 0;
	res.sizeParamCount = 0;
	
	if (uf.indexed1D || uf.indexed2D || uf.indexed3D || uf.indexed4D)
	{
		res.hasIndex = true;
		res.mapFuncParam = "skepu_index";
	}
	
	
	if (uf.indexed1D || uf.indexed2D || uf.indexed3D || uf.indexed4D || uf.hasMatRowOrCol)
	{
		res.sizeParams = "size_t skepu_w2, size_t skepu_w3, size_t skepu_w4, ";
		res.sizeArgs = "std::get<1>(skepu_sizes), std::get<2>(skepu_sizes), std::get<3>(skepu_sizes), ";
		res.sizesTupleParam = "std::tuple<size_t, size_t, size_t, size_t> skepu_sizes, ";
		res.sizeParamCount = 3;
	}
	else
	{
		res.templateHeader = "template<typename Ignore>";
		res.sizesTupleParam = "Ignore, ";
	}
	
	if (uf.indexed1D)
	{
		res.dim = 1;
		res.indexInit = "index1_t skepu_index = { .i = skepu_base + skepu_i };";
	}
	else if (uf.indexed2D || uf.hasMatRowOrCol)
	{
		res.dim = 2;
		res.indexInit = "index2_t skepu_index = { .row = (skepu_base + skepu_i) / skepu_w2, .col = (skepu_base + skepu_i) % skepu_w2 };";
	}
	else if (uf.indexed3D)
	{
		res.dim = 3;
		res.indexInit = R"~~~(
			size_t cindex = skepu_base + skepu_i;
			size_t ci = cindex / (skepu_w2 * skepu_w3);
			cindex = cindex % (skepu_w2 * skepu_w3);
			size_t cj = cindex / (skepu_w3);
			cindex = cindex % (skepu_w3);
			index3_t skepu_index = { .i = ci, .j = cj, .k = cindex };
		)~~~";
	}
	else if (uf.indexed4D)
	{
		res.dim = 4;
		res.indexInit = R"~~~(
			size_t cindex = skepu_base + skepu_i;
			
			size_t ci = cindex / (skepu_w2 * skepu_w3 * skepu_w4);
			cindex = cindex % (skepu_w2 * skepu_w3 * skepu_w4);
			
			size_t cj = cindex / (skepu_w3 * skepu_w4);
			cindex = cindex % (skepu_w3 * skepu_w4);
			
			size_t ck = cindex / (skepu_w4);
			cindex = cindex % (skepu_w4);
			
			index4_t skepu_index = { .i = ci, .j = cj, .k = ck, .l = cindex };
		)~~~";
	}
	
	return res;
}




std::string generateOpenCLVectorProxy(UserFunction::RandomAccessParam const& param)
{
  static const std::string OpenCLVectorTemplate = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	size_t size;
} skepu_vec_proxy_{{CONTAINED_TYPE_CL}};
{{TYPE_CL}} skepu_vec_proxy_access_{{CONTAINED_TYPE_CL}}(skepu_vec_proxy_{{CONTAINED_TYPE_CL}} v, size_t i)
{ return v.data[i]; }
)~~~";
	std::string retval = OpenCLVectorTemplate;
	replaceTextInString(retval, "{{TYPE_CL}}", param.typeNameOpenCL());
	replaceTextInString(retval, "{{CONTAINED_TYPE_CL}}", param.innerTypeNameOpenCL());
	return retval;
}

std::string generateOpenCLMatrixProxy(UserFunction::RandomAccessParam const& param)
{
  static const std::string OpenCLMatrixTemplate = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	size_t rows;
	size_t cols;
} skepu_mat_proxy_{{CONTAINED_TYPE_CL}};
{{TYPE_CL}} skepu_mat_proxy_access_{{CONTAINED_TYPE_CL}}(skepu_mat_proxy_{{CONTAINED_TYPE_CL}} m, size_t i, size_t j)
{ return m.data[i * m.cols + j]; }
)~~~";
	std::string retval = OpenCLMatrixTemplate;
	replaceTextInString(retval, "{{TYPE_CL}}", param.typeNameOpenCL());
	replaceTextInString(retval, "{{CONTAINED_TYPE_CL}}", param.innerTypeNameOpenCL());
	return retval;
}

std::string generateOpenCLMatrixRowProxy(UserFunction::RandomAccessParam const& param)
{
  static const std::string OpenCLMatrixRowTemplate = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	size_t cols;
} skepu_matrow_proxy_{{CONTAINED_TYPE_CL}};
static {{TYPE_CL}} skepu_matrow_proxy_access_{{CONTAINED_TYPE_CL}}(skepu_matrow_proxy_{{CONTAINED_TYPE_CL}} mr, size_t i)
{ return mr.data[i]; }
)~~~";
  	std::string retval = OpenCLMatrixRowTemplate;
  	replaceTextInString(retval, "{{TYPE_CL}}", param.typeNameOpenCL());
	replaceTextInString(retval, "{{CONTAINED_TYPE_CL}}", param.innerTypeNameOpenCL());
	return retval;
}

std::string generateOpenCLMatrixColProxy(UserFunction::RandomAccessParam const& param)
{
  static const std::string OpenCLMatrixColTemplate = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	size_t rows;
	size_t cols;
} skepu_matcol_proxy_{{CONTAINED_TYPE_CL}};
static {{TYPE_CL}} skepu_matcol_proxy_access_{{CONTAINED_TYPE_CL}}(skepu_matcol_proxy_{{CONTAINED_TYPE_CL}} mc, size_t i)
{ return mc.data[i * mc.cols]; }
)~~~";
	std::string retval = OpenCLMatrixColTemplate;
	replaceTextInString(retval, "{{TYPE_CL}}", param.typeNameOpenCL());
	replaceTextInString(retval, "{{CONTAINED_TYPE_CL}}", param.innerTypeNameOpenCL());
	return retval;
}
// UNSUPPORTED
/*
std::string generateOpenCLSparseMatrixProxy(UserFunction::RandomAccessParam const& param) 
{
  static const std::string OpenCLSparseMatrixTemplate = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	__global size_t *row_offsets;
	__global size_t *col_indices;
	size_t count;
} skepu_sparse_mat_proxy_{{ESCAPED_TYPE_CL}};
)~~~";
	std::string retval = OpenCLSparseMatrixTemplate;
	replaceTextInString(retval, "{{CONTAINED_TYPE_CL}}", param.innerTypeNameOpenCL());
	return retval;
}*/

std::string generateOpenCLSliceProxy(int rank, UserFunction::RandomAccessParam const& param)
{
	static const std::string OpenCLSlice1DTemplate = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	size_t size;
} skepu_slice1d_proxy_{{CONTAINED_TYPE_CL}};
static {{TYPE_CL}} skepu_slice1d_proxy_access_{{CONTAINED_TYPE_CL}}(skepu_slice1d_proxy_{{CONTAINED_TYPE_CL}} s, size_t i)
{ return s.data[i]; }
)~~~";
	static const std::string OpenCLSlice2DTemplate = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	size_t size_i;
	size_t size_j;
} skepu_slice2d_proxy_{{CONTAINED_TYPE_CL}};
static {{TYPE_CL}} skepu_slice2d_proxy_access_{{CONTAINED_TYPE_CL}}(skepu_slice2d_proxy_{{CONTAINED_TYPE_CL}} s, size_t i, size_t j)
{ return s.data[i * s.size_j + j]; }
)~~~";
	static const std::string OpenCLSlice3DTemplate = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	size_t size_i;
	size_t size_j;
	size_t size_k;
} skepu_slice3d_proxy_{{CONTAINED_TYPE_CL}};
static {{TYPE_CL}} skepu_slice3d_proxy_access_{{CONTAINED_TYPE_CL}}(skepu_slice3d_proxy_{{CONTAINED_TYPE_CL}} s, size_t i, size_t j, size_t k)
{ return s.data[(i * s.size_j + j) * s.size_k + k]; }
)~~~";
	std::string retval = rank == 1 ? OpenCLSlice1DTemplate : rank == 2 ? OpenCLSlice2DTemplate : OpenCLSlice3DTemplate;
	replaceTextInString(retval, "{{TYPE_CL}}", param.typeNameOpenCL());
	replaceTextInString(retval, "{{CONTAINED_TYPE_CL}}", param.innerTypeNameOpenCL());
	return retval;
}

std::string generateOpenCLTensor3Proxy(UserFunction::RandomAccessParam const& param)
{
  static const std::string OpenCLTensor3Template = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	size_t size_i;
	size_t size_j;
	size_t size_k;
} skepu_ten3_proxy_{{CONTAINED_TYPE_CL}};
static {{TYPE_CL}} skepu_ten3_proxy_access_{{CONTAINED_TYPE_CL}}(skepu_ten3_proxy_{{CONTAINED_TYPE_CL}} t, size_t i, size_t j, size_t k)
{ return t.data[i * t.size_j * t.size_k + j * t.size_k + k]; }
)~~~";
	std::string retval = OpenCLTensor3Template;
	replaceTextInString(retval, "{{TYPE_CL}}", param.typeNameOpenCL());
	replaceTextInString(retval, "{{CONTAINED_TYPE_CL}}", param.innerTypeNameOpenCL());
	return retval;
}

std::string generateOpenCLTensor4Proxy(UserFunction::RandomAccessParam const& param)
{
  static const std::string OpenCLTensor4Template = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	size_t size_i;
	size_t size_j;
	size_t size_k;
	size_t size_l;
} skepu_ten4_proxy_{{CONTAINED_TYPE_CL}};
static {{TYPE_CL}} skepu_ten4_proxy_access_{{CONTAINED_TYPE_CL}}(skepu_ten4_proxy_{{CONTAINED_TYPE_CL}} t, size_t i, size_t j, size_t k, size_t l)
{ return t.data[i * t.size_j * t.size_k * t.size_l + j * t.size_k * t.size_l + k * t.size_l + l]; }
)~~~";
	std::string retval = OpenCLTensor4Template;
	replaceTextInString(retval, "{{TYPE_CL}}", param.typeNameOpenCL());
	replaceTextInString(retval, "{{CONTAINED_TYPE_CL}}", param.innerTypeNameOpenCL());
	return retval;
}




std::string generateOpenCLRegion(size_t dim, UserFunction::RegionParam const& param)
{
static const std::string OpenCLRegion1DTemplate = R"~~~(
typedef struct {
	__local {{TYPE_CL}} *data;
	int oi;
	size_t stride;
} skepu_region1d_{{CONTAINED_TYPE_CL}};

static {{TYPE_CL}} skepu_region_access_1d_{{CONTAINED_TYPE_CL}}(skepu_region1d_{{CONTAINED_TYPE_CL}} r, int i)
{ return r.data[i * r.stride]; }
)~~~";

static const std::string OpenCLRegion2DTemplate = R"~~~(
typedef struct {
	__local {{TYPE_CL}} *data;
	int oi, oj;
	size_t stride;
} skepu_region2d_{{CONTAINED_TYPE_CL}};

static {{TYPE_CL}} skepu_region_access_2d_{{CONTAINED_TYPE_CL}}(skepu_region2d_{{CONTAINED_TYPE_CL}} r, int i, int j)
{ return r.data[i * r.stride + j]; }
)~~~";

static const std::string OpenCLRegion3DTemplate = R"~~~(
typedef struct {
	__local {{TYPE_CL}} *data;
	int oi, oj, ok;
	size_t stride1, stride2;
} skepu_region3d_{{CONTAINED_TYPE_CL}};

static {{TYPE_CL}} skepu_region_access_3d_{{CONTAINED_TYPE_CL}}(skepu_region3d_{{CONTAINED_TYPE_CL}} r, int i, int j, int k)
{ return r.data[i * r.stride1 * r.stride2 + j * r.stride2 + k]; }
)~~~";

static const std::string OpenCLRegion4DTemplate = R"~~~(
typedef struct {
	__local {{TYPE_CL}} *data;
	int oi, oj, ok, ol;
	size_t stride1, stride2, stride3;
} skepu_region4d_{{CONTAINED_TYPE_CL}};

static {{TYPE_CL}} skepu_region_access_4d_{{CONTAINED_TYPE_CL}}(skepu_region4d_{{CONTAINED_TYPE_CL}} r, int i, int j, int k, int l)
{ return r.data[i * r.stride1 * r.stride2 * r.stride3 + j * r.stride2 * r.stride3 + k * r.stride3 + l]; }
)~~~";


static const std::string OpenCLPool1DTemplate = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	int si;
	size_t stride;
} skepu_pool1d_{{CONTAINED_TYPE_CL}};

static {{TYPE_CL}} skepu_pool_access_1d_{{CONTAINED_TYPE_CL}}(skepu_pool1d_{{CONTAINED_TYPE_CL}} r, int i)
{ return r.data[i * r.stride]; }
)~~~";

static const std::string OpenCLPool2DTemplate = R"~~~(
typedef struct {
	__local {{TYPE_CL}} *data;
	int si, sj;
	size_t stride;
} skepu_pool2d_{{CONTAINED_TYPE_CL}};

static {{TYPE_CL}} skepu_pool_access_2d_{{CONTAINED_TYPE_CL}}(skepu_pool2d_{{CONTAINED_TYPE_CL}} r, int i, int j)
{ return r.data[i * r.stride + j]; }
)~~~";

static const std::string OpenCLPool2DTemplateGlobal = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	int si, sj;
	size_t stride;
} skepu_pool2d_{{CONTAINED_TYPE_CL}}_global;

static {{TYPE_CL}} skepu_pool_access_2d_{{CONTAINED_TYPE_CL}}_global(skepu_pool2d_{{CONTAINED_TYPE_CL}}_global r, int i, int j)
{ return r.data[i * r.stride + j]; }
)~~~";

static const std::string OpenCLPool3DTemplate = R"~~~(
typedef struct {
	__local {{TYPE_CL}} *data;
	int si, sj, sk;
	size_t stride1, stride2;
} skepu_pool3d_{{CONTAINED_TYPE_CL}};

static {{TYPE_CL}} skepu_pool_access_3d_{{CONTAINED_TYPE_CL}}(skepu_pool3d_{{CONTAINED_TYPE_CL}} r, int i, int j, int k)
{ return r.data[i * r.stride1 * r.stride2 + j * r.stride2 + k]; }
)~~~";

static const std::string OpenCLPool3DTemplateGlobal = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	int si, sj, sk;
	size_t stride1, stride2;
} skepu_pool3d_{{CONTAINED_TYPE_CL}}_global;

static {{TYPE_CL}} skepu_pool_access_3d_{{CONTAINED_TYPE_CL}}_global(skepu_pool3d_{{CONTAINED_TYPE_CL}}_global r, int i, int j, int k)
{ return r.data[i * r.stride1 * r.stride2 + j * r.stride2 + k]; }
)~~~";

static const std::string OpenCLPool4DTemplate = R"~~~(
typedef struct {
	__local {{TYPE_CL}} *data;
	int si, sj, sk, sl;
	size_t stride1, stride2, stride3;
} skepu_pool4d_{{CONTAINED_TYPE_CL}};

static {{TYPE_CL}} skepu_pool_access_4d_{{CONTAINED_TYPE_CL}}(skepu_pool4d_{{CONTAINED_TYPE_CL}} r, int i, int j, int k, int l)
{ return r.data[i * r.stride1 * r.stride2 * r.stride3 + j * r.stride2 * r.stride3 + k * r.stride3 + l]; }
)~~~";

static const std::string OpenCLPool4DTemplateGlobal = R"~~~(
typedef struct {
	__global {{TYPE_CL}} *data;
	int si, sj, sk, sl;
	size_t stride1, stride2, stride3;
} skepu_pool4d_{{CONTAINED_TYPE_CL}}_global;

static {{TYPE_CL}} skepu_pool_access_4d_{{CONTAINED_TYPE_CL}}_global(skepu_pool4d_{{CONTAINED_TYPE_CL}}_global r, int i, int j, int k, int l)
{ return r.data[i * r.stride1 * r.stride2 * r.stride3 + j * r.stride2 * r.stride3 + k * r.stride3 + l]; }
)~~~";
	
	std::string retval;
	if (!param.isPool)
	{
		switch (dim)
		{
		case 1: retval = OpenCLRegion1DTemplate; break;
		case 2: retval = OpenCLRegion2DTemplate; break;
		case 3: retval = OpenCLRegion3DTemplate; break;
		case 4: retval = OpenCLRegion4DTemplate; break;
		};
	}
	else
	{
		switch (dim)
		{
		case 1: retval = OpenCLPool1DTemplate; break;
		case 2: retval = OpenCLPool2DTemplate + "\n" + OpenCLPool2DTemplateGlobal; break;
		case 3: retval = OpenCLPool3DTemplate + "\n" + OpenCLPool3DTemplateGlobal; break;
		case 4: retval = OpenCLPool4DTemplate + "\n" + OpenCLPool4DTemplateGlobal; break;
		};
	}
	replaceTextInString(retval, "{{TYPE_CL}}", param.typeNameOpenCL());
	replaceTextInString(retval, "{{CONTAINED_TYPE_CL}}", param.innerTypeNameOpenCL());
	return retval;
}



static const std::string OpenCLComplexTemplate = R"~~~(
typedef struct {
	{{REAL}} re;
	{{REAL}} im;
} skepu_complex_{{REAL}};

{{REAL}} complex_{{REAL}}_real(skepu_complex_{{REAL}} z)
{
	return z.re;
}

{{REAL}} complex_{{REAL}}_imag(skepu_complex_{{REAL}} z)
{
	return z.im;
}

// ADD

skepu_complex_{{REAL}} complex_{{REAL}}_add(skepu_complex_{{REAL}} lhs, skepu_complex_{{REAL}} rhs)
{
	skepu_complex_{{REAL}} res = { .re = lhs.re + rhs.re, .im = lhs.im + rhs.im };
	return res;
}

skepu_complex_{{REAL}} complex_{{REAL}}_addr(skepu_complex_{{REAL}} lhs, {{REAL}} rhs)
{
	skepu_complex_{{REAL}} res = { .re = lhs.re + rhs, .im = lhs.im };
	return res;
}

skepu_complex_{{REAL}} complex_{{REAL}}_addr2({{REAL}} lhs, skepu_complex_{{REAL}} rhs)
{
	skepu_complex_{{REAL}} res = { .re = rhs.re + lhs, .im = rhs.im };
	return res;
}

// SUB

skepu_complex_{{REAL}} complex_{{REAL}}_sub(skepu_complex_{{REAL}} lhs, skepu_complex_{{REAL}} rhs)
{
	skepu_complex_{{REAL}} res = { .re = lhs.re - lhs.re, .im = lhs.im - rhs.im };
	return res;
}

skepu_complex_{{REAL}} complex_{{REAL}}_subr(skepu_complex_{{REAL}} lhs, {{REAL}} rhs)
{
	skepu_complex_{{REAL}} res = { .re = lhs.re - rhs, .im = lhs.im };
	return res;
}

skepu_complex_{{REAL}} complex_{{REAL}}_subr2({{REAL}} lhs, skepu_complex_{{REAL}} rhs)
{
	skepu_complex_{{REAL}} res = { .re = lhs - rhs.re, .im = -rhs.im };
	return res;
}

// MUL





)~~~";

std::string generateOpenCLComplex()
{
	std::string res_float = OpenCLComplexTemplate;
	replaceTextInString(res_float, "{{REAL}}", "float");
	
	std::string res_double = OpenCLComplexTemplate;
	replaceTextInString(res_double, "{{REAL}}", "double");
	
	return res_float + res_double;
}




// The table of the jumps for the 48 bits of the state. One number is the step of RandomImpl (skepu3/impl/random.hpp): SKEPU_RND_BASE and SKEPU_RND_INC
static std::string openCLRandomJumps()
{
	const uint64_t mask = (1ULL << 48) - 1;
	uint64_t step_a = 0x5deece66d, step_c = 11; // one number, then 16 times more for each row
	std::stringstream table;
	table << std::hex;
	for (int row = 0; row < 12; ++row)
	{
		uint64_t a = 1, c = 0;
		for (int digit = 0; digit < 16; ++digit)
		{
			table << "\t(ulong2)(0x" << a << "UL, 0x" << c << "UL),\n";
			c = (step_a * c + step_c) & mask;
			a = (step_a * a) & mask;
		}
		step_a = a;
		step_c = c;
	}
	return table.str();
}

// The normalized random numbers are float unless the user function needs double precision:
// Apple's OpenCL front end defines cl_khr_fp64, but Metal cannot create pipelines for kernels that
// use double, so the type cannot be selected with #ifdef cl_khr_fp64 in the kernel.
std::string generateOpenCLRandom(bool doublePrecision, bool statesInKernel)
{
static const std::string OpenCLRandomTemplate = R"~~~(
#define RND_STATE_T ulong
#define RND_NORMALIZED_T @RND_NORMALIZED_TYPE@
	
#define SKEPU_RND_MOD ((1LL << 48)-1)
#define SKEPU_RND_EXP 1
#define SKEPU_RND_BASE 0x5deece66d
#define SKEPU_RND_INC 11
#define SKEPU_RND_NORMAL_DIV 2147483648.0f // 1LL << 31 as an exact float literal: Apple's OpenCL compiler crashes on the shift expression and cannot create a pipeline from an integer literal here

typedef struct {
	RND_STATE_T m_state;
} skepu_random;

#define SKEPU_RANDOM_SPACE @RND_SPACE@

RND_STATE_T skepu_random_get(SKEPU_RANDOM_SPACE skepu_random *prng)
{
	for (size_t i = 0; i < SKEPU_RND_EXP; ++i)
		prng->m_state = (prng->m_state * SKEPU_RND_BASE + SKEPU_RND_INC) & SKEPU_RND_MOD;
	return prng->m_state >> 17;
}

// The stream by value is private, not global
RND_STATE_T skepu_random_get_value(skepu_random *prng)
{
	for (size_t i = 0; i < SKEPU_RND_EXP; ++i)
		prng->m_state = (prng->m_state * SKEPU_RND_BASE + SKEPU_RND_INC) & SKEPU_RND_MOD;
	return prng->m_state >> 17;
}

RND_NORMALIZED_T skepu_random_get_normalized_value(skepu_random *prng)
{
	RND_NORMALIZED_T r = (RND_NORMALIZED_T)skepu_random_get_value(prng);
	r = r / SKEPU_RND_NORMAL_DIV;
	return r;
}

// A copy of the stream of the work item for an element, which the stream moves on from by its N draws
skepu_random skepu_random_next(SKEPU_RANDOM_SPACE skepu_random *prng, size_t draws)
{
	skepu_random element;
	element.m_state = prng->m_state;
	for (size_t i = 0; i < draws * SKEPU_RND_EXP; ++i)
		prng->m_state = (prng->m_state * SKEPU_RND_BASE + SKEPU_RND_INC) & SKEPU_RND_MOD;
	return element;
}

RND_NORMALIZED_T skepu_random_get_normalized(SKEPU_RANDOM_SPACE skepu_random *prng)
{
	// Two statements: Apple's OpenCL compiler fails to create a pipeline for
	// 'return (float)ulong_expression / constant;' in a helper function
	RND_NORMALIZED_T r = (RND_NORMALIZED_T)skepu_random_get(prng);
	r = r / SKEPU_RND_NORMAL_DIV;
	return r;
}
)~~~";

// skepu::RandomSplitCL: the substream of work item i starts i * per + min(i, rest) * extra numbers after `state` (`counting`: the state of a
// stream in the debug mode, which counts its numbers). The numbers are skipped with a table: a digit of their count, in base 16, at a time
static const std::string OpenCLRandomSplit = R"~~~(
typedef struct {
	ulong state, per, rest, extra, counting;
} skepu_random_split;

// entry d of row r: the map of the state (x * state + y, modulo 2^48) for d * 16^r numbers
__constant ulong2 skepu_random_jumps[] = {
@RND_JUMPS@};

skepu_random skepu_random_of(skepu_random_split split, ulong item)
{
	ulong state = split.state;
	ulong steps = item * split.per + min(item, split.rest) * split.extra;
	if (split.counting)
		state += steps;
	else
		for (size_t row = 0; steps > 0; steps >>= 4, row += 16)
		{
			const ulong2 jump = skepu_random_jumps[row + (steps & 15)];
			state = jump.x * state + jump.y;
		}
	skepu_random random = { state & SKEPU_RND_MOD };
	return random;
}
)~~~";


	std::string source = OpenCLRandomTemplate;
	source.replace(source.find("@RND_NORMALIZED_TYPE@"), std::string("@RND_NORMALIZED_TYPE@").size(), doublePrecision ? "double" : "float");
	source.replace(source.find("@RND_SPACE@"), std::string("@RND_SPACE@").size(), statesInKernel ? "__private" : "__global");
	if (statesInKernel)
	{
		source += OpenCLRandomSplit;
		source.replace(source.find("@RND_JUMPS@"), std::string("@RND_JUMPS@").size(), openCLRandomJumps());
	}
	return source;
}


void handleRandomParam_CL(
	UserFunction &func,
	std::stringstream& sourceStream,
	std::stringstream& SSMapFuncArgs,
	std::stringstream& SSHostKernelParamList,
	std::stringstream& SSKernelParamList,
	std::stringstream& SSKernelArgs,
	bool &first,
	std::string *kernelInit
)
{
	if (UserFunction::RandomParam *param = func.randomParam)
	{
		sourceStream << generateOpenCLRandom(func.requiresDoublePrecision, kernelInit != nullptr);
		if (!first) { SSMapFuncArgs << ", "; }
		first = false;
		if (kernelInit)
		{
			*kernelInit = "skepu_random skepu_item_random = skepu_random_of(skepu_split, skepu_global_prng_id);";
			if (param->isReferenceType) // [deprecated-random-reference]
				SSMapFuncArgs << "&skepu_item_random";
			else
				SSMapFuncArgs << "skepu_random_next(&skepu_item_random, " << param->randomCount << ")";
			SSKernelArgs << "skepu_split, ";
			SSKernelParamList << "skepu_random_split skepu_split, ";
			SSHostKernelParamList << "skepu::RandomSplitCL const &skepu_split, ";
			return;
		}
		if (param->isReferenceType) // [deprecated-random-reference]
			SSMapFuncArgs << "&" << param->name << "[skepu_global_prng_id]";
		else
			SSMapFuncArgs << "skepu_random_next(&" << param->name << "[skepu_global_prng_id], " << param->randomCount << ")";
		SSKernelArgs << "user_" << param->name << "->getDeviceDataPointer(), ";
		SSKernelParamList << "__global skepu_random* " << param->name << ", ";
		SSHostKernelParamList << "skepu::backend::DeviceMemPointer_CL<skepu::RandomForCL> * user_" << param->name << ", ";
	}
	else
	{
		SSHostKernelParamList << "skepu::PRNG::Placeholder,";
	}
}



void proxyCodeGenHelper_CL(std::map<ContainerType, std::unordered_set<UserFunction::RandomAccessParam const*>> containerProxyTypes, std::stringstream &sourceStream)
{
	std::set<std::string> handledTypes;
	for (auto *type : containerProxyTypes[ContainerType::Vector])
	{
		if (std::find(handledTypes.begin(), handledTypes.end(), type->innerTypeNameOpenCL()) == handledTypes.end())
		{
			sourceStream << generateOpenCLVectorProxy(*type);
			handledTypes.insert(type->innerTypeNameOpenCL());
		}
	}

	handledTypes.clear();
	for (auto *type : containerProxyTypes[ContainerType::Matrix])
	{
		if (std::find(handledTypes.begin(), handledTypes.end(), type->innerTypeNameOpenCL()) == handledTypes.end())
		{
			sourceStream << generateOpenCLMatrixProxy(*type);
			handledTypes.insert(type->innerTypeNameOpenCL());
		}
	}
	
	/*handledTypes.clear();
	for (auto *type : containerProxyTypes[ContainerType::SparseMatrix])
	{
		if (std::find(handledTypes.begin(), handledTypes.end(), type->innerTypeNameOpenCL()) == handledTypes.end())
		{
			sourceStream << generateOpenCLSparseMatrixProxy(*type);
			handledTypes.insert(type->innerTypeNameOpenCL());
		}
	}*/
	
	handledTypes.clear();
	for (auto *type : containerProxyTypes[ContainerType::MatRow])
	{
		if (std::find(handledTypes.begin(), handledTypes.end(), type->innerTypeNameOpenCL()) == handledTypes.end())
		{
			sourceStream << generateOpenCLMatrixRowProxy(*type);
			handledTypes.insert(type->innerTypeNameOpenCL());
		}
	}
	
	handledTypes.clear();	
	for (auto *type : containerProxyTypes[ContainerType::MatCol])
	{
		if (std::find(handledTypes.begin(), handledTypes.end(), type->innerTypeNameOpenCL()) == handledTypes.end())
		{
			sourceStream << generateOpenCLMatrixColProxy(*type);
			handledTypes.insert(type->innerTypeNameOpenCL());
		}
	}
	
	for (auto kind : {ContainerType::Slice1D, ContainerType::Slice2D, ContainerType::Slice3D})
	{
		handledTypes.clear();
		const int rank = kind == ContainerType::Slice1D ? 1 : kind == ContainerType::Slice2D ? 2 : 3;
		for (auto *type : containerProxyTypes[kind])
			if (std::find(handledTypes.begin(), handledTypes.end(), type->innerTypeNameOpenCL()) == handledTypes.end())
			{
				sourceStream << generateOpenCLSliceProxy(rank, *type);
				handledTypes.insert(type->innerTypeNameOpenCL());
			}
	}

	handledTypes.clear();
	for (auto *type : containerProxyTypes[ContainerType::Tensor3])
	{
		if (std::find(handledTypes.begin(), handledTypes.end(), type->innerTypeNameOpenCL()) == handledTypes.end())
		{
			sourceStream << generateOpenCLTensor3Proxy(*type);
			handledTypes.insert(type->innerTypeNameOpenCL());
		}
	}
	
	handledTypes.clear();
	for (auto *type : containerProxyTypes[ContainerType::Tensor4])
	{
		if (std::find(handledTypes.begin(), handledTypes.end(), type->innerTypeNameOpenCL()) == handledTypes.end())
		{
			sourceStream << generateOpenCLTensor4Proxy(*type);
			handledTypes.insert(type->innerTypeNameOpenCL());
		}
	}
}




RandomAccessAndScalarsResult handleRandomAccessAndUniforms_CL(
	UserFunction &func,
	std::stringstream& SSMapFuncArgs,
	std::stringstream& SSHostKernelParamList,
	std::stringstream& SSKernelParamList,
	std::stringstream& SSKernelArgs,
	bool &first,
	SliceChoice slices,
	std::string const &rowNumber,
	std::string const &colNumber
)
{
	RandomAccessAndScalarsResult res;
	std::stringstream SSProxyInitializer, SSProxyInitializerInner;
	
	// Random-access data
	for (UserFunction::RandomAccessParam& param : func.anyContainerParams)
	{
		std::string name = "skepu_container_" + param.name;
		if (!first) { SSMapFuncArgs << ", "; }
		SSHostKernelParamList << param.TypeNameHost() << " skepu_container_" << param.name << ", ";
		res.containerProxyTypes[param.containerType].insert(&param);
		switch (param.containerType)
		{
			case ContainerType::Vector:
				SSKernelParamList << "__global " << param.typeNameOpenCL() << " *" << name << ", size_t skepu_size_" << param.name << ", ";
				SSKernelArgs << "std::get<1>(" << name << ")->getDeviceDataPointer(), std::get<0>(" << name << ")->size(), ";
				SSProxyInitializer << param.TypeNameOpenCL() << " " << param.name << " = { .data = " << name << ", .size = skepu_size_" << param.name << " };\n";
				break;
			
			case ContainerType::Matrix:
				SSKernelParamList << "__global " << param.typeNameOpenCL() << " *" << name << ", size_t skepu_rows_" << param.name << ", size_t skepu_cols_" << param.name << ", ";
				SSKernelArgs << "std::get<1>(" << name << ")->getDeviceDataPointer(), std::get<0>(" << name << ")->total_rows(), std::get<0>(" << name << ")->total_cols(), ";
				SSProxyInitializer << param.TypeNameOpenCL() << " " << param.name << " = { .data = " << name
					<< ", .rows = skepu_rows_" << param.name << ", .cols = skepu_cols_" << param.name << " };\n";
				break;
			
			case ContainerType::MatRow:
				// (the row of an element: skepu_base is the number of the first element that this kernel launch has, which
				// is not 0 for a part of the elements, for example on the second device, or for a distributed container)
				// (and the matrix may be a part of a distributed one, which has an index origin: the number of its first row)
				SSKernelParamList << "__global " << param.typeNameOpenCL() << " *" << name << ", size_t skepu_cols_" << param.name << ", size_t skepu_row_origin_" << param.name << ", ";
				SSKernelArgs << "std::get<1>(" << name << ")->getDeviceDataPointer(), std::get<0>(" << name << ")->total_cols(), std::get<0>(" << name << ")->indexOrigin(), ";
				SSProxyInitializerInner << param.TypeNameOpenCL() << " " << param.name << " = { .data = (" << name << " + ((" << (rowNumber.empty() ? "(skepu_base + skepu_i) / skepu_w2" : rowNumber) << ") - skepu_row_origin_" << param.name << ") * skepu_cols_" << param.name << "), .cols = skepu_cols_" << param.name << " };\n";
				break;
			
			case ContainerType::MatCol:
				// The column is the output index modulo the number of columns of the matrix (the
				// output width has to be the same): skepu_w2 is 1 when the output is a vector.
				SSKernelParamList << "__global " << param.typeNameOpenCL() << " *" << name << ", size_t skepu_rows_" << param.name << ", size_t skepu_cols_" << param.name << ", ";
				SSKernelArgs << "std::get<1>(" << name << ")->getDeviceDataPointer(), std::get<0>(" << name << ")->total_rows(), std::get<0>(" << name << ")->total_cols(), ";
				SSProxyInitializerInner << param.TypeNameOpenCL() << " " << param.name << " = { .data = (" << name << " + (" << (colNumber.empty() ? "(skepu_base + skepu_i) % skepu_cols_" + param.name : colNumber) << ")), .rows = skepu_rows_" << param.name << ", .cols = skepu_cols_" << param.name << " };\n";
				break;
			
			case ContainerType::Slice1D:
			case ContainerType::Slice2D:
			case ContainerType::Slice3D:
			{
				const int rank = sliceRank(param.containerType);
				static const char *fieldNames1[1] = {"size"};
				static const char *fieldNames[3] = {"size_i", "size_j", "size_k"};
				auto field = [&](const std::string &name) { return "skepu_" + name + "_" + param.name; };
				SSKernelParamList << "__global " << param.typeNameOpenCL() << " *" << name;
				SSKernelArgs << "std::get<1>(" << name << ")->getDeviceDataPointer(), ";
				std::string fields;
				std::vector<std::string> shape;
				for (int d = 0; d < rank; ++d)
				{
					shape.push_back("d" + std::to_string(d));
					fields += std::string(", .") + (rank == 1 ? fieldNames1[0] : fieldNames[d]) + " = " + field(shape.back());
				}
				for (const char *selection : {"org", "div", "nl", "e1", "e2"})
					shape.push_back(selection);
				for (const std::string &member : shape)
				{
					SSKernelParamList << ", size_t " << field(member);
					SSKernelArgs << "std::get<0>(" << name << ")." << member << ", ";
				}
				SSKernelParamList << ", ";
				const std::string number = slices == SliceChoice::LocalNumber ? "skepu_i" : "(skepu_base + skepu_i)";
				const SliceSelection slice = selectSlice(func, param, slices, number, field);
				SSProxyInitializerInner << slice.declaration;
				SSProxyInitializerInner << param.TypeNameOpenCL() << " " << param.name << " = { .data = " << name << " + " << slice.offset << fields << " };\n";
				break;
			}

			case ContainerType::Tensor3:
				SSKernelParamList << "__global " << param.typeNameOpenCL() << " *" << name << ", "
					<< "size_t skepu_size_i_" << param.name << ", size_t skepu_size_j_" << param.name << ", size_t skepu_size_k_" << param.name << ", ";
				SSKernelArgs << "std::get<1>(" << name << ")->getDeviceDataPointer(), "
					<< "std::get<0>(" << name << ")->size_i(), std::get<0>(" << name << ")->size_j(), std::get<0>(" << name << ")->size_k(), ";
				SSProxyInitializer << param.TypeNameOpenCL() << " " << param.name << " = { .data = " << name
					<< ", .size_i = skepu_size_i_" << param.name << ", .size_j = skepu_size_j_" << param.name << ", .size_k = skepu_size_k_" << param.name << " };\n";
				break;
			
			case ContainerType::Tensor4:
				SSKernelParamList << "__global " << param.typeNameOpenCL() << " *" << name << ", "
					<< "size_t skepu_size_i_" << param.name << ", size_t skepu_size_j_" << param.name << ", size_t skepu_size_k_" << param.name << ", size_t skepu_size_l_" << param.name << ", ";
				SSKernelArgs << "std::get<1>(" << name << ")->getDeviceDataPointer(), "
					<< "std::get<0>(" << name << ")->size_i(), std::get<0>(" << name << ")->size_j(), std::get<0>(" << name << ")->size_k(), std::get<0>(" << name << ")->size_l(), ";
				SSProxyInitializer << param.TypeNameOpenCL() << " " << param.name << " = { .data = " << name
					<< ", .size_i = skepu_size_i_" << param.name << ", .size_j = skepu_size_j_" << param.name << ", .size_k = skepu_size_k_" << param.name << ", .size_l = skepu_size_l_" << param.name << " };\n";
				break;
			
			case ContainerType::SparseMatrix:
				SSKernelParamList
					<< "__global " << param.typeNameOpenCL() << " *" << name << ", "
					<< "__global size_t *" << param.name << "_row_pointers, "
					<< "__global size_t *" << param.name << "_col_indices, "
					<< "size_t skepu_size_" << param.name << ", ";

				SSKernelArgs
					<< "std::get<1>(" << name << ")->getDeviceDataPointer(), "
					<< "std::get<2>(" << name << ")->getDeviceDataPointer(), "
					<< "std::get<3>(" << name << ")->getDeviceDataPointer(), "
					<< "std::get<0>(" << name << ")->total_nnz(), ";

				SSProxyInitializer << param.TypeNameOpenCL() << " " << param.name << " = { "
					<< ".data = " << name << ", "
					<< ".row_offsets = " << param.name << "_row_pointers, "
					<< ".col_indices = " << param.name << "_col_indices, "
					<< ".count = skepu_size_" << param.name << " };\n";
				break;
			default:
				break;
		}
		SSMapFuncArgs << param.name;
		first = false;
	}

	// Scalar input data
	for (UserFunction::Param& param : func.anyScalarParams)
	{
		if (!first) { SSMapFuncArgs << ", "; }
		SSKernelParamList << param.typeNameOpenCL() << " " << param.name << ", ";
		SSHostKernelParamList << param.resolvedTypeName << " " << param.name << ", ";
		SSKernelArgs << param.name << ", ";
		SSMapFuncArgs << param.name;
		first = false;
	}
	
	res.proxyInitializer = SSProxyInitializer.str();
	res.proxyInitializerInner = SSProxyInitializerInner.str();
	return res;
}

const std::string KernelPredefinedTypes_CL = R"~~~(
#define SKEPU_USING_BACKEND_CL 1

// No fused multiply-add: some OpenCL compilers (NVIDIA) contract a * b + c by default, which gives other results than the host
#pragma OPENCL FP_CONTRACT OFF

typedef struct{
	size_t i;
} index1_t;

typedef struct {
	size_t row;
	size_t col;
} index2_t;

typedef struct {
	size_t i;
	size_t j;
	size_t k;
} index3_t;

typedef struct {
	size_t i;
	size_t j;
	size_t k;
	size_t l;
} index4_t;

static size_t get_device_id()
{
	return SKEPU_INTERNAL_DEVICE_ID;
}

#define VARIANT_OPENCL(block) block
#define VARIANT_CPU(block)
#define VARIANT_OPENMP(block)
#define VARIANT_CUDA(block)

// Size of basic integer types defined in OpenCL standard.
// Emulate stdint.h based on this.
typedef uchar    uint8_t;
typedef ushort   uint16_t;
typedef uint     uint32_t;
typedef ulong    uint64_t;

typedef char     int8_t;
typedef short    int16_t;
typedef int      int32_t;
typedef long     int64_t;

enum {
	SKEPU_EDGE_NONE = 0,
	SKEPU_EDGE_CYCLIC = 1,
	SKEPU_EDGE_DUPLICATE = 2,
	SKEPU_EDGE_PAD = 3,
	SKEPU_EDGE_MIRROR = 4, // (the edge mode None with an input of the size of the output, "mirror mode": the interior of the output is computed; the halo is loaded as for Duplicate)
};

#define SKEPU_BLAS_STRIDE_TYPE_UF int
#define SKEPU_BLAS_SIZE_TYPE_UF size_t


)~~~";


void handleUserTypesConstantsAndPrecision_CL(std::vector<UserFunction const*> funcs, std::stringstream &sourceStream)
{
  // Double precision
  for (UserFunction const* func : funcs)
    if (func->requiresDoublePrecision)
    {
	    sourceStream << "#pragma OPENCL EXTENSION cl_khr_fp64: enable\n";
      break;
    }
	
  // Predefined types
	sourceStream << KernelPredefinedTypes_CL;
	
	sourceStream << generateOpenCLComplex();

	// User constants as preprocessor macros
	sourceStream << generateUserConstantMacros_CL();
	
  // User types
  UserTypeSet referencedUTs{};
  for (UserFunction const* func : funcs)
    for (UserType *type : func->ReferencedUTs)
      referencedUTs.insert(type);
  
	sourceStream << generateUserTypesCode_CL(referencedUTs);

	sourceStream << generateUserConstantObjects_CL();
}



// The type of a result of a skepu::multiple in OpenCL C: a user type is defined in the kernel under its escaped qualified name (the qualified name is
// not an identifier), and a built-in type (signed char, unsigned int, long long) is itself, as for any other type
std::string multipleMemberTypeCL(std::string type)
{
	replaceTextInString(type, "struct ", "");
	return type.find_first_of(":<") != std::string::npos ? transformToCXXIdentifier(type) : openCLBuiltinTypeName(type);
}

std::string handleOutputs_CL(UserFunction &func, std::stringstream &SSHostKernelParamList, std::stringstream &SSKernelParamList, std::stringstream &SSKernelArgs, bool strided, std::string index)
{
	if (func.multipleReturnTypes.size() == 0)
	{
		SSKernelParamList << " __global " << func.returnTypeNameOpenCL() << "* skepu_output, ";
		SSHostKernelParamList << " skepu::backend::DeviceMemPointer_CL<" << func.resolvedReturnTypeName << "> *skepu_output, ";
		SSKernelArgs << " skepu_output->getDeviceDataPointer(), ";
		return "";
	}
	else
	{
		std::stringstream SSMultiOutputAssign;
		size_t outCtr = 0;
		for (std::string& outputType : func.multipleReturnTypes)
		{
			std::string outputTypeCL = multipleMemberTypeCL(outputType);
			std::stringstream strideinc;
			if (strided) strideinc << " * skepu_stride_" << outCtr;
			SSKernelParamList << "__global " << outputTypeCL << "* skepu_output_" << outCtr << ", ";
			SSHostKernelParamList << " skepu::backend::DeviceMemPointer_CL<" << outputType << "> *skepu_output_" << outCtr << ", ";
			SSKernelArgs << " skepu_output_" << outCtr << "->getDeviceDataPointer(), ";
			SSMultiOutputAssign << " skepu_output_" << outCtr << "[" << index << strideinc.str() <<"] = skepu_out_temp.e" << outCtr << ";\n";
			outCtr++;
		}
		return SSMultiOutputAssign.str();
	}
}

std::string handleOutputs_reduceOnly_CL(UserFunction &func, std::stringstream &SSHostKernelParamList, std::stringstream &SSKernelParamList, std::stringstream &SSKernelArgs, bool strided, std::string index)
{
	if (func.multipleReturnTypes.size() == 0)
	{
		SSKernelParamList << " __global " << func.returnTypeNameOpenCL() << "* skepu_output, ";
		SSHostKernelParamList << " skepu::backend::DeviceMemPointer_CL<" << func.resolvedReturnTypeName << "> *skepu_output, ";
		SSKernelArgs << " skepu_output->getDeviceDataPointer(), ";
		return "";
	}
	else
	{
		std::stringstream SSMultiOutputAssign;
		size_t outCtr = 0;
		for (std::string& outputType : func.multipleReturnTypes)
		{
			std::string outputTypeCL = multipleMemberTypeCL(outputType);
			std::stringstream strideinc;
			if (strided) strideinc << " * skepu_stride_" << outCtr;
			SSKernelParamList << "__global " << outputTypeCL << "* skepu_output_" << outCtr << ", ";
			SSHostKernelParamList << " skepu::backend::DeviceMemPointer_CL<" << outputType << "> *skepu_output_" << outCtr << ", ";
			SSKernelArgs << " skepu_output_" << outCtr << "->getDeviceDataPointer(), ";
			SSMultiOutputAssign << " skepu_output_" << outCtr << "[" << index << strideinc.str() <<"] = skepu_out_temp.e" << outCtr << ";\n";
			outCtr++;
		}
		return SSMultiOutputAssign.str();
	}
}


// The member declarations of a record for OpenCL C (see generateUserTypeCode_CL); false for a layout that only the text of the source keeps
bool userTypeMembers_CL(const clang::RecordDecl *record, std::string &members)
{
	for (const clang::Attr *attr : record->attrs())
		if (!llvm::isa<clang::PackedAttr>(attr) && !llvm::isa<clang::AlignedAttr>(attr))
			return false;
	for (const clang::FieldDecl *field : record->fields())
	{
		if (field->isBitField())
			return false;
		for (const clang::Attr *attr : field->attrs())
			if (!llvm::isa<clang::AlignedAttr>(attr))
				return false;
		clang::QualType fieldType = field->getType().getCanonicalType();
		std::string dimensions;
		while (const clang::ConstantArrayType *array = llvm::dyn_cast<clang::ConstantArrayType>(fieldType.getTypePtr()))
		{
			dimensions += "[" + std::to_string(array->getSize().getZExtValue()) + "]";
			fieldType = array->getElementType().getCanonicalType();
		}
		if (const clang::EnumType *enumeration = fieldType->getAs<clang::EnumType>())
			fieldType = enumeration->getDecl()->getIntegerType().getCanonicalType();

		std::string name = fieldType.getUnqualifiedType().getAsString();
		if (fieldType->isRecordType())
		{
			const clang::RecordDecl *member = fieldType->getAsRecordDecl();
			if (!member->getIdentifier() && !member->getTypedefNameForAnonDecl())
			{
				// an unnamed struct or union is defined where it is declared
				std::string inner;
				if (!userTypeMembers_CL(member, inner))
					return false;
				name = std::string(member->isUnion() ? "union" : "struct") + " {" + inner + " }";
			}
			else
			{
				name = stripUnwrittenScope(name);
				replaceTextInString(name, "struct ", "");
				name = transformToCXXIdentifier(name);
			}
		}
		else if (fieldType->isBuiltinType())
			name = name == "_Bool" ? "unsigned char" : openCLBuiltinTypeName(name);
		else
			return false;
		// an explicit alignment of the member, in bytes
		const unsigned alignment = field->getMaxAlignment() / 8;
		members += " " + name + " " + field->getNameAsString() + dimensions + (alignment ? " __attribute__((aligned(" + std::to_string(alignment) + ")))" : "") + ";";
	}
	return true;
}

// The attributes of the record that keep its layout, for the typedef
std::string userTypeAttributes_CL(const clang::RecordDecl *record)
{
	std::string attributes;
	if (record->hasAttr<clang::PackedAttr>())
		attributes += " packed";
	if (const unsigned alignment = record->getMaxAlignment() / 8)
		attributes += std::string(attributes.empty() ? "" : ",") + " aligned(" + std::to_string(alignment) + ")";
	return attributes.empty() ? "" : " __attribute__((" + attributes + " ))";
}

// The constants of scalar type are macros, those of a user type are objects of the constant address space, which come after the types
std::string generateUserConstantMacros_CL()
{
	std::string code;
	for (UserConstant *constant : userConstantsInOrder())
		if (!constant->isRecord)
			code += "#define " + constant->name + " (" + constant->definition + ") // " + constant->typeName + "\n";
	return code;
}

std::string generateUserConstantObjects_CL(const std::string &addressSpace)
{
	std::string code;
	for (UserConstant *constant : userConstantsInOrder())
		if (constant->isRecord)
		{
			code += addressSpace + transformToCXXIdentifier(constant->recordTypeName) + " " + constant->name + " = " + constant->definition + ";\n";
		}
	return code;
}

// The definitions of the types, each after those of its members (the types are in declaration order, which a nested declaration does not keep)
std::string generateUserTypesCode_CL(const UserTypeSet &types)
{
	std::string code;
	std::set<UserType *> done;
	std::function<void(UserType *)> emit = [&] (UserType *type)
	{
		if (!done.insert(type).second)
			return;
		for (UserType *member : type->nestedTypes)
			emit(member);
		code += generateUserTypeCode_CL(*type);
	};
	for (UserType *type : types)
		emit(type);
	return code;
}

std::string generateUserTypeCode_CL(UserType &type)
{
	// The type is defined under its escaped qualified name, also as the tag of the struct: two types with
	// the same name in different namespaces must not collide. (The code of the user functions names the types
	// by these names, see replaceReferencesToOtherUFs.)
	// The members are written from the AST, not copied from the source: a member of a user type is named by its escaped name, and bool, long long and
	// enumerations have the integer types of OpenCL C. A member of another kind (a pointer) makes the type fall back to the text of the source.
	if (const clang::RecordDecl *record = llvm::dyn_cast<clang::RecordDecl>(type.astDeclNode))
	{
		std::string members;
		if (userTypeMembers_CL(record, members))
			return "typedef struct" + userTypeAttributes_CL(record) + " " + type.typeNameOpenCL + " {" + members + " } " + type.typeNameOpenCL + ";\n";
	}

	std::string def = getSourceAsString(type.astDeclNode->getSourceRange());
	const std::regex tag("\\b(struct|class)\\s+" + type.name + "\\b");
	def = std::regex_replace(def, tag, "struct " + type.typeNameOpenCL, std::regex_constants::format_first_only);
	return "typedef " + def + " " + type.typeNameOpenCL + ";\n";
}

namespace
{
	// The end of the comment that starts at `at`, or `at` if none does
	size_t skipComment_CL(std::string const &source, size_t at)
	{
		if (source.compare(at, 2, "//") == 0)
			return std::min(source.find('\n', at), source.size());
		if (source.compare(at, 2, "/*") == 0)
		{
			const size_t end = source.find("*/", at + 2);
			return end == std::string::npos ? source.size() : end + 2;
		}
		return at;
	}

	// The assignments for the parameters of one kernel that hold its configuration: integers by value that are not values of the program
	std::string specializationOf_CL(std::string const &kernel, std::vector<std::string> const &parameters, std::set<std::string> const &values)
	{
		static const std::set<std::string> integers {"size_t", "int", "long", "unsigned int", "unsigned long", "bool"};
		std::string assignments;
		for (size_t index = 0; index < parameters.size(); ++index)
		{
			std::istringstream words(parameters[index]);
			std::vector<std::string> tokens;
			for (std::string word; words >> word;)
				tokens.push_back(word);
			if (tokens.size() < 2 || parameters[index].find('*') != std::string::npos || tokens.front() == "__local")
				continue;
			const std::string name = tokens.back();
			std::string type = tokens.front();
			for (size_t i = 1; i + 1 < tokens.size(); ++i)
				type += " " + tokens[i];
			// element values of the library: the pad of an overlap, the start of a reduction or a scan
			if (!integers.count(type) || values.count(name) || name == "skepu_pad" || name == "skepu_sum" || name == "init" || name.rfind("skepu_start", 0) == 0)
				continue;
			assignments += "\t" + name + " = SKEPU_ARG_" + std::to_string(index) + ";\n";
		}
		return assignments.empty() ? assignments : "\n#ifdef SKEPU_SPECIALIZE_" + kernel + "\n" + assignments + "#endif\n";
	}
}

std::string specializableKernels_CL(std::string const &file, UserFunction const *func)
{
	std::set<std::string> values;
	if (func)
		for (UserFunction::Param const &param : func->anyScalarParams)
			values.insert(param.name);

	std::string result;
	size_t copied = 0;
	static const std::string keyword = "__kernel void ";
	for (size_t at = file.find(keyword); at != std::string::npos; at = file.find(keyword, at + 1))
	{
		const size_t open = file.find('(', at);
		if (open == std::string::npos)
			break;
		std::string kernel = file.substr(at + keyword.size(), open - at - keyword.size());
		kernel.erase(kernel.find_last_not_of(" \t\n") + 1);

		std::vector<std::string> parameters(1);
		size_t depth = 1, i = open + 1;
		for (; i < file.size() && depth > 0; ++i)
		{
			const size_t after = skipComment_CL(file, i);
			if (after != i)
			{
				i = after - 1;
				parameters.back() += ' ';
				continue;
			}
			const char c = file[i];
			depth += c == '(' ? 1 : c == ')' ? -1 : 0;
			if (c == ',' && depth == 1)
				parameters.emplace_back();
			else if (depth > 0)
				parameters.back() += c;
		}
		const size_t body = file.find('{', i);
		if (body == std::string::npos)
			break;
		result += file.substr(copied, body + 1 - copied) + specializationOf_CL(kernel, parameters, values);
		copied = body + 1;
	}
	return result + file.substr(copied);
}

std::string generateUserFunctionCode_CL(UserFunction &Func)
{
	std::set<UserFunction*> emitted;
	return generateUserFunctionCode_CL(Func, emitted);
}

std::string generateUserFunctionCode_CL(UserFunction &Func, std::set<UserFunction*> &emitted)
{
	if (!emitted.insert(&Func).second)
		return "";

	std::stringstream SSFuncParamList, SSFuncParams, SSFuncSource;

	SSFuncSource << generateOpenCLMultipleReturn(Func);

	bool first = true;

	if (Func.indexed1D)
	{
		SSFuncParamList << "index1_t " << Func.indexParam->name;
		first = false;
	}
	else if (Func.indexed2D)
	{
		SSFuncParamList << "index2_t " << Func.indexParam->name;
		first = false;
	}
	else if (Func.indexed3D)
	{
		SSFuncParamList << "index3_t " << Func.indexParam->name;
		first = false;
	}
	else if (Func.indexed4D)
	{
		SSFuncParamList << "index4_t " << Func.indexParam->name;
		first = false;
	}
	
	if (UserFunction::RandomParam *param = Func.randomParam)
	{
		if (!first) { SSFuncParamList << ", "; }
		if (param->isReferenceType) // [deprecated-random-reference]
			SSFuncParamList << "SKEPU_RANDOM_SPACE skepu_random *" << param->name;
		else
			SSFuncParamList << "skepu_random " << param->name;
		first = false;
	}
	
	if (UserFunction::RegionParam *param = Func.regionParam)
	{
		if (!first) { SSFuncParamList << ", "; }
		if (param->containerType == ContainerType::Region1D)
			SSFuncParamList << "skepu_region1d_" << transformToCXXIdentifier(param->resolvedTypeName) << " " << param->name;
		else if (param->containerType == ContainerType::Region2D)
			SSFuncParamList << "skepu_region2d_" << transformToCXXIdentifier(param->resolvedTypeName) << " " << param->name;
		else if (param->containerType == ContainerType::Region3D)
			SSFuncParamList << "skepu_region3d_" << transformToCXXIdentifier(param->resolvedTypeName) << " " << param->name;
		else if (param->containerType == ContainerType::Region4D)
			SSFuncParamList << "skepu_region4d_" << transformToCXXIdentifier(param->resolvedTypeName) << " " << param->name;
		else if (param->containerType == ContainerType::Pool1D)
			SSFuncParamList << "skepu_pool1d_" << transformToCXXIdentifier(param->resolvedTypeName) << " " << param->name;
		else if (param->containerType == ContainerType::Pool2D)
			SSFuncParamList << "skepu_pool2d_" << transformToCXXIdentifier(param->resolvedTypeName) << " " << param->name;
		else if (param->containerType == ContainerType::Pool3D)
			SSFuncParamList << "skepu_pool3d_" << transformToCXXIdentifier(param->resolvedTypeName) << " " << param->name;
		else if (param->containerType == ContainerType::Pool4D)
			SSFuncParamList << "skepu_pool4d_" << transformToCXXIdentifier(param->resolvedTypeName) << " " << param->name;
		first = false;
	}

	for (UserFunction::Param& param : Func.elwiseParams)
	{
		if (!first) { SSFuncParamList << ", "; }
		SSFuncParamList << param.typeNameOpenCL() << " " << param.name;
		first = false;
	}

	for (UserFunction::RandomAccessParam& param : Func.anyContainerParams)
	{
		if (!first) { SSFuncParamList << ", "; }
		SSFuncParamList << param.TypeNameOpenCL() << " " << param.name;
		first = false;
	}

	for (UserFunction::Param& param : Func.anyScalarParams)
	{
		if (!first) { SSFuncParamList << ", "; }
//	if (param.astDeclNode->getOriginalType()->isPointerType())
//		SSFuncParamList << "__global ";
		SSFuncParamList << param.typeNameOpenCL() << " " << param.name;
		first = false;
	}

	std::string transformedSource = replaceReferencesToOtherUFs(Backend::OpenCL, Func, [] (UserFunction &UF) { return UF.uniqueName; });

	// The functions that this one calls come first (each function is emitted once, so circular references end)
	for (UserFunction *RefFunc : Func.ReferencedUFs)
		SSFuncSource << generateUserFunctionCode_CL(*RefFunc, emitted);


	// The function itself
	SSFuncSource << "static ";
	if (Func.multipleReturnTypes.size() > 0)
		SSFuncSource << Func.multiReturnTypeNameGPU();
	else
		SSFuncSource << Func.returnTypeNameOpenCL();
	SSFuncSource << " " << Func.uniqueName << "(" << SSFuncParamList.str() << ")\n{";
	for (UserFunction::TemplateArgument &arg : Func.templateArguments)
		SSFuncSource << (arg.valueType.empty() ? "typedef " + (arg.resolvedTypeName.find("skepu::complex") != std::string::npos ? std::string("skepu_complex_float") /* todo fix templated type */ : arg.rawTypeName) + " " + arg.paramName + ";\n" : arg.alias(false));

	for (auto &alias : Func.TypeAliases)
	{
		bool isTemplateArgument = false;
		for (UserFunction::TemplateArgument &arg : Func.templateArguments)
			isTemplateArgument = isTemplateArgument || arg.paramName == alias.first;
		if (!isTemplateArgument)
			SSFuncSource << "typedef " << alias.second << " " << alias.first << ";\n";
	}

	SSFuncSource << transformedSource << "\n}\n\n";
	if (UserFunction::RegionParam *param = Func.regionParam)
		if (param->containerType == ContainerType::Pool2D ||
			param->containerType == ContainerType::Pool3D ||
			param->containerType == ContainerType::Pool4D )
		{
			std::string dim = "";

			switch (param->containerType)
			{
				case ContainerType::Pool1D: // unsupported at the moment
					dim = "1";
					SkePUAbort("global access to OpenCL MapPool1D not implemented yet");
					break;
				case ContainerType::Pool2D:
					dim = "2";
					break;
				case ContainerType::Pool3D:
					dim = "3";
					break;
				case ContainerType::Pool4D:
					dim = "4";
					break;
				default:
					break;
			}
			
			std::stringstream SSGlobalFuncSource;
			SSGlobalFuncSource << "static ";
			if (Func.multipleReturnTypes.size() > 0)
				SSGlobalFuncSource << Func.multiReturnTypeNameGPU();
			else
				SSGlobalFuncSource << Func.returnTypeNameOpenCL();
			
			std::string original = "skepu_pool"+ dim + "d_" + transformToCXXIdentifier(param->resolvedTypeName);
			std::string replacement = original + "_global";
			std::string param_list = SSFuncParamList.str();
			replaceTextInString(param_list, original, replacement);

			SSGlobalFuncSource << " " << Func.uniqueName << "_global(" << param_list << ")\n{";
			for (UserFunction::TemplateArgument &arg : Func.templateArguments)
				SSGlobalFuncSource << (arg.valueType.empty() ? "typedef " + arg.rawTypeName + " " + arg.paramName + ";\n" : arg.alias(false));
			
			original = "skepu_pool_access_" + dim + "d_" + transformToCXXIdentifier(param->resolvedTypeName);
			replacement = original + "_global";
			replaceTextInString(transformedSource, original, replacement);
			SSGlobalFuncSource << transformedSource << "\n}\n\n";
			return SSFuncSource.str() + "\n" + SSGlobalFuncSource.str();
		}
	return SSFuncSource.str();
}



std::string generateOpenCLMultipleReturn(UserFunction &UF)
{
	if (UF.multipleReturnTypes.size() > 0)
	{
		std::stringstream SSmultiReturnType, SSmultiReturnTypeDef, SSmultiReturnMakeStruct, SSmultiReturnMakeParams;
		SSmultiReturnType << "skepu_multiple";
		size_t ctr = 0;
		for (std::string type : UF.multipleReturnTypes)
		{
			replaceTextInString(type, "struct ", "");
			const std::string memberType = multipleMemberTypeCL(type);
			type = transformToCXXIdentifier(type);        // the struct's name is made of the escaped names
			std::string divider = (ctr != UF.multipleReturnTypes.size() - 1) ? ", " : "";
			SSmultiReturnType << "_" << type;
			SSmultiReturnTypeDef << memberType << " e" << ctr << ";\n";
			SSmultiReturnMakeParams << memberType << " arg" << ctr << divider;
			SSmultiReturnMakeStruct << " .e" << ctr << " = arg" << ctr << divider;
			ctr++;
		}

		std::string codeTemplate = R"~~~(
			typedef struct {
				{{SKEPU_MULTIPLE_RETURN_TYPE_DEF}}
			} {{SKEPU_MULTIPLE_RETURN_TYPE}};

			static {{SKEPU_MULTIPLE_RETURN_TYPE}} make_{{SKEPU_MULTIPLE_RETURN_TYPE}} ({{SKEPU_MULTIPLE_RETURN_MAKE_PARAMS}})
			{
				{{SKEPU_MULTIPLE_RETURN_TYPE}} retval = { {{SKEPU_MULTIPLE_RETURN_MAKE_STRUCT}} };
				return retval;
			}
		)~~~";


		replaceTextInString(codeTemplate, "{{SKEPU_MULTIPLE_RETURN_TYPE}}", SSmultiReturnType.str());
		replaceTextInString(codeTemplate, "{{SKEPU_MULTIPLE_RETURN_TYPE_DEF}}", SSmultiReturnTypeDef.str());
		replaceTextInString(codeTemplate, "{{SKEPU_MULTIPLE_RETURN_MAKE_PARAMS}}", SSmultiReturnMakeParams.str());
		replaceTextInString(codeTemplate, "{{SKEPU_MULTIPLE_RETURN_MAKE_STRUCT}}", SSmultiReturnMakeStruct.str());

		return codeTemplate;
	}
	return "";
}
