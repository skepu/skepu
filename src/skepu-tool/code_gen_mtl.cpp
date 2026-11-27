#include <algorithm>
#include <map>
#include <regex>
#include <set>

#include "code_gen.h"
#include "code_gen_cl.h"
#include "code_gen_mtl.h"

using namespace clang;

// ------------------------------
// The Metal backend
// ------------------------------
//
// Metal Shading Language is C++: the user functions are emitted as written, with the SkePU types that they use defined by MetalPrelude, in a namespace of their
// own so that their names do not clash with those of the Metal library, as plus would with metal::plus.
//
// A kernel has a thread for each element. Its arguments, in this order, as the launch makes them (see map_mtl.inl):
//   [[buffer(0..)]]  the results of a Map, or the partial results of a MapReduce
//   next             the element-wise vectors and matrices
//   next             for each container of random access, its buffer and its sizes: skepu_dims, or skepu_slice_shape for a slice
//   next             the uniform arguments, by value
//   last             skepu_info: the number of the first element, the number of elements, the sizes of the result
// A reduction also has the memory of a threadgroup at [[threadgroup(0)]].

std::string OpenCLKernelOfMetalKernel;

namespace
{
	// the element type of a buffer: without qualifiers, reference and the keyword of a class type
	std::string plainType(std::string type)
	{
		for (const std::string keyword : {"const ", "volatile ", "struct ", "class "})
			for (size_t pos = 0; (pos = type.find(keyword, pos)) != std::string::npos;)
				if (pos > 0 && (std::isalnum(static_cast<unsigned char>(type[pos - 1])) || type[pos - 1] == '_'))
					++pos;   // the end of a longer name
				else
					type.erase(pos, keyword.size());
		for (char c : {'&', '*'})
			type.erase(std::remove(type.begin(), type.end(), c), type.end());
		while (!type.empty() && type.back() == ' ')
			type.pop_back();
		while (!type.empty() && type.front() == ' ')
			type.erase(0, 1);
		return type;
	}

	// An arithmetic type of Metal, by its OpenCL name: long long is long, and there is no double
	bool isMetalScalarType(const std::string &type)
	{
		static const std::set<std::string> types = {
			"float", "int", "unsigned int", "short", "unsigned short", "char", "signed char", "unsigned char", "long", "unsigned long", "bool"
		};
		return types.count(plainType(type)) > 0;
	}

	bool isComplexType(const std::string &type)
	{
		const std::string plain = plainType(type);
		return plain == "skepu_complex_float" || plain == "skepu::complex::complex<float>";
	}

	// A user type that a kernel can have: its fields are of supported types. Its definition is copied from the program.
	bool userTypeSupported(UserType *type, std::set<UserType *> &seen)
	{
		if (!seen.insert(type).second)
			return true;
		if (type->requiresDoublePrecision || type->hasOtherFields)
			return false;
		for (const std::string &field : type->fieldTypeNames)
			if (!isMetalScalarType(openCLBuiltinTypeName(field)))
				return false;
		for (UserType *nested : type->nestedTypes)
			if (!userTypeSupported(nested, seen))
				return false;
		return true;
	}

	// The user types of a function and of its callees, each once, after the user types of their fields
	void collectUserTypes(UserType *type, std::vector<UserType *> &types)
	{
		if (std::find(types.begin(), types.end(), type) != types.end())
			return;
		for (UserType *nested : type->nestedTypes)
			collectUserTypes(nested, types);
		types.push_back(type);
	}

	void collectUserTypes(UserFunction &func, std::vector<UserType *> &types, std::set<UserFunction *> &seen)
	{
		if (!seen.insert(&func).second)
			return;
		for (UserType *type : func.ReferencedUTs)
			collectUserTypes(type, types);
		for (UserFunction *ref : func.ReferencedUFs)
			collectUserTypes(*ref, types, seen);
	}

	std::vector<UserType *> userTypesOf(UserFunction &first, UserFunction *second = nullptr)
	{
		std::vector<UserType *> types;
		std::set<UserFunction *> seen;
		collectUserTypes(first, types, seen);
		if (second)
			collectUserTypes(*second, types, seen);
		return types;
	}

	// What the source of an operator names, see ClassOperators
	class OperatorBody : public RecursiveASTVisitor<OperatorBody>
	{
	public:
		std::vector<const CXXOperatorCallExpr *> operators;
		std::vector<const VarDecl *> references;
		std::vector<std::pair<SourceRange, const CXXRecordDecl *>> records;
		std::string unsupported;

		bool VisitCallExpr(CallExpr *call)
		{
			if (auto *op = dyn_cast<CXXOperatorCallExpr>(call))
				operators.push_back(op);
			else
			{
				// a builtin or a function of a system header, which Metal has under its unqualified name
				const FunctionDecl *callee = call->getDirectCallee();
				const auto *name = dyn_cast<DeclRefExpr>(call->getCallee()->IgnoreImpCasts());
				const bool library = callee && (callee->getBuiltinID() != 0 || GlobalRewriter.getSourceMgr().isInSystemHeader(callee->getLocation()));
				if (!library || (name && name->hasQualifier()))
					unsupported = "calls a function";
			}
			return true;
		}

		bool VisitCXXConstructExpr(CXXConstructExpr *construct)
		{
			if (construct->getConstructor()->isUserProvided())
				unsupported = "calls a constructor";
			return true;
		}

		bool VisitDeclRefExpr(DeclRefExpr *ref)
		{
			const auto *var = dyn_cast<VarDecl>(ref->getDecl());
			if (var && var->hasGlobalStorage() && !(var->hasAttr<SkepuUserConstantAttr>() && !ref->hasQualifier()))
				unsupported = "reads a global variable";
			return true;
		}

		bool VisitVarDecl(VarDecl *var)
		{
			if (var->getType()->isReferenceType())
				references.push_back(var);
			return true;
		}

		bool VisitTypeLoc(TypeLoc type)
		{
			auto record = type.getAs<RecordTypeLoc>();
			const auto *decl = record ? dyn_cast<CXXRecordDecl>(record.getDecl()) : nullptr;
			if (!decl)
				return true;
			// the visitor may visit a node more than once
			for (auto &known : records)
				if (known.first == type.getSourceRange())
					return true;
			records.emplace_back(type.getSourceRange(), decl);
			return true;
		}
	};

	// The operators of user types that functions call, as Metal has them: their source with an address space for each reference. Those of skepu::complex are in
	// MetalPrelude.
	class ClassOperators
	{
	public:
		struct Definition
		{
			const UserType *owner;   // of a member operator
			std::string code;
		};

		std::vector<Definition> definitions;   // each after the ones that it calls
		std::string why;                       // an operator is not supported

		ClassOperators(const std::vector<UserType *> &types): m_types(types) {}

		bool add(const CXXOperatorCallExpr *call)
		{
			const FunctionDecl *callee = call->getDirectCallee();
			if (!callee)
				return no("an operator that is not resolved");
			if (callee->isImplicit() || callee->isDefaulted() || callee->getQualifiedNameAsString().rfind("skepu::complex::", 0) == 0)
				return true;
			const std::string name = "the " + callee->getNameAsString() + " ";
			SourceManager &SM = GlobalRewriter.getSourceMgr();
			if (SM.isInSystemHeader(callee->getLocation()))
				return no(name + "of a library class");
			const FunctionDecl *definition = nullptr;
			if (!callee->hasBody(definition) || definition->getBeginLoc().isMacroID())
				return no(name + "without a source");
			if (definition->getTemplatedKind() != FunctionDecl::TK_NonTemplate)
				return no(name + "that is a template");
			if (!m_seen.insert(definition).second)
				return true;

			const UserType *owner = nullptr;
			if (const auto *method = dyn_cast<CXXMethodDecl>(definition))
			{
				owner = typeOf(method->getParent());
				if (!owner || definition->isOutOfLine())
					return no(name + "of an unsupported class, or defined outside its class");
			}

			OperatorBody body;
			body.TraverseDecl(const_cast<FunctionDecl *>(definition));
			if (!body.unsupported.empty())
				return no(name + "that " + body.unsupported);
			for (const CXXOperatorCallExpr *nested : body.operators)
				if (!add(nested))
					return false;

			Rewriter rewriter(SM, GlobalRewriter.getLangOpts());
			// the names first: an insertion at the same place would count into the replaced length
			for (auto &record : body.records)
				if (const UserType *type = typeOf(record.second))
					rewriter.ReplaceText(record.first, type->typeNameOpenCL);
			for (const ParmVarDecl *param : definition->parameters())
				if (param->getType()->isReferenceType())
					rewriter.InsertTextBefore(param->getBeginLoc(), "thread ");
			if (definition->getReturnType()->isReferenceType())
				rewriter.InsertTextBefore(definition->getReturnTypeSourceRange().getBegin(), "thread ");
			for (const VarDecl *var : body.references)
				if (!isa<ParmVarDecl>(var))
					rewriter.InsertTextBefore(var->getBeginLoc(), "thread ");
			// the object too: *this does not bind to a reference without one
			if (owner && !cast<CXXMethodDecl>(definition)->isStatic())
				rewriter.InsertTextBefore(definition->getBody()->getBeginLoc(), "thread ");
			definitions.push_back({owner, rewriter.getRewrittenText(definition->getSourceRange())});
			return true;
		}

	private:
		const std::vector<UserType *> &m_types;
		std::set<const FunctionDecl *> m_seen;

		bool no(const std::string &reason)
		{
			why = reason;
			return false;
		}

		const UserType *typeOf(const CXXRecordDecl *record) const
		{
			for (const UserType *type : m_types)
				if (type->astDeclNode->getCanonicalDecl() == record->getCanonicalDecl())
					return type;
			return nullptr;
		}
	};

	void addClassOperators(UserFunction &func, ClassOperators &operators, std::set<UserFunction *> &seen)
	{
		if (!seen.insert(&func).second)
			return;
		for (const CXXOperatorCallExpr *call : func.classOperators)
			operators.add(call);
		for (UserFunction *ref : func.ReferencedUFs)
			addClassOperators(*ref, operators, seen);
	}

	// The definitions of the user types, under their escaped qualified names, with the data members and the operators that are called: other member functions are for
	// the host
	std::string userTypeDefinitions(const std::vector<UserType *> &types, const ClassOperators &operators)
	{
		std::string code;
		for (UserType *type : types)
		{
			code += "struct " + type->typeNameOpenCL + "\n{\n";
			for (const std::string &field : type->metalFields)
				code += "\t" + openCLBuiltinTypeName(field) + "\n";
			for (auto &op : operators.definitions)
				if (op.owner == type)
					code += op.code + "\n";
			code += "};\n";
		}
		for (auto &op : operators.definitions)
			if (!op.owner)
				code += op.code + "\n";
		return code;
	}

	bool isUserType(const std::string &type, const std::vector<UserType *> &userTypes)
	{
		const std::string plain = plainType(type);
		for (UserType *userType : userTypes)
			if (plain == userType->qualifiedName() || plain == userType->typeNameOpenCL)
				return true;
		return false;
	}

	// The name of a type in the kernel: a user type escaped, an arithmetic type as Metal has it
	std::string metalTypeName(const std::string &type, const std::vector<UserType *> &userTypes)
	{
		const std::string plain = plainType(type);
		for (UserType *userType : userTypes)
			if (plain == userType->qualifiedName() || plain == userType->typeNameOpenCL)
				return userType->typeNameOpenCL;
		return isComplexType(plain) ? "skepu_complex_float" : openCLBuiltinTypeName(plain);
	}

	// The number of dimensions of the region or pool of a user function, 0 without one
	size_t regionDimensions(UserFunction &func)
	{
		if (!func.regionParam)
			return 0;
		switch (func.regionParam->containerType)
		{
		case ContainerType::Region1D: case ContainerType::Pool1D: return 1;
		case ContainerType::Region2D: case ContainerType::Pool2D: return 2;
		case ContainerType::Region3D: case ContainerType::Pool3D: return 3;
		case ContainerType::Region4D: case ContainerType::Pool4D: return 4;
		default: return 0;
		}
	}

	bool isPoolRegion(UserFunction &func)
	{
		return func.regionParam && (func.regionParam->containerType == ContainerType::Pool1D || func.regionParam->containerType == ContainerType::Pool2D
			|| func.regionParam->containerType == ContainerType::Pool3D || func.regionParam->containerType == ContainerType::Pool4D);
	}

	// Metal's limit of buffer arguments
	constexpr size_t maxBuffers = 31;

	size_t bufferCount(UserFunction &func, size_t results)
	{
		return results + func.elwiseParams.size() + 2 * func.anyContainerParams.size() + func.anyScalarParams.size() + (func.randomParam ? 1 : 0) + 1;
	}

	// The strides of a Map or MapReduce, of the results of a Map and then of the element-wise arguments: their declaration and the kernel parameter. Nothing without any.
	std::string stridesDeclaration(size_t count)
	{
		return count ? "struct skepu_strides_" + std::to_string(count) + " { long s[" + std::to_string(count) + "]; };\n" : "";
	}

	std::string stridesParameter(size_t count, size_t slot)
	{
		return count ? ",\n\tconstant skepu_strides_" + std::to_string(count) + " &skepu_strides [[buffer(" + std::to_string(slot) + ")]]" : "";
	}

	// Whether the Metal backend handles a user function; the reason is logged if not
	bool metalSupportsFunction(UserFunction &func, bool slices, std::set<UserFunction *> &seen)
	{
		if (!seen.insert(&func).second)
			return true;

		auto no = [&] (const std::string &why) { SkePULog() << "Metal: the user function " << func.uniqueName << " is not supported: " << why << "\n"; return false; };

		if (func.requiresDoublePrecision)
			return no("double precision");
		if (func.regionParam && !func.elwiseParams.empty())
			return no("element-wise arguments beside the region");

		std::vector<UserType *> userTypes;
		{
			std::set<UserFunction *> own;
			own.insert(&func);
			for (UserType *type : func.ReferencedUTs)
				collectUserTypes(type, userTypes);
			for (UserType *type : userTypes)
			{
				std::set<UserType *> seenTypes;
				if (!userTypeSupported(type, seenTypes))
					return no("the user type " + type->name);
			}
		}
		auto typeOk = [&] (const std::string &type) { return isMetalScalarType(type) || isComplexType(type) || isUserType(type, userTypes); };

		// the name of a complex type in the kernel does not tell its precision
		std::vector<std::string> resolved = func.multipleReturnTypes;
		resolved.push_back(func.resolvedReturnTypeName);
		for (UserFunction::Param &param : func.elwiseParams)
			resolved.push_back(param.resolvedTypeName);
		for (UserFunction::Param &param : func.anyScalarParams)
			resolved.push_back(param.resolvedTypeName);
		for (UserFunction::RandomAccessParam &param : func.anyContainerParams)
			resolved.push_back(param.resolvedTypeName);
		if (func.regionParam)
			resolved.push_back(func.regionParam->resolvedTypeName);
		for (const std::string &type : resolved)
			if (type.find("complex<double>") != std::string::npos)
				return no("double precision");

		if (func.multipleReturnTypes.empty())
		{
			const bool calledProcedure = seen.size() > 1 && func.returnTypeNameOpenCL() == "void";
			if (!calledProcedure && !typeOk(func.returnTypeNameOpenCL()))
				return no("the return type " + func.returnTypeNameOpenCL());
		}
		else
			for (const std::string &type : func.multipleReturnTypes)
				if (!typeOk(type))
					return no("the result type " + type);

		for (UserFunction::Param &param : func.elwiseParams)
			if (!typeOk(param.typeNameOpenCL()))
				return no("the element type " + param.typeNameOpenCL() + " of " + param.name);
		for (UserFunction::Param &param : func.anyScalarParams)
			if (!typeOk(param.typeNameOpenCL()))
				return no("the type " + param.typeNameOpenCL() + " of " + param.name);
		for (UserFunction::RandomAccessParam &param : func.anyContainerParams)
		{
			switch (param.containerType)
			{
			case ContainerType::Vector:
			case ContainerType::Matrix:
			case ContainerType::MatRow:
			case ContainerType::MatCol:
			case ContainerType::Tensor3:
			case ContainerType::Tensor4:
				break;
			case ContainerType::Slice1D:
			case ContainerType::Slice2D:
			case ContainerType::Slice3D:
				if (slices)
					break;
				[[fallthrough]];
			default:
				return no("the container " + param.name + " (" + toString(param.containerType) + ")");
			}
			if (!typeOk(param.typeNameOpenCL()))
				return no("the element type " + param.typeNameOpenCL() + " of the container " + param.name);
		}
		{
			ClassOperators operators(userTypes);
			for (const CXXOperatorCallExpr *call : func.classOperators)
				if (!operators.add(call))
					return no(operators.why);
		}
		for (UserFunction *ref : func.ReferencedUFs)
			if (!metalSupportsFunction(*ref, slices, seen))
				return no("the function " + ref->uniqueName + " that it calls");
		return true;
	}

	// Only Map and MapReduce have slices
	bool metalSupportsFunction(UserFunction &func, bool slices = false)
	{
		std::set<UserFunction *> seen;
		return metalSupportsFunction(func, slices, seen);
	}

	// ------------------------------
	// The types of SkePU in a Metal source
	// ------------------------------

	const char *MetalPrelude = R"~~~(#include <metal_stdlib>
using namespace metal;

#define SKEPU_USING_BACKEND_METAL 1

// macros of the user functions of the BLAS library
#define SKEPU_BLAS_STRIDE_TYPE_UF int
#define SKEPU_BLAS_SIZE_TYPE_UF size_t

// math functions of user functions that the Metal library lacks
static float exp2f(float x) { return exp2(x); }
static float copysignf(float x, float y) { return copysign(x, y); }
static float nan(constant char *) { return NAN; }

// a polynomial near zero, 1 - exp(polynomial) elsewhere: within 3 ulp for normal inputs
static float erf(float x)
{
	const float t = fabs(x);
	if (t <= 0.921875f)
	{
		const float s = x * x;
		float r = 8.411063868e-05f;
		r = fma(r, s, -8.153790847e-04f);
		r = fma(r, s, 5.202176951e-03f);
		r = fma(r, s, -2.685995771e-02f);
		r = fma(r, s, 1.128370844e-01f);
		r = fma(r, s, -3.761263494e-01f);
		r = fma(r, s, 1.128379167e+00f);
		return r * x;
	}
	if (t >= 4.0f)
		return copysign(1.0f, x);
	float r = -3.369371668e-07f;
	r = fma(r, t, -1.680658475e-05f);
	r = fma(r, t, 4.111017099e-04f);
	r = fma(r, t, -4.099893172e-03f);
	r = fma(r, t, 2.498672401e-02f);
	r = fma(r, t, -1.081249122e-01f);
	r = fma(r, t, -6.334581171e-01f);
	r = fma(r, t, -1.129470236e+00f);
	r = fma(r, t, 1.669660136e-04f);
	return copysign(1.0f - exp(r), x);
}

// skepu::complex of skepu-lib/complex.hpp
namespace skepu { namespace complex {
template<typename T> struct complex
{
	T re;
	T im;

	using value_type = T;

	complex() : re(0), im(0) {}
	complex(T real) : re(real), im(0) {}
	complex(T real, T imaginary) : re(real), im(imaginary) {}
	template<typename T1, typename T2> complex(T1 real, T2 imaginary) : re(real), im(imaginary) {}
};
template<typename T> complex<T> operator+(complex<T> lhs, complex<T> rhs)
{
	return complex<T>(lhs.re + rhs.re, lhs.im + rhs.im);
}
template<typename T> complex<T> operator+(complex<T> lhs, T rhs)
{
	return complex<T>(lhs.re + rhs, lhs.im);
}
template<typename T> complex<T> operator+(T lhs, complex<T> rhs)
{
	return complex<T>(rhs.re + lhs, rhs.im);
}
template<typename T> thread complex<T> & operator+=(thread complex<T> &lhs, complex<T> rhs)
{
	lhs.re += rhs.re;
	lhs.im += rhs.im;
	return lhs;
}
template<typename T> thread complex<T> & operator+=(thread complex<T> &lhs, T rhs)
{
	lhs.re += rhs;
	return lhs;
}
template<typename T> complex<T> operator-(complex<T> lhs, complex<T> rhs)
{
	return complex<T>(lhs.re - rhs.re, lhs.im - rhs.im);
}
template<typename T> complex<T> operator-(complex<T> lhs, T rhs)
{
	return complex<T>(lhs.re - rhs, lhs.im);
}
template<typename T> complex<T> operator-(T lhs, complex<T> rhs)
{
	return complex<T>(lhs - rhs.re, -rhs.im);
}
template<typename T> thread complex<T> & operator-=(thread complex<T> &lhs, complex<T> rhs)
{
	lhs.re -= rhs.re;
	lhs.im -= rhs.im;
	return lhs;
}
template<typename T> thread complex<T> & operator-=(thread complex<T> &lhs, T rhs)
{
	lhs.re -= rhs;
	return lhs;
}
template<typename T> complex<T> operator*(complex<T> lhs, complex<T> rhs)
{
	return complex<T>(lhs.re * rhs.re - lhs.im * rhs.im, lhs.im * rhs.re + lhs.re * rhs.im);
}
template<typename T> complex<T> operator*(complex<T> lhs, T rhs)
{
	return complex<T>(lhs.re * rhs, lhs.im * rhs);
}
template<typename T> complex<T> operator*(T lhs, complex<T> rhs)
{
	return complex<T>(rhs.re * lhs, rhs.im * lhs);
}
template<typename T> complex<T> operator/(complex<T> lhs, complex<T> rhs)
{
	const T ac = (rhs.re < 0) ? -rhs.re : rhs.re, ad = (rhs.im < 0) ? -rhs.im : rhs.im;
	if (ac >= ad)
	{
		const T r = rhs.im / rhs.re, den = rhs.re + rhs.im * r;
		return complex<T>((lhs.re + lhs.im * r) / den, (lhs.im - lhs.re * r) / den);
	}
	const T r = rhs.re / rhs.im, den = rhs.re * r + rhs.im;
	return complex<T>((lhs.re * r + lhs.im) / den, (lhs.im * r - lhs.re) / den);
}
template<typename T> complex<T> operator/(complex<T> lhs, T rhs)
{
	return complex<T>(lhs.re / rhs, lhs.im / rhs);
}
template<typename T> bool operator==(complex<T> lhs, complex<T> rhs)
{
	return lhs.re == rhs.re && lhs.im == rhs.im;
}
template<typename T> bool operator==(complex<T> lhs, T rhs)
{
	return lhs.im == 0 && lhs.re == rhs;
}
template<typename T> bool operator==(T lhs, complex<T> rhs)
{
	return rhs.im == 0 && rhs.re == lhs;
}
template<typename T> bool operator!=(complex<T> lhs, complex<T> rhs)
{
	return lhs.re != rhs.re || lhs.im != rhs.im;
}
template<typename T> bool operator!=(complex<T> lhs, T rhs)
{
	return lhs.im != 0 || lhs.re != rhs;
}
template<typename T> bool operator!=(T lhs, complex<T> rhs)
{
	return rhs.im != 0 || rhs.re != lhs;
}
}}
typedef skepu::complex::complex<float> skepu_complex_float;

// The settings of a MapOverlap or MapPool call, for all dimensions: the sizes of the result and of the input; the first computed element of the result, which with
// Edge::None and an input of the size of the result is inside the border; its position in the input; the strides; the overlap or pool size; the edge mode, 0 None,
// 1 Cyclic, 2 Duplicate, 3 Pad; the parity of the elements of a pass, -1 for all; the number of the first row; the computed sizes, for the random numbers.
// The edge mode and the overlaps are function constants 0 to 4, set for each pipeline: the loops over a region are unrolled and no access switches on the edge
// mode, which is much faster.
constant int skepu_edge_constant [[function_constant(0)]];
constant int skepu_overlap_constant_0 [[function_constant(1)]];
constant int skepu_overlap_constant_1 [[function_constant(2)]];
constant int skepu_overlap_constant_2 [[function_constant(3)]];
constant int skepu_overlap_constant_3 [[function_constant(4)]];
static int skepu_edge(int runtime) { return is_function_constant_defined(skepu_edge_constant) ? skepu_edge_constant : runtime; }
static int skepu_overlap_of(int dimension, int runtime)
{
	switch (dimension)
	{
	case 0: return is_function_constant_defined(skepu_overlap_constant_0) ? skepu_overlap_constant_0 : runtime;
	case 1: return is_function_constant_defined(skepu_overlap_constant_1) ? skepu_overlap_constant_1 : runtime;
	case 2: return is_function_constant_defined(skepu_overlap_constant_2) ? skepu_overlap_constant_2 : runtime;
	default: return is_function_constant_defined(skepu_overlap_constant_3) ? skepu_overlap_constant_3 : runtime;
	}
}

struct skepu_overlap
{
	long out[4], in[4], first[4], offset[4], stride[4], overlap[4];
	long edge, parity, origin, computed[4];
};

// metal::Dims and metal::Info of the host
struct skepu_dims { ulong d0, d1, d2, d3; };
struct skepu_info { ulong base, n, w1, w2, w3, w4; };
// skepu::backend::SliceShape and metal::Chunking of the host
struct skepu_slice_shape { ulong d0, d1, d2, org, div, nl, e1, e2; };
struct skepu_chunking { ulong slices, chunks; };
// the pool of MapPool of one dimension
struct skepu_pool { ulong size, stride; };

// The state of a stream `steps` ahead: the affine step, composed with itself by squaring
static ulong skepu_jump(ulong state, ulong steps)
{
	const ulong mask = (1ul << 48) - 1;
	ulong a = 0x5DEECE66Dul, c = 11ul, total_a = 1, total_c = 0;
	for (ulong remaining = steps; remaining > 0; remaining >>= 1)
	{
		if (remaining & 1)
		{
			total_a = (a * total_a) & mask;
			total_c = (a * total_c + c) & mask;
		}
		c = (a * c + c) & mask;
		a = (a * a) & mask;
	}
	return (total_a * state + total_c) & mask;
}

namespace skepu {
	struct Index1D { size_t i; };
	struct Index2D { size_t row, col; };
	struct Index3D { size_t i, j, k; };
	struct Index4D { size_t i, j, k, l; };

	template<typename T> struct Vec
	{
		device T *data;
		size_t size;
		device T &operator[](size_t index) const { return data[index]; }
		device T &operator()(size_t index) const { return data[index]; }
	};

	template<typename T> struct Mat
	{
		device T *data;
		size_t rows, cols;
		device T &operator[](size_t index) const { return data[index]; }
		device T &operator()(size_t i, size_t j) const { return data[i * cols + j]; }
	};

	template<typename T> struct MatRow
	{
		device T *data;
		size_t cols;
		device T &operator[](size_t index) const { return data[index]; }
		device T &operator()(size_t index) const { return data[index]; }
	};

	template<typename T> struct MatCol
	{
		device T *data;
		size_t rows, cols;
		device T &operator[](size_t index) const { return data[index * cols]; }
		device T &operator()(size_t index) const { return data[index * cols]; }
	};

	template<typename T> struct Ten3
	{
		device T *data;
		size_t size_i, size_j, size_k, stride_1, stride_2;
		device T &operator[](size_t index) const { return data[index]; }
		device T &operator()(size_t i, size_t j, size_t k) const { return data[i * stride_1 + j * stride_2 + k]; }
	};

	template<typename T> struct Ten4
	{
		device T *data;
		size_t size_i, size_j, size_k, size_l, stride_1, stride_2, stride_3;
		device T &operator[](size_t index) const { return data[index]; }
		device T &operator()(size_t i, size_t j, size_t k, size_t l) const { return data[i * stride_1 + j * stride_2 + k * stride_3 + l]; }
	};

	// The slices of a container along its leading axes
	template<typename T> struct Slice1D
	{
		const device T *data;
		size_t size;
		T operator[](size_t i) const { return data[i]; }
		T operator()(size_t i) const { return data[i]; }
	};

	template<typename T> struct Slice2D
	{
		const device T *data;
		size_t size_i, size_j;
		T operator()(size_t i, size_t j) const { return data[i * size_j + j]; }
	};

	template<typename T> struct Slice3D
	{
		const device T *data;
		size_t size_i, size_j, size_k;
		T operator()(size_t i, size_t j, size_t k) const { return data[(i * size_j + j) * size_k + k]; }
	};

	// The random numbers of a user function: the generator of skepu::Random, linear congruential modulo 2^48. The stream of an element is ahead in the stream of the
	// call, so the values are those of the other backends.
	template<size_t GetCount = 0> struct Random
	{
		ulong m_state;
		Random() = default;
		Random(ulong state) { m_state = state; }
		uint get()
		{
			m_state = (m_state * 0x5DEECE66Dul + 11ul) & ((1ul << 48) - 1);
			return (uint)(m_state >> 17);
		}
		float getNormalized() { return (float)get() / 2147483648.0f; }
	};

	// The regions of MapOverlap and the pools of MapPool: an element at an index relative to the position of the result element in the input. A region applies the
	// edge handling, as its position can be outside the input; a pool is always inside.
	// Region1D is along a line of the input, a vector or a row or column of a matrix: the line starts at data, and pos is the position in it.
	template<typename T> struct Region1D
	{
		int oi;
		size_t stride;
		const device T *data;
		int pos;
		int size;
		int edge;
		T pad;

		T operator()(int i) const
		{
			const int ii = pos + i;
			switch (edge)
			{
			case 1: // cyclic
				return data[(size_t)(((ii % size) + size) % size) * stride];
			case 3: // pad
				if (0 <= ii && ii < size)
					return data[(size_t)ii * stride];
				return pad;
			case 2: // duplicate
				return data[(size_t)min(max(ii, 0), size - 1) * stride];
			default:
				return data[(size_t)ii * stride];
			}
		}
	};

	template<typename T> struct Region2D
	{
		int oi, oj;
		size_t size_i, size_j, stride;
		Index2D idx;
		const device T *data;
		int edge;
		T pad;

		// the expressions and types of the other backends: the unsigned arithmetic matters for an input smaller than the overlap
		T operator()(int i, int j) const
		{
			const int ii = (int)(idx.row + (size_t)i);
			const int jj = (int)(idx.col + (size_t)j);
			size_t offset;

			switch (edge)
			{
			case 1: // cyclic
				offset = ((ii + size_i) % size_i) * stride + ((jj + size_j) % size_j);
				return data[offset];
			case 3: // pad
				if ((0 <= ii && ii < size_i) && (0 <= jj && jj < size_j))
					return data[ii * stride + jj];
				return pad;
			case 2: // duplicate
				offset = min(max(ii, 0), (int)(size_i - 1)) * stride + min(max(jj, 0), (int)(size_j - 1));
				return data[offset];
			default:
				return data[ii * stride + jj];
			}
		}
	};

	// A 2D region over a tile in threadgroup memory, which holds the elements of the regions of a group, edge handling applied. y and x are the position of the
	// element in the tile. The user function reads within the overlap.
	template<typename T> struct TileRegion2D
	{
		int oi, oj;
		size_t size_i, size_j, stride;
		threadgroup T *tile;
		int width, y, x;

		T operator()(int i, int j) const
		{
			return tile[(y + i) * width + x + j];
		}
	};

	template<typename T> struct Pool1D
	{
		int si;
		size_t stride;
		const device T *data;

		T operator()(size_t i) const { return data[i * stride]; }
	};

	template<typename T> struct Pool2D
	{
		int si, sj;
		size_t stride;
		Index2D idx;
		const device T *data;

		T operator()(size_t i, size_t j) const
		{
			const int ii = (int)(idx.row + i);
			const int jj = (int)(idx.col + j);
			return data[ii * stride + jj];
		}
	};

	template<typename T> struct Region3D
	{
		int oi, oj, ok;
		size_t size_i, size_j, size_k;
		int stride1, stride2;
		Index3D idx;
		const device T *data;
		int edge;
		T pad;

		T operator()(int i, int j, int k) const
		{
			const int ii = (int)(idx.i + (size_t)i);
			const int jj = (int)(idx.j + (size_t)j);
			const int kk = (int)(idx.k + (size_t)k);
			size_t offset;

			switch (edge)
			{
			case 1: // cyclic
				offset = ((ii + size_i) % size_i) * stride1 + ((jj + size_j) % size_j) * stride2 + ((kk + size_k) % size_k);
				return data[offset];
			case 3: // pad
				if ((0 <= ii && ii < size_i) && (0 <= jj && jj < size_j) && (0 <= kk && kk < size_k))
					return data[ii * stride1 + jj * stride2 + kk];
				return pad;
			case 2: // duplicate
				offset = min(max(ii, 0), (int)(size_i - 1)) * stride1 + min(max(jj, 0), (int)(size_j - 1)) * stride2 + min(max(kk, 0), (int)(size_k - 1));
				return data[offset];
			default:
				return data[ii * stride1 + jj * stride2 + kk];
			}
		}
	};

	template<typename T> struct Region4D
	{
		int oi, oj, ok, ol;
		size_t size_i, size_j, size_k, size_l;
		size_t stride1, stride2, stride3;
		Index4D idx;
		const device T *data;
		int edge;
		T pad;

		T operator()(int i, int j, int k, int l) const
		{
			const int ii = (int)idx.i + i;
			const int jj = (int)idx.j + j;
			const int kk = (int)idx.k + k;
			const int ll = (int)idx.l + l;
			size_t offset;

			switch (edge)
			{
			case 1: // cyclic
				offset = ((ii + size_i) % size_i) * stride1 + ((jj + size_j) % size_j) * stride2 + ((kk + size_k) % size_k) * stride3 + ((ll + size_l) % size_l);
				return data[offset];
			case 3: // pad; an unsigned comparison checks both bounds
				if ((size_t)ii < size_i && (size_t)jj < size_j && (size_t)kk < size_k && (size_t)ll < size_l)
					return data[ii * stride1 + jj * stride2 + kk * stride3 + ll];
				return pad;
			case 2: // duplicate
				offset = min(max(ii, 0), (int)(size_i - 1)) * stride1 + min(max(jj, 0), (int)(size_j - 1)) * stride2 + min(max(kk, 0), (int)(size_k - 1)) * stride3
					+ min(max(ll, 0), (int)(size_l - 1));
				return data[offset];
			default:
				return data[ii * stride1 + jj * stride2 + kk * stride3 + ll];
			}
		}
	};

	template<typename T> struct Pool3D
	{
		int si, sj, sk;
		size_t stride1, stride2;
		Index3D idx;
		const device T *data;

		T operator()(int i, int j, int k) const
		{
			const int ii = (int)(idx.i + (size_t)i);
			const int jj = (int)(idx.j + (size_t)j);
			const int kk = (int)(idx.k + (size_t)k);
			return data[ii * stride1 + jj * stride2 + kk];
		}
	};

	template<typename T> struct Pool4D
	{
		int si, sj, sk, sl;
		size_t stride1, stride2, stride3;
		Index4D idx;
		const device T *data;

		T operator()(size_t i, size_t j, size_t k, size_t l) const
		{
			const int ii = (int)(idx.i + i);
			const int jj = (int)(idx.j + j);
			const int kk = (int)(idx.k + k);
			const int ll = (int)(idx.l + l);
			return data[ii * stride1 + jj * stride2 + kk * stride3 + ll];
		}
	};

	// more than one result: the first, then the rest
	template<typename... Ts> struct multiple;
	template<typename T> struct multiple<T>
	{
		T head;
		multiple() = default;
		multiple(T h): head(h) {}
		template<typename A> multiple(multiple<A> other): head(other.head) {}
	};
	template<typename T, typename U, typename... Ts> struct multiple<T, U, Ts...>
	{
		T head;
		multiple<U, Ts...> tail;
		multiple() = default;
		multiple(T h, U u, Ts... ts): head(h), tail(u, ts...) {}
		// ret(a, b) with other types than the declared ones converts each
		template<typename A, typename B, typename... As> multiple(multiple<A, B, As...> other): head(other.head), tail(other.tail) {}
	};
	template<typename... Ts> multiple<Ts...> ret(Ts... ts) { return multiple<Ts...>(ts...); }
}
)~~~";

	// ------------------------------
	// The user functions
	// ------------------------------

	// 2D region parameters are TileRegion2D: the tiled kernel of MapOverlap has a copy of the user function of its own
	bool gTiledRegions = false;

	std::string generateUserFunctionCode_MTL(UserFunction &Func, std::set<UserFunction *> &emitted, const std::vector<UserType *> &userTypes)
	{
		if (!emitted.insert(&Func).second)
			return "";

		std::stringstream SSFuncSource, SSParams;
		for (UserFunction *RefFunc : Func.ReferencedUFs)
			SSFuncSource << generateUserFunctionCode_MTL(*RefFunc, emitted, userTypes);

		bool first = true;
		auto next = [&] { if (!first) SSParams << ", "; first = false; };
		if (Func.indexed1D)      { next(); SSParams << "skepu::Index1D " << Func.indexParam->name; }
		else if (Func.indexed2D) { next(); SSParams << "skepu::Index2D " << Func.indexParam->name; }
		else if (Func.indexed3D) { next(); SSParams << "skepu::Index3D " << Func.indexParam->name; }
		else if (Func.indexed4D) { next(); SSParams << "skepu::Index4D " << Func.indexParam->name; }
		if (Func.randomParam)    { next(); SSParams << "thread skepu::Random<" << Func.randomParam->randomCount << "> &" << Func.randomParam->name; }
		if (Func.regionParam)
		{
			next();
			SSParams << "skepu::" << (isPoolRegion(Func) ? "Pool" : (gTiledRegions && regionDimensions(Func) == 2 ? "TileRegion" : "Region")) << regionDimensions(Func) << "D<" << metalTypeName(Func.regionParam->typeNameOpenCL(), userTypes) << "> " << Func.regionParam->name;
		}
		for (UserFunction::Param &param : Func.elwiseParams)
			{ next(); SSParams << metalTypeName(param.typeNameOpenCL(), userTypes) << " " << param.name; }
		for (UserFunction::RandomAccessParam &param : Func.anyContainerParams)
		{
			// the proxy of the container, by value, with the element type by its name in the kernel
			const char *proxy = "";
			switch (param.containerType)
			{
			case ContainerType::Vector:  proxy = "Vec"; break;
			case ContainerType::Matrix:  proxy = "Mat"; break;
			case ContainerType::MatRow:  proxy = "MatRow"; break;
			case ContainerType::MatCol:  proxy = "MatCol"; break;
			case ContainerType::Tensor3: proxy = "Ten3"; break;
			case ContainerType::Tensor4: proxy = "Ten4"; break;
			case ContainerType::Slice1D: proxy = "Slice1D"; break;
			case ContainerType::Slice2D: proxy = "Slice2D"; break;
			case ContainerType::Slice3D: proxy = "Slice3D"; break;
			default: break;
			}
			next();
			SSParams << (param.accessMode == AccessMode::Read ? "const " : "") << "skepu::" << proxy << "<" << metalTypeName(param.typeNameOpenCL(), userTypes) << "> " << param.name;
		}
		for (UserFunction::Param &param : Func.anyScalarParams)
			{ next(); SSParams << metalTypeName(param.typeNameOpenCL(), userTypes) << " " << param.name; }

		// the body as written, with the user functions that it calls and its types by their names in the kernel: long long is long
		const std::string transformedSource = openCLBuiltinTypeName(replaceReferencesToOtherUFs(Backend::Metal, Func, [] (UserFunction &UF) { return UF.uniqueName; }));

		// more than one result is a skepu::multiple of Metal, not the std::tuple that the type resolves to
		std::string returnType = metalTypeName(Func.returnTypeNameOpenCL(), userTypes);
		if (!Func.multipleReturnTypes.empty())
		{
			returnType = "skepu::multiple<";
			for (size_t k = 0; k < Func.multipleReturnTypes.size(); ++k)
				returnType += (k ? ", " : "") + metalTypeName(Func.multipleReturnTypes[k], userTypes);
			returnType += ">";
		}
		SSFuncSource << "static " << returnType << " " << Func.uniqueName << "(" << SSParams.str() << ")\n{";
		for (UserFunction::TemplateArgument &arg : Func.templateArguments)
			// the raw name of a complex type is only complex
			SSFuncSource << (arg.valueType.empty() ? "typedef " + (arg.resolvedTypeName.find("skepu::complex::complex<") != std::string::npos ? std::string("skepu_complex_float") : arg.rawTypeName) + " " + arg.paramName + ";\n" : arg.alias(false));
		for (auto &alias : Func.TypeAliases)
		{
			bool isTemplateArgument = false;
			for (UserFunction::TemplateArgument &arg : Func.templateArguments)
				isTemplateArgument = isTemplateArgument || arg.paramName == alias.first;
			if (!isTemplateArgument)
				SSFuncSource << "typedef " << alias.second << " " << alias.first << ";\n";
		}
		SSFuncSource << transformedSource << "\n}\n\n";
		return SSFuncSource.str();
	}

	// ------------------------------
	// The kernel function
	// ------------------------------

	// the member access of result k of a skepu::multiple
	std::string multipleMember(size_t k)
	{
		std::string member;
		for (size_t t = 0; t < k; ++t)
			member += ".tail";
		return member + ".head";
	}

	enum class Kind { Map, Pool, Pairs, PairsReduce, Overlap };   // Pool: MapPool of one dimension

	struct KernelPieces
	{
		std::string params;     // the parameters of the kernel after the results: ",\n\ttype name [[buffer(n)]]" each
		std::string prologue;   // what a thread sets up for an element: the index, the proxies
		std::string args;
		size_t nextSlot;        // the slot of the sizes of the call
	};

	KernelPieces kernelPieces(UserFunction &func, size_t firstSlot, const std::vector<UserType *> &userTypes, Kind kind = Kind::Map, bool tiled = false,
		SliceChoice slices = SliceChoice::Element, size_t firstStride = 0)
	{
		KernelPieces pieces;
		std::stringstream params, prologue, args;
		size_t slot = firstSlot;
		bool first = true;
		auto arg = [&] (const std::string &text) { if (!first) args << ", "; first = false; args << text; };

		// The element is skepu_i for a Map, skepu_i and skepu_j for a pair. Its number in the random stream is its position in the order of the other backends: by rows,
		// or by columns for a reduction of columns.
		if (kind == Kind::Map || kind == Kind::Pool)
		{
			prologue << "const ulong skepu_global = skepu_info.base + skepu_i;\nconst ulong skepu_stream = skepu_i;\n";
			if (func.indexed1D)
			{
				prologue << "skepu::Index1D skepu_index = { skepu_global };\n";
				arg("skepu_index");
			}
			else if (func.indexed2D)
			{
				prologue << "skepu::Index2D skepu_index = { skepu_global / skepu_info.w2, skepu_global % skepu_info.w2 };\n";
				arg("skepu_index");
			}
			else if (func.indexed3D)
			{
				prologue << "const ulong skepu_ci = skepu_global / (skepu_info.w2 * skepu_info.w3), skepu_rest = skepu_global % (skepu_info.w2 * skepu_info.w3);\n"
					<< "skepu::Index3D skepu_index = { skepu_ci, skepu_rest / skepu_info.w3, skepu_rest % skepu_info.w3 };\n";
				arg("skepu_index");
			}
			else if (func.indexed4D)
			{
				prologue << "const ulong skepu_ci = skepu_global / (skepu_info.w2 * skepu_info.w3 * skepu_info.w4), skepu_rest1 = skepu_global % (skepu_info.w2 * skepu_info.w3 * skepu_info.w4);\n"
					<< "const ulong skepu_cj = skepu_rest1 / (skepu_info.w3 * skepu_info.w4), skepu_rest2 = skepu_rest1 % (skepu_info.w3 * skepu_info.w4);\n"
					<< "skepu::Index4D skepu_index = { skepu_ci, skepu_cj, skepu_rest2 / skepu_info.w4, skepu_rest2 % skepu_info.w4 };\n";
				arg("skepu_index");
			}
		}
		else if (kind == Kind::Overlap)
		{
			// the kernel defines the indices of the result element as longs; its number in the random stream is its rank among the computed elements, in the order of the
			// loops of the other backends
			static const char *names[4] = {"skepu_i", "skepu_j", "skepu_k", "skepu_l"};
			const size_t dimensions = regionDimensions(func);
			std::string rank = std::string("(") + names[0] + " - skepu_ov.first[0])";
			for (size_t d = 1; d < dimensions; ++d)
				rank = "(" + rank + " * skepu_ov.computed[" + std::to_string(d) + "] + (" + names[d] + " - skepu_ov.first[" + std::to_string(d) + "]))";
			// one dimension: line by line, along each line
			if (dimensions == 1)
				rank = "(skepu_line * skepu_ov.computed[1] + (skepu_pos - skepu_ov.first[1]))";
			prologue << "const ulong skepu_stream = (ulong)" << rank << ";\n";
			if (dimensions == 1 && func.indexed1D)
			{
				prologue << "skepu::Index1D skepu_index = { (ulong)(skepu_pos + skepu_ov.origin) };\n";
				arg("skepu_index");
			}
			if (func.indexed2D || func.indexed3D || func.indexed4D)
			{
				prologue << "skepu::Index" << dimensions << "D skepu_index = { (ulong)(skepu_i + skepu_ov.origin)";
				for (size_t d = 1; d < dimensions; ++d)
					prologue << ", (ulong)" << names[d];
				prologue << " };\n";
				arg("skepu_index");
			}
		}
		else
		{
			prologue << "const ulong skepu_row = skepu_info.base + skepu_i, skepu_col = skepu_j;\n";
			if (kind == Kind::Pairs)
				prologue << "const ulong skepu_stream = skepu_i * skepu_info.w2 + skepu_j;\n";
			else
				prologue << "const ulong skepu_stream = skepu_info.w3 != 0 ? skepu_j * skepu_info.w1 + skepu_i : skepu_i * skepu_info.w2 + skepu_j;\n";
			if (func.indexed2D)
			{
				prologue << "skepu::Index2D skepu_index = { skepu_row, skepu_col };\n";
				arg("skepu_index");
			}
		}

		if (func.randomParam)
		{
			// ahead of the stream of the call by the element number times the uses of an element
			prologue << "skepu::Random<" << func.randomParam->randomCount << "> skepu_random(skepu_jump(skepu_random_state, skepu_stream * " << func.randomParam->randomCount << "));\n";
			arg("skepu_random");
		}

		if (kind == Kind::Pool)
		{
			prologue << "skepu::Pool1D<" << metalTypeName(func.regionParam->typeNameOpenCL(), userTypes)
				<< "> skepu_region = { (int)skepu_pool.size, 1, skepu_input + (ulong)skepu_i * skepu_pool.stride };\n";
			arg("skepu_region");
		}

		// the region of the element, see skepu_overlap
		if (kind == Kind::Overlap && func.regionParam)
		{
			static const char *names[4] = {"skepu_i", "skepu_j", "skepu_k", "skepu_l"};
			const std::string element = metalTypeName(func.regionParam->typeNameOpenCL(), userTypes);
			const size_t dimensions = regionDimensions(func);
			const std::string n = std::to_string(dimensions);

			if (dimensions == 1)
			{
				// the line and the position: see createMapOverlapKernelProgram_MTL
				prologue << "skepu::Region1D<" << element << "> skepu_region = { skepu_overlap_of(0, (int)skepu_ov.overlap[1]), (size_t)skepu_ov.stride[3], skepu_input + (ulong)(skepu_line * skepu_ov.stride[2]), "
					<< "(int)(skepu_pos + skepu_ov.offset[1]), (int)skepu_ov.in[1], skepu_edge((int)skepu_ov.edge), skepu_pad };\n";
				arg("skepu_region");
			}
			else
			{
			// the position of the element in the input: index times stride, plus offset. The host sets the offset, so that this matches the backends that add it before the
			// multiplication.
			std::string position = "skepu::Index" + n + "D{ ";
			for (size_t d = 0; d < dimensions; ++d)
				position += std::string(d ? ", " : "") + "(size_t)((ulong)" + names[d] + " * (ulong)skepu_ov.stride[" + std::to_string(d) + "] + (ulong)skepu_ov.offset[" + std::to_string(d) + "])";
			position += " }";

			// the strides of the input: the sizes of the later dimensions
			std::vector<std::string> strides;
			for (size_t d = 0; d + 1 < dimensions; ++d)
			{
				std::string product = "skepu_ov.in[" + std::to_string(dimensions - 1) + "]";
				for (size_t e = d + 1; e + 1 < dimensions; ++e)
					product += " * skepu_ov.in[" + std::to_string(e) + "]";
				strides.push_back(product);
			}

			std::string overlaps;
			for (size_t d = 0; d < dimensions; ++d)
				overlaps += std::string(d ? ", " : "") + "skepu_overlap_of(" + std::to_string(d) + ", (int)skepu_ov.overlap[" + std::to_string(d) + "])";
			std::string sizes;
			for (size_t d = 0; d < dimensions; ++d)
				sizes += std::string(d ? ", " : "") + "(size_t)skepu_ov.in[" + std::to_string(d) + "]";

 			if (tiled && dimensions == 2)
			{
				// see the tiled kernel in createMapOverlapKernelProgram_MTL
				prologue << "skepu::TileRegion2D<" << element << "> skepu_region = { skepu_overlap_of(0, (int)skepu_ov.overlap[0]), skepu_overlap_of(1, (int)skepu_ov.overlap[1]), "
					<< "(size_t)skepu_ov.in[0], (size_t)skepu_ov.in[1], (size_t)skepu_ov.in[1], skepu_tile, skepu_tile_width, (int)skepu_lid.y + skepu_overlap_of(0, (int)skepu_ov.overlap[0]), "
					<< "(int)skepu_lid.x + skepu_overlap_of(1, (int)skepu_ov.overlap[1]) };\n";
			}
			else if (isPoolRegion(func))
			{
				prologue << "skepu::Pool" << n << "D<" << element << "> skepu_region = { " << overlaps;
				for (const std::string &stride : strides)
					prologue << ", (size_t)(" << stride << ")";
				prologue << ", " << position << ", skepu_input };\n";
			}
			else
			{
				prologue << "skepu::Region" << n << "D<" << element << "> skepu_region = { " << overlaps << ", " << sizes;
				// strides: one for a matrix, two ints for three dimensions, three size_t for four
				if (dimensions == 2)
					prologue << ", (size_t)(skepu_ov.in[1])";
				else if (dimensions == 3)
					prologue << ", (int)(" << strides[0] << "), (int)(" << strides[1] << ")";
				else
					prologue << ", (size_t)(" << strides[0] << "), (size_t)(" << strides[1] << "), (size_t)(" << strides[2] << ")";
				prologue << ", " << position << ", skepu_input, skepu_edge((int)skepu_ov.edge), skepu_pad };\n";
			}
			arg("skepu_region");
			}
		}

		size_t elwiseNumber = 0;
		for (UserFunction::Param &param : func.elwiseParams)
		{
			params << ",\n\tconst device " << metalTypeName(param.typeNameOpenCL(), userTypes) << " *" << param.name << " [[buffer(" << slot++ << ")]]";
			// a pair takes the elements of the vertical vectors, indexed by the row, then those of the horizontal ones, by the column
			const bool horizontal = kind != Kind::Map && elwiseNumber >= func.Varity;
			if (kind == Kind::Map)
				arg(param.name + "[(long)skepu_i * skepu_strides.s[" + std::to_string(firstStride + elwiseNumber) + "]]");
			else
				arg(param.name + (horizontal ? "[skepu_j]" : "[skepu_i]"));
			++elwiseNumber;
		}

		size_t any = 0;
		for (UserFunction::RandomAccessParam &param : func.anyContainerParams)
		{
			const std::string type = metalTypeName(param.typeNameOpenCL(), userTypes);
			const std::string data = "skepu_data_" + std::to_string(any), dims = "skepu_dims_" + std::to_string(any);
			const int rank = sliceRank(param.containerType);
			params << ",\n\t" << (rank ? "const " : "") << "device " << type << " *" << data << " [[buffer(" << slot++ << ")]]"
				<< ",\n\tconstant " << (rank ? "skepu_slice_shape" : "skepu_dims") << " &" << dims << " [[buffer(" << slot++ << ")]]";
			switch (param.containerType)
			{
			case ContainerType::Vector:
				prologue << "skepu::Vec<" << type << "> " << param.name << " = { " << data << ", " << dims << ".d0 };\n";
				break;
			case ContainerType::Matrix:
				prologue << "skepu::Mat<" << type << "> " << param.name << " = { " << data << ", " << dims << ".d0, " << dims << ".d1 };\n";
				break;
			case ContainerType::MatRow:
				// the row of the element: its number divided by the width of the result, 1 for a vector. d2 is the first row of the matrix, for a part of a distributed
				// matrix.
				prologue << "skepu::MatRow<" << type << "> " << param.name << " = { " << data << " + (("
					<< (kind == Kind::Map || kind == Kind::Pool ? "skepu_global / skepu_info.w2" : "skepu_row") << ") - " << dims << ".d2) * " << dims << ".d1, " << dims << ".d1 };\n";
				break;
			case ContainerType::MatCol:
				// the column of the element: its number modulo the number of columns
				prologue << "skepu::MatCol<" << type << "> " << param.name << " = { " << data << " + ("
					<< (kind == Kind::Map || kind == Kind::Pool ? "skepu_global % " + dims + ".d1" : std::string("skepu_col")) << "), " << dims << ".d0, " << dims << ".d1 };\n";
				break;
			case ContainerType::Tensor3:
				prologue << "skepu::Ten3<" << type << "> " << param.name << " = { " << data << ", " << dims << ".d0, " << dims << ".d1, " << dims << ".d2, "
					<< dims << ".d1 * " << dims << ".d2, " << dims << ".d2 };\n";
				break;
			case ContainerType::Tensor4:
				prologue << "skepu::Ten4<" << type << "> " << param.name << " = { " << data << ", " << dims << ".d0, " << dims << ".d1, " << dims << ".d2, " << dims << ".d3, "
					<< dims << ".d1 * " << dims << ".d2 * " << dims << ".d3, " << dims << ".d2 * " << dims << ".d3, " << dims << ".d3 };\n";
				break;
			case ContainerType::Slice1D:
			case ContainerType::Slice2D:
			case ContainerType::Slice3D:
			{
				const std::string number = slices == SliceChoice::LocalNumber ? "skepu_r" : "skepu_global";
				const SliceSelection slice = selectSlice(func, param, slices, number, [&](const std::string &member) { return dims + "." + member; });
				prologue << slice.declaration << "skepu::Slice" << rank << "D<" << type << "> " << param.name << " = { " << data << " + " << slice.offset;
				for (int d = 0; d < rank; ++d)
					prologue << ", " << dims << ".d" << d;
				prologue << " };\n";
				break;
			}
			default:
				break;
			}
			arg(param.name);
			++any;
		}

		for (UserFunction::Param &param : func.anyScalarParams)
		{
			params << ",\n\tconstant " << metalTypeName(param.typeNameOpenCL(), userTypes) << " &" << param.name << " [[buffer(" << slot++ << ")]]";
			arg(param.name);
		}

		if (func.randomParam)
			params << ",\n\tconstant ulong &skepu_random_state [[buffer(" << slot++ << ")]]";

		pieces.params = params.str();
		pieces.prologue = prologue.str();
		pieces.args = args.str();
		pieces.nextSlot = slot;
		return pieces;
	}

	// Overrides the configuration arguments of each kernel with function constants, over a copy of the argument, and adds the line that specialization_mtl.h reads.
	// As specializationOf_CL, the integers that SkePU passes, not the values of the program.
	std::string specializableKernels_MTL(const std::string &source)
	{
		// the integer fields of the structs of MetalPrelude, in order
		static const std::map<std::string, std::vector<std::string>> structs = []
		{
			std::map<std::string, std::vector<std::string>> result = {
				{"skepu_info", {"base", "n", "w1", "w2", "w3", "w4"}},
				{"skepu_dims", {"d0", "d1", "d2", "d3"}},
				{"skepu_slice_shape", {"d0", "d1", "d2", "org", "div", "nl", "e1", "e2"}},
				{"skepu_chunking", {"slices", "chunks"}},
				{"skepu_pool", {"size", "stride"}}};
			std::vector<std::string> &overlap = result["skepu_overlap"];
			auto array = [&overlap] (const char *name) { for (int d = 0; d < 4; ++d) overlap.push_back(std::string(name) + "[" + std::to_string(d) + "]"); };
			for (const char *name : {"out", "in", "first", "offset", "stride", "overlap"})
				array(name);
			overlap.insert(overlap.end(), {"edge", "parity", "origin"});
			array("computed");
			return result;
		}();
		static const std::map<std::string, size_t> integers = {{"uint", 4}, {"int", 4}, {"ulong", 8}, {"long", 8}};
		static const std::regex argument("constant (\\w+) &(skepu_\\w+) \\[\\[buffer\\((\\d+)\\)\\]\\]");
		static const std::string keyword = "kernel void ";

		std::set<size_t> constants;
		std::string markers, result;
		size_t copied = 0, firstKernel = std::string::npos;
		for (size_t at = source.find(keyword); at != std::string::npos; at = source.find(keyword, at + 1))
		{
			const size_t open = source.find('(', at);
			size_t close = open + 1;
			for (int depth = 1; close < source.size() && depth > 0; ++close)
				depth += source[close] == '(' ? 1 : source[close] == ')' ? -1 : 0;
			const size_t body = source.find("{\n", close);
			if (open == std::string::npos || body == std::string::npos)
				break;

			const std::string name = source.substr(at + keyword.size(), open - at - keyword.size());
			std::string parameters = source.substr(open, close - open), rewritten, declarations, marker;
			std::smatch match;
			while (std::regex_search(parameters, match, argument))
			{
				const std::string type = match[1], variable = match[2];
				const size_t buffer = std::stoul(match[3]);
				std::vector<std::string> strides;
				if (type.rfind("skepu_strides_", 0) == 0)
					for (size_t s = 0; s < std::stoul(type.substr(std::string("skepu_strides_").size())); ++s)
						strides.push_back("s[" + std::to_string(s) + "]");
				const auto named = structs.find(type);
				const std::vector<std::string> *fields = !strides.empty() ? &strides : named != structs.end() ? &named->second : nullptr;
				const auto integer = integers.find(type);
				// element values of the library: the pad of an overlap, the start of a reduction or scan, the random state
				const bool value = variable == "skepu_pad" || variable == "skepu_initial" || variable == "skepu_random_state" || variable.rfind("skepu_start", 0) == 0;
				if (value || (!fields && integer == integers.end()))
				{
					rewritten += match.prefix().str() + match.str();
					parameters = match.suffix().str();
					continue;
				}

				const size_t words = fields ? fields->size() : 1;
				const size_t first = 1000 + 64 * buffer;
				declarations += "\t" + type + " " + variable + " = " + variable + "_arg;\n";
				for (size_t w = 0; w < words; ++w)
				{
					const std::string constant = "skepu_constant_" + std::to_string(first + w);
					const std::string member = fields ? "." + (*fields)[w] : "";
					const std::string cast = type == "skepu_overlap" || !strides.empty() ? "(long)" : fields ? "" : "(" + type + ")";
					declarations += "\tif (is_function_constant_defined(" + constant + ")) " + variable + member + " = " + cast + constant + ";\n";
					constants.insert(first + w);
				}
				marker += " " + std::to_string(buffer) + ":" + std::to_string(words) + ":" + std::to_string(fields ? 8 : integer->second) + ":" + std::to_string(first);
				rewritten += match.prefix().str() + "constant " + type + " &" + variable + "_arg [[buffer(" + std::to_string(buffer) + ")]]";
				parameters = match.suffix().str();
			}
			rewritten += parameters;

			if (marker.empty())
				continue;
			if (firstKernel == std::string::npos)
				firstKernel = at;
			markers += "//skepu-specialize " + name + marker + "\n";
			result += source.substr(copied, open - copied) + rewritten + source.substr(close, body + 2 - close) + declarations;
			copied = body + 2;
		}
		if (markers.empty())
			return source;
		result += source.substr(copied);

		std::string declared = markers;
		for (size_t constant : constants)
			declared += "constant ulong skepu_constant_" + std::to_string(constant) + " [[function_constant(" + std::to_string(constant) + ")]];\n";
		return result.insert(firstKernel, declared);
	}

	void writeKernelType(const std::string &dir, const std::string &name, const std::string &source, const std::vector<std::string> &moreEntries = {},
		const std::string &tiledSource = "", const std::string &tiledEntry = "")
	{
		std::ofstream out {dir + "/" + name + "_mtl_source.inl"};
		out << "struct MetalKernel_" << name << "\n{\n"
			<< "\tstatic const char *entry() { return \"" << name << "\"; }\n";
		for (size_t k = 0; k < moreEntries.size(); ++k)
			out << "\tstatic const char *entry" << (k + 1) << "() { return \"" << moreEntries[k] << "\"; }\n";
		if (!tiledSource.empty())
			out << "\tstatic const char *tiled_entry() { return \"" << tiledEntry << "\"; }\n"
				<< "\tstatic const char *tiled_source() { return R\"###(" << specializableKernels_MTL(tiledSource) << ")###\"; }\n";
		out << "\tstatic const char *source() { return R\"###(" << specializableKernels_MTL(source) << ")###\"; }\n"
			<< "};\n\n"
			<< "struct MetalKernelSet_" << name;
		if (GenCL)
			out << " : public CLWrapperClass_" << (OpenCLKernelOfMetalKernel.empty() ? name : OpenCLKernelOfMetalKernel);
		out << "\n{\n\tusing Metal = MetalKernel_" << name << ";\n};\n";
	}

	// A user function with variants for the backends, VARIANT_CPU and others, has none for Metal
	bool hasVariants(const std::string &code)
	{
		return code.find("VARIANT_") != std::string::npos;
	}

	void rejectPrintf(UserFunction &func, std::set<UserFunction *> &seen)
	{
		if (!seen.insert(&func).second)
			return;
		if (func.printfCall.isValid())
			SkePUAbort("A user function calls printf, which the Metal backend does not support: " + func.printfCall.printToString(GlobalRewriter.getSourceMgr()));
		for (UserFunction *ref : func.ReferencedUFs)
			rejectPrintf(*ref, seen);
	}

	std::string userFunctions(const std::vector<UserType *> &userTypes, UserFunction &first, UserFunction *second = nullptr)
	{
		std::set<UserFunction *> emitted;
		std::string code = generateUserFunctionCode_MTL(first, emitted, userTypes);
		if (second)
			code += generateUserFunctionCode_MTL(*second, emitted, userTypes);
		ClassOperators operators(userTypes);
		std::set<UserFunction *> seen;
		addClassOperators(first, operators, seen);
		if (second)
			addClassOperators(*second, operators, seen);
		// a function with variants has no Metal kernel, and may call printf on the host
		if (!hasVariants(code))
		{
			std::set<UserFunction *> checked;
			rejectPrintf(first, checked);
			if (second)
				rejectPrintf(*second, checked);
		}
		return userTypeDefinitions(userTypes, operators) + "namespace skepu_user {\n" + code + "}\n";
	}

	std::string userConstants()
	{
		std::stringstream out;
		for (auto pair : UserConstants)
			out << "#define " << pair.second->name << " (" << pair.second->definition << ") // " << pair.second->typeName << "\n";
		return out.str();
	}
}


// ------------------------------
// Map
// ------------------------------

std::string createMapKernelProgram_MTL(SkeletonInstance &instance, UserFunction &mapFunc, std::string dir)
{
	if (!metalSupportsFunction(mapFunc, true))
		return "";
	const size_t results = std::max<size_t>(1, mapFunc.multipleReturnTypes.size());
	if (bufferCount(mapFunc, results) + 1 > maxBuffers)
		return "";

	std::stringstream name;
	name << instance << "_" << transformToCXXIdentifier(ResultName) << "_MapKernel_" << mapFunc.uniqueName << "_arity_" << mapFunc.Varity;
	const std::string kernelName = name.str();

	const std::vector<UserType *> userTypes = userTypesOf(mapFunc);
	KernelPieces pieces = kernelPieces(mapFunc, results, userTypes, Kind::Map, false, SliceChoice::Element, results);
	const size_t strides = results + mapFunc.elwiseParams.size();

	std::stringstream kernel;
	kernel << stridesDeclaration(strides) << "\nkernel void " << kernelName << "(";
	if (mapFunc.multipleReturnTypes.empty())
		kernel << "\n\tdevice " << metalTypeName(mapFunc.returnTypeNameOpenCL(), userTypes) << " *skepu_output_0 [[buffer(0)]]";
	else
		for (size_t k = 0; k < results; ++k)
			kernel << (k ? "," : "") << "\n\tdevice " << metalTypeName(mapFunc.multipleReturnTypes[k], userTypes) << " *skepu_output_" << k << " [[buffer(" << k << ")]]";
	kernel << pieces.params << ",\n\tconstant skepu_info &skepu_info [[buffer(" << pieces.nextSlot << ")]]" << stridesParameter(strides, pieces.nextSlot + 1)
		<< ",\n\tuint skepu_i [[thread_position_in_grid]])\n{\n" << pieces.prologue;
	if (mapFunc.multipleReturnTypes.empty())
		kernel << "skepu_output_0[(long)skepu_i * skepu_strides.s[0]] = skepu_user::" << mapFunc.uniqueName << "(" << pieces.args << ");\n";
	else
	{
		kernel << "const auto skepu_result = skepu_user::" << mapFunc.uniqueName << "(" << pieces.args << ");\n";
		for (size_t k = 0; k < results; ++k)
			kernel << "skepu_output_" << k << "[(long)skepu_i * skepu_strides.s[" << k << "]] = skepu_result" << multipleMember(k) << ";\n";
	}
	kernel << "}\n";

	const std::string code = userFunctions(userTypes, mapFunc);
	if (hasVariants(code))
		return "";
	writeKernelType(dir, kernelName, std::string(MetalPrelude) + userConstants() + code + kernel.str());
	return kernelName;
}


// ------------------------------
// MapPool of one dimension
// ------------------------------

// a thread for each element of the result, with its window of the input, see mappool_1d_mtl.inl
std::string createMapPool1DKernelProgram_MTL(SkeletonInstance &instance, UserFunction &func, std::string dir)
{
	if (!metalSupportsFunction(func) || regionDimensions(func) != 1 || func.indexed2D || func.indexed3D || func.indexed4D)
		return "";
	const size_t results = std::max<size_t>(1, func.multipleReturnTypes.size());
	if (bufferCount(func, results) + 3 > maxBuffers)
		return "";

	const std::string kernelName = instance + "_" + transformToCXXIdentifier(ResultName) + "_MapPool1DKernel_" + func.uniqueName;
	const std::vector<UserType *> userTypes = userTypesOf(func);
	KernelPieces pieces = kernelPieces(func, results + 1, userTypes, Kind::Pool);

	std::stringstream kernel;
	kernel << "\nkernel void " << kernelName << "(";
	for (size_t k = 0; k < results; ++k)
		kernel << (k ? "," : "") << "\n\tdevice " << metalTypeName(func.multipleReturnTypes.empty() ? func.returnTypeNameOpenCL() : func.multipleReturnTypes[k], userTypes)
			<< " *skepu_output_" << k << " [[buffer(" << k << ")]]";
	kernel << ",\n\tconst device " << metalTypeName(func.regionParam->typeNameOpenCL(), userTypes) << " *skepu_input [[buffer(" << results << ")]]" << pieces.params
		<< ",\n\tconstant skepu_info &skepu_info [[buffer(" << pieces.nextSlot << ")]],\n\tconstant skepu_pool &skepu_pool [[buffer(" << (pieces.nextSlot + 1) << ")]],\n"
		<< "\tuint skepu_i [[thread_position_in_grid]])\n{\n" << pieces.prologue
		<< "const auto skepu_result = skepu_user::" << func.uniqueName << "(" << pieces.args << ");\n";
	for (size_t k = 0; k < results; ++k)
	{
		kernel << "skepu_output_" << k << "[skepu_i] = skepu_result" << (func.multipleReturnTypes.empty() ? "" : multipleMember(k)) << ";\n";
	}
	kernel << "}\n";

	const std::string code = userFunctions(userTypes, func);
	if (hasVariants(code))
		return "";
	writeKernelType(dir, kernelName, std::string(MetalPrelude) + userConstants() + code + kernel.str());
	return kernelName;
}


// ------------------------------
// MapReduce
// ------------------------------

// The types of the results of a user function, which the containers of the results have
static std::vector<std::string> resultTypes(UserFunction &func, const std::vector<UserType *> &userTypes)
{
	std::vector<std::string> types;
	for (const std::string &type : func.multipleReturnTypes)
		types.push_back(metalTypeName(type, userTypes));
	if (types.empty())
		types.push_back(metalTypeName(func.returnTypeNameOpenCL(), userTypes));
	return types;
}

// The values that a reduction accumulates: for several results of the map, each is reduced on its own, in its type
static std::vector<std::string> reducedTypes(UserFunction &mapFunc, UserFunction &reduceFunc, const std::vector<UserType *> &userTypes)
{
	return resultTypes(mapFunc.multipleReturnTypes.empty() ? reduceFunc : mapFunc, userTypes);
}

// Maps the element and takes it into skepu_result_k, which the first element of the thread sets
static std::string mapAndAccumulate(UserFunction &mapFunc, UserFunction &reduceFunc, const std::vector<std::string> &types, const std::string &args)
{
	const bool multiple = !mapFunc.multipleReturnTypes.empty();
	std::stringstream code;
	if (multiple)
		code << "\t\t\tconst auto skepu_mapped = skepu_user::" << mapFunc.uniqueName << "(" << args << ");\n";
	else
		code << "\t\t\tconst " << types[0] << " skepu_mapped = skepu_user::" << mapFunc.uniqueName << "(" << args << ");\n";
	for (size_t k = 0; k < types.size(); ++k)
	{
		const std::string result = "skepu_result_" + std::to_string(k), mapped = "skepu_mapped" + (multiple ? multipleMember(k) : "");
		code << "\t\t\t" << result << " = skepu_first ? " << mapped << " : (" << types[k] << ")skepu_user::" << reduceFunc.uniqueName << "(" << result << ", " << mapped << ");\n";
	}
	code << "\t\t\tskepu_first = false;\n";
	return code.str();
}

// Reduces skepu_shared_k of the first skepu_valid threads of the group into its first element
static std::string reduceThreadgroup(UserFunction &reduceFunc, size_t results)
{
	std::stringstream code;
	code << "\tfor (uint skepu_s = skepu_group_size / 2; skepu_s > 0; skepu_s >>= 1)\n\t{\n"
		<< "\t\tif (skepu_lid < skepu_s && skepu_lid + skepu_s < skepu_valid)\n\t\t{\n";
	for (size_t k = 0; k < results; ++k)
		code << "\t\t\tskepu_shared_" << k << "[skepu_lid] = skepu_user::" << reduceFunc.uniqueName << "(skepu_shared_" << k << "[skepu_lid], skepu_shared_" << k << "[skepu_lid + skepu_s]);\n";
	code << "\t\t}\n\t\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\t}\n";
	return code.str();
}

// A reduction over slices into containers: a thread for each element of the outputs and chunk reduces every chunks-th slice, and a second kernel combines the
// chunks of each element and the start value, see PartialMTL
static std::string partialReductionKernels(const std::string &name, UserFunction &mapFunc, UserFunction &reduceFunc, const std::vector<UserType *> &userTypes)
{
	// accumulated in the types of the outputs, as on the CPU
	const std::vector<std::string> types = resultTypes(mapFunc, userTypes);
	const size_t results = types.size();
	std::vector<std::string> parts;
	for (size_t k = 0; k < results; ++k)
		parts.push_back(mapFunc.multipleReturnTypes.empty() ? "skepu_mapped" : "skepu_mapped" + multipleMember(k));
	const std::string reduce = "skepu_user::" + reduceFunc.uniqueName;
	KernelPieces pieces = kernelPieces(mapFunc, results, userTypes, Kind::Map, false, SliceChoice::LocalNumber);

	std::stringstream kernel;
	kernel << "\nkernel void " << name << "_partial(";
	for (size_t k = 0; k < results; ++k)
		kernel << (k ? "," : "") << "\n\tdevice " << types[k] << " *skepu_partials_" << k << " [[buffer(" << k << ")]]";
	kernel << pieces.params << ",\n\tconstant skepu_info &skepu_info [[buffer(" << pieces.nextSlot << ")]],\n\tconstant skepu_chunking &skepu_chunking [[buffer("
		<< (pieces.nextSlot + 1) << ")]]" << stridesParameter(mapFunc.elwiseParams.size(), pieces.nextSlot + 2) << ",\n\tuint2 skepu_gid [[thread_position_in_grid]])\n{\n"
		<< "\tconst ulong skepu_i = skepu_gid.x, skepu_c = skepu_gid.y;\n";
	for (size_t k = 0; k < results; ++k)
		kernel << "\t" << types[k] << " skepu_result_" << k << ";\n";
	kernel << "\tfor (ulong skepu_r = skepu_c; skepu_r < skepu_chunking.slices; skepu_r += skepu_chunking.chunks)\n\t{\n" << pieces.prologue
		<< "\t\tconst auto skepu_mapped = skepu_user::" << mapFunc.uniqueName << "(" << pieces.args << ");\n";
	for (size_t k = 0; k < results; ++k)
		kernel << "\t\tif (skepu_r == skepu_c) skepu_result_" << k << " = " << parts[k] << ";\n\t\telse skepu_result_" << k << " = " << reduce << "(skepu_result_" << k << ", " << parts[k] << ");\n";
	kernel << "\t}\n";
	for (size_t k = 0; k < results; ++k)
		kernel << "\tskepu_partials_" << k << "[skepu_c * skepu_info.n + skepu_i] = skepu_result_" << k << ";\n";
	kernel << "}\n";

	kernel << "\nkernel void " << name << "_combine(";
	for (size_t k = 0; k < results; ++k)
		kernel << (k ? "," : "") << "\n\tconst device " << types[k] << " *skepu_partials_" << k << " [[buffer(" << k << ")]]";
	for (size_t k = 0; k < results; ++k)
		kernel << ",\n\tdevice " << types[k] << " *skepu_output_" << k << " [[buffer(" << (results + k) << ")]]";
	kernel << ",\n\tconstant ulong &skepu_total [[buffer(" << 2 * results << ")]],\n\tconstant ulong &skepu_chunks [[buffer(" << 2 * results + 1 << ")]],"
		<< "\n\tconstant uint &skepu_use_start [[buffer(" << 2 * results + 2 << ")]]";
	for (size_t k = 0; k < results; ++k)
		kernel << ",\n\tconstant " << types[k] << " &skepu_start_" << k << " [[buffer(" << 2 * results + 3 + k << ")]]";
	kernel << ",\n\tuint skepu_o [[thread_position_in_grid]])\n{\n";
	for (size_t k = 0; k < results; ++k)
	{
		const std::string result = "skepu_result_" + std::to_string(k), partials = "skepu_partials_" + std::to_string(k);
		kernel << "\t" << types[k] << " " << result << " = " << partials << "[skepu_o];\n"
			<< "\tif (skepu_use_start != 0)\n\t\t" << result << " = " << reduce << "(skepu_start_" << k << ", " << result << ");\n"
			<< "\tfor (ulong skepu_c = 1; skepu_c < skepu_chunks; ++skepu_c)\n\t\t" << result << " = " << reduce << "(" << result << ", " << partials << "[skepu_c * skepu_total + skepu_o]);\n"
			<< "\tskepu_output_" << k << "[skepu_o] = " << result << ";\n";
	}
	kernel << "}\n";
	return kernel.str();
}


// Threadgroups reduce the mapped elements to partial results, which the host reduces. A thread takes the elements from its index in strides of the grid size; a
// group reduces in a tree the threads that have elements.
std::string createMapReduceKernelProgram_MTL(SkeletonInstance &instance, UserFunction &mapFunc, UserFunction &reduceFunc, std::string dir, std::string clKernelName)
{
	if (!metalSupportsFunction(mapFunc, true) || !metalSupportsFunction(reduceFunc))
		return "";
	if (reduceFunc.elwiseParams.size() + reduceFunc.anyScalarParams.size() != 2 || !reduceFunc.anyContainerParams.empty())
		return "";
	const bool partial = mapFunc.reducesIntoContainers();
	const size_t results = std::max<size_t>(1, mapFunc.multipleReturnTypes.size());
	if (bufferCount(mapFunc, results) + 1 > maxBuffers)
		return "";
	if (partial)
	{
		for (UserFunction::RandomAccessParam &param : mapFunc.anyContainerParams)
			if (param.containerType == ContainerType::MatRow || param.containerType == ContainerType::MatCol)
				return "";
		// the chunking is one more argument, and the combine kernel has three for each result
		if (mapFunc.randomParam || bufferCount(mapFunc, results) + 2 > maxBuffers || 3 * results + 3 > maxBuffers)
			return "";
	}

	std::string kernelName = clKernelName;
	if (kernelName.empty())
	{
		std::stringstream name;
		name << instance << "_" << transformToCXXIdentifier(ResultName) << "_MapReduceKernel_" << mapFunc.uniqueName << "_" << reduceFunc.uniqueName << "_arity_" << mapFunc.Varity << "uid_" << GlobalSkeletonIndex++;
		kernelName = name.str();
	}

	const std::vector<UserType *> userTypes = userTypesOf(mapFunc, &reduceFunc);

	std::stringstream kernel;
	kernel << stridesDeclaration(mapFunc.elwiseParams.size());
	// the reduction into one value; a call with slices can also reduce into containers
	const std::vector<std::string> types = reducedTypes(mapFunc, reduceFunc, userTypes);
	KernelPieces pieces = kernelPieces(mapFunc, results, userTypes, Kind::Map, false, SliceChoice::Number);
	kernel << "\nkernel void " << kernelName << "(";
	for (size_t k = 0; k < results; ++k)
		kernel << (k ? "," : "") << "\n\tdevice " << types[k] << " *skepu_partial_" << k << " [[buffer(" << k << ")]]";
	kernel << pieces.params << ",\n\tconstant skepu_info &skepu_info [[buffer(" << pieces.nextSlot << ")]]" << stridesParameter(mapFunc.elwiseParams.size(), pieces.nextSlot + 1);
	for (size_t k = 0; k < results; ++k)
		kernel << ",\n\tthreadgroup " << types[k] << " *skepu_shared_" << k << " [[threadgroup(" << k << ")]]";
	kernel << ",\n\tuint skepu_gid [[thread_position_in_grid]], uint skepu_lid [[thread_position_in_threadgroup]], uint skepu_group [[threadgroup_position_in_grid]],\n"
		<< "\tuint skepu_threads [[threads_per_grid]], uint skepu_group_size [[threads_per_threadgroup]])\n{\n"
		<< "\tif (skepu_gid < skepu_info.n)\n\t{\n";
	for (size_t k = 0; k < results; ++k)
		kernel << "\t\t" << types[k] << " skepu_result_" << k << ";\n";
	kernel << "\t\tbool skepu_first = true;\n"
		<< "\t\tfor (ulong skepu_i = skepu_gid; skepu_i < skepu_info.n; skepu_i += skepu_threads)\n\t\t{\n"
		<< pieces.prologue << mapAndAccumulate(mapFunc, reduceFunc, types, pieces.args) << "\t\t}\n";
	for (size_t k = 0; k < results; ++k)
		kernel << "\t\tskepu_shared_" << k << "[skepu_lid] = skepu_result_" << k << ";\n";
	kernel << "\t}\n\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\n"
		<< "\tconst uint skepu_active = (uint)min((ulong)skepu_threads, skepu_info.n);\n"
		<< "\tconst uint skepu_valid = min(skepu_group_size, skepu_active > skepu_group * skepu_group_size ? skepu_active - skepu_group * skepu_group_size : 0u);\n"
		<< reduceThreadgroup(reduceFunc, results)
		<< "\tif (skepu_lid == 0)\n\t{\n";
	for (size_t k = 0; k < results; ++k)
		kernel << "\t\tskepu_partial_" << k << "[skepu_group] = skepu_shared_" << k << "[0];\n";
	kernel << "\t}\n}\n";
	std::vector<std::string> partialEntries;
	if (partial)
	{
		partialEntries = {kernelName + "_partial", kernelName + "_combine"};
		kernel << partialReductionKernels(kernelName, mapFunc, reduceFunc, userTypes);
	}

	const std::string code = userFunctions(userTypes, mapFunc, &reduceFunc);
	if (hasVariants(code))
		return "";
	writeKernelType(dir, kernelName, std::string(MetalPrelude) + userConstants() + code + kernel.str(), partialEntries);
	return kernelName;
}


// ------------------------------
// Reduce of a vector
// ------------------------------

// see reduce_mtl.inl
static const char *ReduceKernelTemplate_MTL = R"~~~(
kernel void {{KERNEL_NAME}}(const device {{TYPE}} *skepu_input [[buffer(0)]], device {{TYPE}} *skepu_partial [[buffer(1)]], constant uint &skepu_n [[buffer(2)]],
	threadgroup {{TYPE}} *skepu_shared [[threadgroup(0)]],
	uint skepu_gid [[thread_position_in_grid]], uint skepu_lid [[thread_position_in_threadgroup]], uint skepu_group [[threadgroup_position_in_grid]],
	uint skepu_threads [[threads_per_grid]], uint skepu_group_size [[threads_per_threadgroup]])
{
	if (skepu_gid < skepu_n)
	{
		{{TYPE}} skepu_result = skepu_input[skepu_gid];
		for (uint skepu_i = skepu_gid + skepu_threads; skepu_i < skepu_n; skepu_i += skepu_threads)
			skepu_result = skepu_user::{{FUNCTION_NAME}}(skepu_result, skepu_input[skepu_i]);
		skepu_shared[skepu_lid] = skepu_result;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint skepu_active = min(skepu_threads, skepu_n);
	const uint skepu_valid = min(skepu_group_size, skepu_active > skepu_group * skepu_group_size ? skepu_active - skepu_group * skepu_group_size : 0u);
	for (uint skepu_s = skepu_group_size / 2; skepu_s > 0; skepu_s >>= 1)
	{
		if (skepu_lid < skepu_s && skepu_lid + skepu_s < skepu_valid)
			skepu_shared[skepu_lid] = skepu_user::{{FUNCTION_NAME}}(skepu_shared[skepu_lid], skepu_shared[skepu_lid + skepu_s]);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (skepu_lid == 0)
		skepu_partial[skepu_group] = skepu_shared[0];
}
)~~~";

// The rows or columns of a matrix reduced to a vector, a threadgroup each
static const char *ReduceAxisKernelTemplate_MTL = R"~~~(
kernel void {{KERNEL_NAME}}(const device {{TYPE}} *skepu_input [[buffer(0)]], device {{TYPE}} *skepu_output [[buffer(1)]], constant ulong &skepu_rows [[buffer(2)]],
	constant ulong &skepu_cols [[buffer(3)]], constant uint &skepu_columns [[buffer(4)]], threadgroup {{TYPE}} *skepu_shared [[threadgroup(0)]],
	uint skepu_out [[threadgroup_position_in_grid]], uint skepu_lid [[thread_position_in_threadgroup]], uint skepu_group_size [[threads_per_threadgroup]])
{
	const ulong skepu_length = skepu_columns != 0 ? skepu_rows : skepu_cols;
	if (skepu_lid < skepu_length)
	{
		{{TYPE}} skepu_result = skepu_columns != 0 ? skepu_input[skepu_lid * skepu_cols + skepu_out] : skepu_input[(ulong)skepu_out * skepu_cols + skepu_lid];
		for (ulong skepu_t = skepu_lid + skepu_group_size; skepu_t < skepu_length; skepu_t += skepu_group_size)
			skepu_result = skepu_user::{{FUNCTION_NAME}}(skepu_result, skepu_columns != 0 ? skepu_input[skepu_t * skepu_cols + skepu_out] : skepu_input[(ulong)skepu_out * skepu_cols + skepu_t]);
		skepu_shared[skepu_lid] = skepu_result;
	}
	threadgroup_barrier(mem_flags::mem_threadgroup);

	const uint skepu_valid = (uint)min((ulong)skepu_group_size, skepu_length);
	for (uint skepu_s = skepu_group_size / 2; skepu_s > 0; skepu_s >>= 1)
	{
		if (skepu_lid < skepu_s && skepu_lid + skepu_s < skepu_valid)
			skepu_shared[skepu_lid] = skepu_user::{{FUNCTION_NAME}}(skepu_shared[skepu_lid], skepu_shared[skepu_lid + skepu_s]);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (skepu_lid == 0)
		skepu_output[skepu_out] = skepu_shared[0];
}
)~~~";

static std::string reduceKernels(const std::string &name, const std::string &type, const std::string &function, bool axis)
{
	std::string kernels = templateString(ReduceKernelTemplate_MTL, {{"{{KERNEL_NAME}}", name}, {"{{TYPE}}", type}, {"{{FUNCTION_NAME}}", function}});
	if (axis)
		kernels += templateString(ReduceAxisKernelTemplate_MTL, {{"{{KERNEL_NAME}}", name + "_axis"}, {"{{TYPE}}", type}, {"{{FUNCTION_NAME}}", function}});
	return kernels;
}

std::string createReduce1DKernelProgram_MTL(SkeletonInstance &instance, UserFunction &reduceFunc, std::string dir)
{
	// the two arguments of the operator are scalars to the tool
	if (!metalSupportsFunction(reduceFunc) || reduceFunc.elwiseParams.size() + reduceFunc.anyScalarParams.size() != 2 || !reduceFunc.anyContainerParams.empty() || reduceFunc.randomParam)
		return "";

	const std::string kernelName = instance + "_" + transformToCXXIdentifier(ResultName) + "_ReduceKernel_" + reduceFunc.uniqueName;
	const std::vector<UserType *> userTypes = userTypesOf(reduceFunc);
	const std::string kernel = reduceKernels(kernelName, metalTypeName(reduceFunc.returnTypeNameOpenCL(), userTypes), reduceFunc.uniqueName, true);

	const std::string code = userFunctions(userTypes, reduceFunc);
	if (hasVariants(code))
		return "";
	writeKernelType(dir, kernelName, std::string(MetalPrelude) + userConstants() + code + kernel, {kernelName + "_axis"});
	return kernelName;
}

// Reduction by rows, then columns: both kernels of the first function and the vector kernel of the second
std::string createReduce2DKernelProgram_MTL(SkeletonInstance &instance, UserFunction &rowFunc, UserFunction &colFunc, std::string dir)
{
	for (UserFunction *func : {&rowFunc, &colFunc})
		if (!metalSupportsFunction(*func) || func->elwiseParams.size() + func->anyScalarParams.size() != 2 || !func->anyContainerParams.empty() || func->randomParam)
			return "";

	const std::string kernelName = instance + "_" + transformToCXXIdentifier(ResultName) + "_ReduceKernel_" + rowFunc.uniqueName + "_" + colFunc.uniqueName;
	const std::vector<UserType *> userTypes = userTypesOf(rowFunc, &colFunc);
	const std::string kernel = reduceKernels(kernelName, metalTypeName(rowFunc.returnTypeNameOpenCL(), userTypes), rowFunc.uniqueName, true)
		+ reduceKernels(kernelName + "_col", metalTypeName(colFunc.returnTypeNameOpenCL(), userTypes), colFunc.uniqueName, false);

	const std::string code = userFunctions(userTypes, rowFunc, &colFunc);
	if (hasVariants(code))
		return "";
	writeKernelType(dir, kernelName, std::string(MetalPrelude) + userConstants() + code + kernel, {kernelName + "_axis", kernelName + "_col"});
	return kernelName;
}


// ------------------------------
// MapPairs
// ------------------------------

// A thread for each pair, in a grid of the columns by the rows of the result matrices, whose width can exceed the horizontal size. In place, the result is added
// to the element.
std::string createMapPairsKernelProgram_MTL(SkeletonInstance &instance, UserFunction &func, std::string dir)
{
	if (!metalSupportsFunction(func) || func.indexed1D || func.indexed3D || func.indexed4D)
		return "";
	const size_t results = std::max<size_t>(1, func.multipleReturnTypes.size());
	if (bufferCount(func, results) > maxBuffers)
		return "";

	const std::string kernelName = instance + "_" + transformToCXXIdentifier(ResultName) + "_MapPairsKernel_" + func.uniqueName + "_Varity_" + std::to_string(func.Varity) + "_Harity_" + std::to_string(func.Harity);
	const std::vector<UserType *> userTypes = userTypesOf(func);
	KernelPieces pieces = kernelPieces(func, results, userTypes, Kind::Pairs);

	std::vector<std::string> types;
	if (func.multipleReturnTypes.empty())
		types.push_back(metalTypeName(func.returnTypeNameOpenCL(), userTypes));
	else
		for (const std::string &type : func.multipleReturnTypes)
			types.push_back(metalTypeName(type, userTypes));

	std::stringstream kernel;
	kernel << "\nkernel void " << kernelName << "(";
	for (size_t k = 0; k < results; ++k)
		kernel << (k ? "," : "") << "\n\tdevice " << types[k] << " *skepu_output_" << k << " [[buffer(" << k << ")]]";
	kernel << pieces.params << ",\n\tconstant skepu_info &skepu_info [[buffer(" << pieces.nextSlot << ")]],\n\tuint2 skepu_gid [[thread_position_in_grid]])\n{\n"
		<< "const ulong skepu_i = skepu_gid.y, skepu_j = skepu_gid.x;\n" << pieces.prologue
		<< "const ulong skepu_cell = skepu_i * skepu_info.w3 + skepu_j;\n"
		<< "const auto skepu_result = skepu_user::" << func.uniqueName << "(" << pieces.args << ");\n";
	for (size_t k = 0; k < results; ++k)
	{
		std::string value = "skepu_result";
		if (!func.multipleReturnTypes.empty())
		{
			for (size_t t = 0; t < k; ++t)
				value += ".tail";
			value += ".head";
		}
		// in place adds to the element, for arithmetic types
		if (isMetalScalarType(types[k]))
			kernel << "skepu_output_" << k << "[skepu_cell] = skepu_info.w4 != 0 ? skepu_output_" << k << "[skepu_cell] + " << value << " : " << value << ";\n";
		else
			kernel << "skepu_output_" << k << "[skepu_cell] = " << value << ";\n";
	}
	kernel << "}\n";

	const std::string code = userFunctions(userTypes, func);
	if (hasVariants(code))
		return "";
	writeKernelType(dir, kernelName, std::string(MetalPrelude) + userConstants() + code + kernel.str());
	return kernelName;
}


// ------------------------------
// MapPairsReduce
// ------------------------------

// see mappairsreduce_mtl.inl
std::string createMapPairsReduceKernelProgram_MTL(SkeletonInstance &instance, UserFunction &mapFunc, UserFunction &reduceFunc, std::string dir)
{
	if (!metalSupportsFunction(mapFunc) || !metalSupportsFunction(reduceFunc) || mapFunc.indexed1D || mapFunc.indexed3D || mapFunc.indexed4D)
		return "";
	if (reduceFunc.elwiseParams.size() + reduceFunc.anyScalarParams.size() != 2 || !reduceFunc.anyContainerParams.empty() || reduceFunc.randomParam)
		return "";
	// a reduced pair takes the containers of random access whole, not the row or column of an element
	for (UserFunction::RandomAccessParam &param : mapFunc.anyContainerParams)
		if (param.containerType == ContainerType::MatRow || param.containerType == ContainerType::MatCol)
			return "";
	const size_t results = std::max<size_t>(1, mapFunc.multipleReturnTypes.size());
	// a start value for each result
	if (bufferCount(mapFunc, results) + results > maxBuffers)
		return "";

	const std::string kernelName = instance + "_" + transformToCXXIdentifier(ResultName) + "_MapPairsReduceKernel_" + mapFunc.uniqueName + "_Varity_" + std::to_string(mapFunc.Varity) + "_Harity_" + std::to_string(mapFunc.Harity);
	const std::vector<UserType *> userTypes = userTypesOf(mapFunc, &reduceFunc);
	const std::vector<std::string> types = reducedTypes(mapFunc, reduceFunc, userTypes), outputs = resultTypes(mapFunc, userTypes);
	KernelPieces pieces = kernelPieces(mapFunc, results, userTypes, Kind::PairsReduce);
	const size_t startSlot = pieces.nextSlot;

	std::stringstream kernel;
	kernel << "\nkernel void " << kernelName << "(";
	for (size_t k = 0; k < results; ++k)
		kernel << (k ? "," : "") << "\n\tdevice " << outputs[k] << " *skepu_output_" << k << " [[buffer(" << k << ")]]";
	kernel << pieces.params;
	for (size_t k = 0; k < results; ++k)
		kernel << ",\n\tconstant " << types[k] << " &skepu_start_" << k << " [[buffer(" << (startSlot + k) << ")]]";
	kernel << ",\n\tconstant skepu_info &skepu_info [[buffer(" << (startSlot + results) << ")]]";
	for (size_t k = 0; k < results; ++k)
		kernel << ",\n\tthreadgroup " << types[k] << " *skepu_shared_" << k << " [[threadgroup(" << k << ")]]";
	kernel << ",\n\tuint skepu_result_number [[threadgroup_position_in_grid]], uint skepu_lid [[thread_position_in_threadgroup]], uint skepu_group_size [[threads_per_threadgroup]])\n{\n"
		<< "\tconst bool skepu_by_columns = skepu_info.w3 != 0;\n"
		<< "\tconst ulong skepu_length = skepu_by_columns ? skepu_info.w1 : skepu_info.w2;\n"
		<< "\tif (skepu_lid < skepu_length)\n\t{\n";
	for (size_t k = 0; k < results; ++k)
		kernel << "\t\t" << types[k] << " skepu_result_" << k << ";\n";
	kernel << "\t\tbool skepu_first = true;\n"
		<< "\t\tfor (ulong skepu_t = skepu_lid; skepu_t < skepu_length; skepu_t += skepu_group_size)\n\t\t{\n"
		<< "\t\t\tconst ulong skepu_i = skepu_by_columns ? skepu_t : (ulong)skepu_result_number, skepu_j = skepu_by_columns ? (ulong)skepu_result_number : skepu_t;\n"
		<< pieces.prologue << mapAndAccumulate(mapFunc, reduceFunc, types, pieces.args) << "\t\t}\n";
	for (size_t k = 0; k < results; ++k)
		kernel << "\t\tskepu_shared_" << k << "[skepu_lid] = skepu_result_" << k << ";\n";
	kernel << "\t}\n\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n\n"
		<< "\tconst uint skepu_valid = (uint)min((ulong)skepu_group_size, skepu_length);\n"
		<< reduceThreadgroup(reduceFunc, results)
		<< "\tif (skepu_lid == 0)\n\t{\n";
	for (size_t k = 0; k < results; ++k)
	{
		const std::string shared = "skepu_shared_" + std::to_string(k) + "[0]";
		kernel << "\t\tif (skepu_info.w4 != 0)\n\t\t\tskepu_output_" << k << "[skepu_result_number] = skepu_user::" << reduceFunc.uniqueName << "(skepu_start_" << k << ", " << shared << ");\n"
			<< "\t\telse\n\t\t\tskepu_output_" << k << "[skepu_result_number] = " << shared << ";\n";
	}
	kernel << "\t}\n}\n";

	const std::string code = userFunctions(userTypes, mapFunc, &reduceFunc);
	if (hasVariants(code))
		return "";
	writeKernelType(dir, kernelName, std::string(MetalPrelude) + userConstants() + code + kernel.str());
	return kernelName;
}


// ------------------------------
// MapOverlap and MapPool of two to four dimensions
// ------------------------------

// A thread for each computed element of the result, with its region of the input or its pool window: a grid of columns by rows in two dimensions, a linear index
// that the kernel decomposes in more. An update pass computes one parity. The arguments: see mapoverlap_2d_mtl.inl.
std::string createMapOverlapKernelProgram_MTL(SkeletonInstance &instance, UserFunction &func, std::string dir)
{
	const size_t dimensions = regionDimensions(func);
	if (!metalSupportsFunction(func) || dimensions < 1)
		return "";
	if ((func.indexed1D && dimensions != 1) || (func.indexed2D && dimensions != 2) || (func.indexed3D && dimensions != 3) || (func.indexed4D && dimensions != 4))
		return "";
	// a region takes the containers of random access whole
	for (UserFunction::RandomAccessParam &param : func.anyContainerParams)
		if (param.containerType == ContainerType::MatRow || param.containerType == ContainerType::MatCol)
			return "";
	const size_t results = std::max<size_t>(1, func.multipleReturnTypes.size());
	if (results + 1 + 2 * func.anyContainerParams.size() + func.anyScalarParams.size() + (func.randomParam ? 1 : 0) + 2 > maxBuffers)
		return "";

	const std::string kernelName = instance + "_" + transformToCXXIdentifier(ResultName) + "_Overlap" + std::to_string(dimensions) + "DKernel_" + func.uniqueName;
	const std::vector<UserType *> userTypes = userTypesOf(func);
	const std::string element = metalTypeName(func.regionParam->typeNameOpenCL(), userTypes);
	std::vector<std::string> types;
	if (func.multipleReturnTypes.empty())
		types.push_back(metalTypeName(func.returnTypeNameOpenCL(), userTypes));
	else
		for (const std::string &type : func.multipleReturnTypes)
			types.push_back(metalTypeName(type, userTypes));

	// `tiled` is the variant for 2D regions in which a threadgroup loads its part of the input, edge handling applied, into threadgroup memory and reads the regions
	// from it: many threads use each element. The host passes the length of the tile.
	auto buildKernel = [&] (bool tiled, const std::string &name) -> std::string
	{
		KernelPieces pieces = kernelPieces(func, results + 1, userTypes, Kind::Overlap, tiled);
		static const char *names[4] = {"skepu_i", "skepu_j", "skepu_k", "skepu_l"};
		std::stringstream kernel;
		kernel << "\nkernel void " << name << "(";
		for (size_t k = 0; k < results; ++k)
			kernel << (k ? "," : "") << "\n\tdevice " << types[k] << " *skepu_output_" << k << " [[buffer(" << k << ")]]";
		kernel << ",\n\tconst device " << element << " *skepu_input [[buffer(" << results << ")]]" << pieces.params
			<< ",\n\tconstant " << element << " &skepu_pad [[buffer(" << pieces.nextSlot << ")]]"
			<< ",\n\tconstant skepu_overlap &skepu_ov [[buffer(" << (pieces.nextSlot + 1) << ")]],\n\t";
		if (tiled)
		{
			// all threads of a group load the tile, also those outside the computed part
			kernel << "threadgroup " << element << " *skepu_tile [[threadgroup(0)]],\n\tuint2 skepu_gid [[thread_position_in_grid]], uint2 skepu_lid [[thread_position_in_threadgroup]], "
				<< "uint2 skepu_group [[threadgroup_position_in_grid]],\n\tuint2 skepu_threads [[threads_per_threadgroup]], uint2 skepu_nominal [[dispatch_threads_per_threadgroup]])\n{\n"
				<< "const int skepu_o0 = skepu_overlap_of(0, (int)skepu_ov.overlap[0]), skepu_o1 = skepu_overlap_of(1, (int)skepu_ov.overlap[1]);\n"
				<< "const int skepu_tile_width = (int)skepu_nominal.x + 2 * skepu_o1, skepu_tile_height = (int)skepu_nominal.y + 2 * skepu_o0;\n"
				// the position in the input of the first element of the tile
				<< "const long skepu_row0 = (long)skepu_group.y * (long)skepu_nominal.y + skepu_ov.first[0] + skepu_ov.offset[0] - skepu_o0;\n"
				<< "const long skepu_col0 = (long)skepu_group.x * (long)skepu_nominal.x + skepu_ov.first[1] + skepu_ov.offset[1] - skepu_o1;\n"
				<< "{\n\tskepu::Region2D<" << element << "> skepu_loader = { 0, 0, (size_t)skepu_ov.in[0], (size_t)skepu_ov.in[1], (size_t)skepu_ov.in[1], skepu::Index2D{ 0, 0 }, skepu_input, "
				<< "skepu_edge((int)skepu_ov.edge), skepu_pad };\n"
				<< "\tconst bool skepu_inside = skepu_edge((int)skepu_ov.edge) == 0;\n"
				<< "\tfor (int skepu_e = (int)(skepu_lid.y * skepu_threads.x + skepu_lid.x); skepu_e < skepu_tile_width * skepu_tile_height; skepu_e += (int)(skepu_threads.x * skepu_threads.y))\n\t{\n"
				<< "\t\tlong skepu_r = skepu_row0 + skepu_e / skepu_tile_width, skepu_c = skepu_col0 + skepu_e % skepu_tile_width;\n"
				// without edge handling, tile elements outside the input are only for threads that do not compute, and are not read
				<< "\t\tif (skepu_inside)\n\t\t{\n\t\t\tskepu_r = min(max(skepu_r, 0L), skepu_ov.in[0] - 1);\n\t\t\tskepu_c = min(max(skepu_c, 0L), skepu_ov.in[1] - 1);\n\t\t}\n"
				<< "\t\tskepu_tile[skepu_e] = skepu_loader((int)skepu_r, (int)skepu_c);\n\t}\n}\n"
				<< "threadgroup_barrier(mem_flags::mem_threadgroup);\n"
				<< "const long skepu_i = (long)skepu_gid.y + skepu_ov.first[0], skepu_j = (long)skepu_gid.x + skepu_ov.first[1];\n";
		}
		else if (dimensions == 1)
			// a grid of the positions along the line by the lines
			kernel << "uint2 skepu_gid [[thread_position_in_grid]])\n{\n"
				<< "const long skepu_pos = (long)skepu_gid.x + skepu_ov.first[1], skepu_line = (long)skepu_gid.y;\n";
		else if (dimensions == 2)
			kernel << "uint2 skepu_gid [[thread_position_in_grid]])\n{\n"
				<< "const long skepu_i = (long)skepu_gid.y + skepu_ov.first[0], skepu_j = (long)skepu_gid.x + skepu_ov.first[1];\n";
		else
		{
			// the thread index, decomposed from the last dimension into a position in the computed part
			kernel << "uint skepu_gid [[thread_position_in_grid]])\n{\nulong skepu_rest = skepu_gid;\n";
			for (size_t d = dimensions; d-- > 0; )
			{
				const std::string axis = std::to_string(d);
				if (d == 0)
					kernel << "const long " << names[d] << " = (long)skepu_rest + skepu_ov.first[0];\n";
				else
					kernel << "const long " << names[d] << " = (long)(skepu_rest % (ulong)skepu_ov.computed[" << axis << "]) + skepu_ov.first[" << axis << "];\nskepu_rest /= (ulong)skepu_ov.computed[" << axis << "];\n";
			}
		}
		// the parity of the sum of the indices, or of the position along the line
		kernel << "if (skepu_ov.parity >= 0 && ((" << (dimensions == 1 ? "skepu_pos" : names[0]);
		for (size_t d = 1; d < dimensions; ++d)
			kernel << " + " << names[d];
		kernel << ") % 2) != skepu_ov.parity)\n\treturn;\n";
		if (tiled)
			kernel << "if (skepu_i >= skepu_ov.first[0] + skepu_ov.computed[0] || skepu_j >= skepu_ov.first[1] + skepu_ov.computed[1])\n\treturn;\n";
		kernel << pieces.prologue << "const auto skepu_result = skepu_user::" << func.uniqueName << "(" << pieces.args << ");\n";

		// the index of a result element: the last dimension is the fastest
		std::string cell = names[0];
		for (size_t d = 1; d < dimensions; ++d)
			cell = "(" + cell + ") * skepu_ov.out[" + std::to_string(d) + "] + " + names[d];
		if (dimensions == 1)
			cell = "skepu_line * skepu_ov.stride[0] + skepu_pos * skepu_ov.stride[1]";
		for (size_t k = 0; k < results; ++k)
		{
			std::string value = "skepu_result";
			if (!func.multipleReturnTypes.empty())
			{
				for (size_t t = 0; t < k; ++t)
					value += ".tail";
				value += ".head";
			}
			kernel << "skepu_output_" << k << "[" << cell << "] = " << value << ";\n";
		}
		kernel << "}\n";
		return kernel.str();
	};

	const std::string code = userFunctions(userTypes, func);
	if (hasVariants(code))
		return "";

	// the tiled kernel has a source of its own, with its copy of the user function, so a failed build leaves the other kernel
	std::string tiledSource, tiledName;
	if (dimensions == 2 && !isPoolRegion(func))
	{
		tiledName = kernelName + "_tiled";
		gTiledRegions = true;
		const std::string tiledCode = userFunctions(userTypes, func);
		gTiledRegions = false;
		tiledSource = std::string(MetalPrelude) + userConstants() + tiledCode + buildKernel(true, tiledName);
	}
	writeKernelType(dir, kernelName, std::string(MetalPrelude) + userConstants() + code + buildKernel(false, kernelName), {}, tiledSource, tiledName);
	return kernelName;
}


// ------------------------------
// Scan
// ------------------------------

// see scan_mtl.inl. A group scans in steps of doubling distance, which needs only an associative operator: the operands stay in element order.
static const char *ScanKernelTemplate_MTL = R"~~~(
kernel void {{KERNEL_NAME}}(const device {{TYPE}} *skepu_input [[buffer(0)]], device {{TYPE}} *skepu_block [[buffer(1)]], device {{TYPE}} *skepu_sums [[buffer(2)]],
	constant ulong &skepu_n [[buffer(3)]], threadgroup {{TYPE}} *skepu_shared [[threadgroup(0)]],
	uint skepu_gid [[thread_position_in_grid]], uint skepu_lid [[thread_position_in_threadgroup]], uint skepu_group [[threadgroup_position_in_grid]],
	uint skepu_group_size [[threads_per_threadgroup]])
{
	const bool skepu_valid = skepu_gid < skepu_n;
	if (skepu_valid)
		skepu_shared[skepu_lid] = skepu_input[skepu_gid];
	threadgroup_barrier(mem_flags::mem_threadgroup);
	for (uint skepu_offset = 1; skepu_offset < skepu_group_size; skepu_offset <<= 1)
	{
		{{TYPE}} skepu_other;
		const bool skepu_take = skepu_valid && skepu_lid >= skepu_offset;
		if (skepu_take)
			skepu_other = skepu_shared[skepu_lid - skepu_offset];
		threadgroup_barrier(mem_flags::mem_threadgroup);
		if (skepu_take)
			skepu_shared[skepu_lid] = skepu_user::{{FUNCTION_NAME}}(skepu_other, skepu_shared[skepu_lid]);
		threadgroup_barrier(mem_flags::mem_threadgroup);
	}
	if (skepu_valid)
	{
		skepu_block[skepu_gid] = skepu_shared[skepu_lid];
		if (skepu_lid + 1 == skepu_group_size || skepu_gid + 1 == skepu_n)
			skepu_sums[skepu_group] = skepu_shared[skepu_lid];
	}
}

static {{TYPE}} skepu_scan_inclusive(const device {{TYPE}} *block, const device {{TYPE}} *sums, ulong j, ulong group_size)
{
	const ulong b = j / group_size;
	return b == 0 ? block[j] : skepu_user::{{FUNCTION_NAME}}(sums[b - 1], block[j]);
}

kernel void {{KERNEL_NAME}}_add(const device {{TYPE}} *skepu_block [[buffer(0)]], const device {{TYPE}} *skepu_sums [[buffer(1)]], device {{TYPE}} *skepu_output [[buffer(2)]],
	constant ulong &skepu_n [[buffer(3)]], constant {{TYPE}} &skepu_initial [[buffer(4)]], constant uint &skepu_exclusive [[buffer(5)]],
	uint skepu_gid [[thread_position_in_grid]], uint skepu_group_size [[dispatch_threads_per_threadgroup]])
{
	if (skepu_gid >= skepu_n)
		return;
	if (skepu_exclusive == 0)
		skepu_output[skepu_gid] = skepu_scan_inclusive(skepu_block, skepu_sums, skepu_gid, skepu_group_size);
	else if (skepu_gid == 0)
		skepu_output[skepu_gid] = skepu_initial;
	else
		skepu_output[skepu_gid] = skepu_user::{{FUNCTION_NAME}}(skepu_initial, skepu_scan_inclusive(skepu_block, skepu_sums, skepu_gid - 1, skepu_group_size));
}
)~~~";

std::string createScanKernelProgram_MTL(SkeletonInstance &instance, UserFunction &scanFunc, std::string dir)
{
	if (!metalSupportsFunction(scanFunc) || scanFunc.elwiseParams.size() + scanFunc.anyScalarParams.size() != 2 || !scanFunc.anyContainerParams.empty() || scanFunc.randomParam)
		return "";

	const std::string kernelName = instance + "_" + transformToCXXIdentifier(ResultName) + "_ScanKernel_" + scanFunc.uniqueName;
	const std::vector<UserType *> userTypes = userTypesOf(scanFunc);
	const std::string kernel = templateString(ScanKernelTemplate_MTL,
	{
		{"{{KERNEL_NAME}}",   kernelName},
		{"{{TYPE}}",          metalTypeName(scanFunc.returnTypeNameOpenCL(), userTypes)},
		{"{{FUNCTION_NAME}}", scanFunc.uniqueName}
	});

	const std::string code = userFunctions(userTypes, scanFunc);
	if (hasVariants(code))
		return "";
	writeKernelType(dir, kernelName, std::string(MetalPrelude) + userConstants() + code + kernel, {kernelName + "_add"});
	return kernelName;
}
