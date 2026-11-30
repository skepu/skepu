#include "code_gen_cl.h"

IndexCodeGen indexInitHelper_CU(UserFunction &uf)
{
	IndexCodeGen res;
	res.dim = 0;
	
	if (uf.indexed1D || uf.indexed2D || uf.indexed3D || uf.indexed4D)
	{
		res.mapFuncParam = "skepu_index";
		res.hasIndex = true;
	}
	
	if (uf.indexed1D)
	{
		res.dim = 1;
		res.indexInit = "skepu::Index1D skepu_index;\nskepu_index.i = skepu_base + skepu_i;";
	}
	else if (uf.indexed2D)
	{
		res.dim = 2;
		res.indexInit = "skepu::Index2D skepu_index;\nskepu_index.row = (skepu_base + skepu_i) / skepu_w2;\nskepu_index.col = (skepu_base + skepu_i) % skepu_w2;";
	}
	else if (uf.indexed3D)
	{
		res.dim = 3;
		res.indexInit = R"~~~(
			skepu::Index3D skepu_index;
			size_t skepu_cindex = skepu_base + skepu_i;
			skepu_index.i = skepu_cindex / (skepu_w2 * skepu_w3);
			skepu_cindex = skepu_cindex % (skepu_w2 * skepu_w3);
			skepu_index.j = skepu_cindex / (skepu_w3);
			skepu_index.k = skepu_cindex % (skepu_w3);
	)~~~";
	}
	else if (uf.indexed4D)
	{
		res.dim = 4;
		res.indexInit = R"~~~(
			skepu::Index4D skepu_index;
			size_t skepu_cindex = skepu_base + skepu_i;
			skepu_index.i = skepu_cindex / (skepu_w2 * skepu_w3 * skepu_w4);
			skepu_cindex = skepu_cindex % (skepu_w2 * skepu_w3 * skepu_w4);
			skepu_index.j = skepu_cindex / (skepu_w3 * skepu_w4);
			skepu_cindex = skepu_cindex % (skepu_w3 * skepu_w4);
			skepu_index.k = skepu_cindex / (skepu_w4);
			skepu_index.l = skepu_cindex % (skepu_w4);
	)~~~";
	}
	
	return res;
}






RandomAccessAndScalarsResult handleRandomAccessAndUniforms_CU(
	UserFunction &func,
	std::stringstream& SSMapFuncArgs,
	std::stringstream& SSKernelParamList,
	bool &first,
	bool elementIndexIsLinear,
	std::string const &rowNumber,
	std::string const &colNumber,
	SliceChoice slices
)
{
	RandomAccessAndScalarsResult res;
	std::stringstream SSProxiesInit, SSProxiesUpdate;
	
	// Random-access data
	for (UserFunction::RandomAccessParam& param : func.anyContainerParams)
	{
		if (!first) { SSMapFuncArgs << ", "; }
		const bool isSlice = param.containerType == ContainerType::Slice1D || param.containerType == ContainerType::Slice2D || param.containerType == ContainerType::Slice3D;
		// a slice is a proxy with the fields that select it (skepu::backend::SliceArg_CU), and its data is that of the slice that the kernel has
		const std::string proxy = isSlice ? param.name + ".slice" : param.name;
		SSKernelParamList << (isSlice ? "skepu::backend::SliceArg_CU<" + param.unqualifiedFullTypeName + ">" : param.unqualifiedFullTypeName) << " " << param.name << ", ";
		SSMapFuncArgs << proxy;
		SSProxiesInit << "auto skepu_" << param.name << "_base = " << proxy << ".data;\n";
		first = false;
		switch (param.containerType)
		{
			case ContainerType::Slice1D:
			case ContainerType::Slice2D:
			case ContainerType::Slice3D:
			{
				const std::string number = slices == SliceChoice::LocalNumber ? "skepu_i" : "(skepu_base + skepu_i)";
				const SliceSelection slice = selectSlice(func, param, slices, number, [&](const std::string &field) { return param.name + ".shape." + field; });
				SSProxiesUpdate << slice.declaration << proxy << ".data = skepu_" << param.name << "_base + " << slice.offset << ";\n";
				break;
			}

			case ContainerType::MatRow:
				if (!rowNumber.empty())
					SSProxiesUpdate << param.name << ".data = skepu_" << param.name << "_base + (" << rowNumber << ") * " << param.name << ".cols;\n";
				else if (elementIndexIsLinear) // (the row of an element: skepu_w2 is the number of columns of the output, 0 for a vector)
					SSProxiesUpdate << param.name << ".data = skepu_" << param.name << "_base + (skepu_w2 ? (skepu_base + skepu_i) / skepu_w2 : (skepu_base + skepu_i)) * " << param.name << ".cols;\n";
				else
					SSProxiesUpdate << param.name << ".data = skepu_" << param.name << "_base + skepu_i * " << param.name << ".cols;\n";
				break;
			
			case ContainerType::MatCol:
				if (!colNumber.empty())
					SSProxiesUpdate << param.name << ".data = skepu_" << param.name << "_base + (" << colNumber << ");\n";
				else if (elementIndexIsLinear) // (the column of an element: the output width is the number of columns of the matrix)
					SSProxiesUpdate << param.name << ".data = skepu_" << param.name << "_base + (skepu_base + skepu_i) % " << param.name << ".cols;\n";
				else
					SSProxiesUpdate << param.name << ".data = skepu_" << param.name << "_base + skepu_i;\n";
				break;
			default:
				break;
		}
	}

	// Scalar input data
	for (UserFunction::Param& param : func.anyScalarParams)
	{
		if (!first) { SSMapFuncArgs << ", "; }
		SSKernelParamList << param.resolvedTypeName << " " << param.name << ", ";
		SSMapFuncArgs << param.name;
		first = false;
	}
	
	res.proxyInitializer = SSProxiesInit.str();
	res.proxyInitializerInner = SSProxiesUpdate.str();
	return res;
}

void handleRandomParam_CU(
	UserFunction &func,
	std::stringstream& SSMapFuncArgs,
	std::stringstream& SSKernelParamList,
	bool &first
)
{
	if (UserFunction::RandomParam *param = func.randomParam)
	{
		if (!first) { SSMapFuncArgs << ", "; }
		first = false;
		if (param->isReferenceType) // [deprecated-random-reference]
			SSMapFuncArgs << param->name << "[skepu_global_prng_id]";
		else
			SSMapFuncArgs << "skepu::next_stream(" << param->name << "[skepu_global_prng_id])";
		SSKernelParamList << "skepu::Random<" << param->randomCount << ">* " << param->name << ", ";
	}
	else
	{
		SSKernelParamList << "skepu::PRNG::Placeholder,";
	}
}



std::string handleOutputs_CU(UserFunction &func, std::stringstream &SSKernelParamList, bool strided, std::string index)
{
	std::stringstream SSOutputBindings;
	if (func.multipleReturnTypes.size() == 0)
	{
		std::stringstream strideinc;
		if (strided) strideinc << " * skepu_strides[0]";
		SSKernelParamList << func.resolvedReturnTypeName << "* skepu_output, ";
		SSOutputBindings << "skepu_output[" << index << strideinc.str() << "] = skepu_res;";
	}
	else
	{
		size_t outCtr = 0;
		for (std::string& outputType : func.multipleReturnTypes)
		{
			std::stringstream strideinc;
			if (strided) strideinc << " * skepu_strides[" << outCtr << "]";
			SSKernelParamList << outputType << "* skepu_output_" << outCtr << ", ";
			SSOutputBindings << "skepu_output_" << outCtr << "[" << index << strideinc.str() << "] = skepu_res.e" << outCtr << ";\n";
			outCtr++;
		}
	}
	
	return SSOutputBindings.str();
}





std::string generateCUDAMultipleReturn(UserFunction &UF)
{
	if (UF.multipleReturnTypes.size() > 0)
	{
		std::stringstream SSmultiReturnType, SSmultiReturnTypeDef, SSmultiReturnMakeStruct, SSmultiReturnMakeParams;
		SSmultiReturnType << UF.multiReturnTypeNameGPU();
		size_t ctr = 0;
		for (std::string &type : UF.multipleReturnTypes)
		{
			std::string divider = (ctr != UF.multipleReturnTypes.size() - 1) ? ", " : "";
			SSmultiReturnTypeDef << type << " e" << ctr << ";\n";
			SSmultiReturnMakeParams << type << " arg" << ctr << divider;
			SSmultiReturnMakeStruct << "arg" << ctr << divider;
			ctr++;
		}

		std::string codeTemplate = R"~~~(
			struct {{SKEPU_MULTIPLE_RETURN_TYPE}}
			{
				{{SKEPU_MULTIPLE_RETURN_TYPE_DEF}}

				static __device__ {{SKEPU_MULTIPLE_RETURN_TYPE}} make({{SKEPU_MULTIPLE_RETURN_MAKE_PARAMS}})
				{
					{{SKEPU_MULTIPLE_RETURN_TYPE}} retval = { {{SKEPU_MULTIPLE_RETURN_MAKE_STRUCT}} };
					return retval;
				}
			};
		)~~~";

		replaceTextInString(codeTemplate, "{{SKEPU_MULTIPLE_RETURN_TYPE}}", SSmultiReturnType.str());
		replaceTextInString(codeTemplate, "{{SKEPU_MULTIPLE_RETURN_TYPE_DEF}}", SSmultiReturnTypeDef.str());
		replaceTextInString(codeTemplate, "{{SKEPU_MULTIPLE_RETURN_MAKE_PARAMS}}", SSmultiReturnMakeParams.str());
		replaceTextInString(codeTemplate, "{{SKEPU_MULTIPLE_RETURN_MAKE_STRUCT}}", SSmultiReturnMakeStruct.str());

		return codeTemplate;
	}
	return "";
}