#pragma once

#include <memory>

#include "infini_train/include/tensor.h"
#include "infini_train/src/kernels/common/gemm.h"

namespace infini_train::kernels::ascend {

std::shared_ptr<Tensor> MultiplyMatrices(Tensor &lhs, Tensor &rhs, GemmTranspose lhs_transpose,
                                         GemmTranspose rhs_transpose, DataType output_dtype);

} // namespace infini_train::kernels::ascend
