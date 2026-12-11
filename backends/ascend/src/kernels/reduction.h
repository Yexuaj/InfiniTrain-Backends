#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "aclnnop/aclnn_reduce_sum.h"

#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {

inline void ReduceSum(Tensor &input, Tensor &output, std::span<const int64_t> axes, bool keep_dims) {
    auto input_desc = DescribeContiguousTensor(input);
    auto output_desc = DescribeContiguousTensor(output);
    const auto dtype = ToAclDtype(output.Dtype());
    const auto dims = DescribeIntArray(axes);
    RunOperator(
        input.GetDevice(),
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnReduceSumGetWorkspaceSize(input_desc.get(), dims.get(), keep_dims, dtype, output_desc.get(),
                                                  size, executor);
        },
        aclnnReduceSum);
}

} // namespace infini_train::kernels::ascend
