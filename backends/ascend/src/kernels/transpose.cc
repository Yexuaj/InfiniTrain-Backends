#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "aclnnop/aclnn_permute.h"

#include "infini_train/include/dispatcher.h"
#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

int64_t NormalizeTransposeDim(int64_t dim, int64_t rank) {
    CHECK_GE(dim, -rank);
    CHECK_LT(dim, rank);
    return dim < 0 ? dim + rank : dim;
}

std::shared_ptr<Tensor> TransposeForward(const std::shared_ptr<Tensor> &input, int64_t dim0, int64_t dim1) {
    auto output_dims = input->Dims();
    const auto rank = static_cast<int64_t>(output_dims.size());
    CHECK_LE(rank, 8);
    dim0 = NormalizeTransposeDim(dim0, rank);
    dim1 = NormalizeTransposeDim(dim1, rank);
    std::swap(output_dims[dim0], output_dims[dim1]);
    const auto device = input->GetDevice();
    auto output = std::make_shared<Tensor>(output_dims, input->Dtype(), device);
    if (output->NumElements() == 0) {
        return output;
    }
    if (dim0 == dim1) {
        output->CopyFrom(*input);
        return output;
    }

    std::vector<int64_t> axes(rank);
    std::iota(axes.begin(), axes.end(), int64_t{0});
    std::swap(axes[dim0], axes[dim1]);
    const std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> permutation(
        aclCreateIntArray(axes.data(), axes.size()), aclDestroyIntArray);
    CHECK(permutation != nullptr) << aclGetRecentErrMsg();

    // Materialize the permuted layout so the following Matmul or View can read it as contiguous.
    auto input_desc = DescribeContiguousTensor(*input);
    auto output_desc = DescribeContiguousTensor(*output);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnPermuteGetWorkspaceSize(input_desc.get(), permutation.get(), output_desc.get(), size, executor);
        },
        aclnnPermute);
    return output;
}

std::shared_ptr<Tensor> TransposeBackward(const std::shared_ptr<Tensor> &grad_output, int64_t dim0, int64_t dim1) {
    // The same swap restores the input layout and keeps the incoming gradient dtype.
    return TransposeForward(grad_output, dim1, dim0);
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, TransposeForward, TransposeForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, TransposeBackward, TransposeBackward)

} // namespace
} // namespace infini_train::kernels::ascend
