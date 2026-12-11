#include <cstdint>
#include <memory>

#include "aclnnop/aclnn_softmax.h"
#include "aclnnop/aclnn_softmax_backward.h"

#include "infini_train/include/dispatcher.h"
#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

int64_t NormalizeSoftmaxDim(const Tensor &tensor, int64_t dim) {
    const auto rank = static_cast<int64_t>(tensor.Dims().size());
    CHECK_GE(dim, -rank);
    CHECK_LT(dim, rank);
    return dim < 0 ? dim + rank : dim;
}

void CheckSoftmaxDtype(DataType dtype) {
    CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16) << "Ascend Softmax supports FP32 and BF16";
}

std::shared_ptr<Tensor> SoftmaxForward(const std::shared_ptr<Tensor> &input, int64_t dim) {
    dim = NormalizeSoftmaxDim(*input, dim);
    const auto dtype = input->Dtype();
    CheckSoftmaxDtype(dtype);
    const auto device = input->GetDevice();
    auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
    if (output->NumElements() == 0) {
        return output;
    }

    auto input_desc = DescribeContiguousTensor(*input);
    auto output_desc = DescribeContiguousTensor(*output);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnSoftmaxGetWorkspaceSize(input_desc.get(), dim, output_desc.get(), size, executor);
        },
        aclnnSoftmax);
    return output;
}

std::shared_ptr<Tensor> SoftmaxBackward(const std::shared_ptr<Tensor> &grad_output,
                                        const std::shared_ptr<Tensor> &output, int64_t dim) {
    dim = NormalizeSoftmaxDim(*output, dim);
    const auto device = output->GetDevice();
    CHECK(grad_output->GetDevice() == device);
    CHECK(grad_output->Dims() == output->Dims());
    CheckSoftmaxDtype(output->Dtype());
    CheckSoftmaxDtype(grad_output->Dtype());
    const auto dtype = PromoteDataTypes(grad_output->Dtype(), output->Dtype());
    auto grad_input = std::make_shared<Tensor>(output->Dims(), dtype, device);
    if (grad_input->NumElements() == 0) {
        return grad_input;
    }

    // Use saved probabilities for y * (dy - sum(dy * y)), preserving FP32 upstream gradients.
    auto dy = CastIfNeeded(grad_output, dtype);
    auto y = CastIfNeeded(output, dtype);
    auto dy_desc = DescribeContiguousTensor(*dy);
    auto y_desc = DescribeContiguousTensor(*y);
    auto dx_desc = DescribeContiguousTensor(*grad_input);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnSoftmaxBackwardGetWorkspaceSize(dy_desc.get(), y_desc.get(), dim, dx_desc.get(), size, executor);
        },
        aclnnSoftmaxBackward);
    return grad_input;
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SoftmaxForward, SoftmaxForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SoftmaxBackward, SoftmaxBackward)

} // namespace
} // namespace infini_train::kernels::ascend
