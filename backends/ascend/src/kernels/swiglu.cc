#include <memory>
#include <vector>

#include "aclnnop/aclnn_swi_glu.h"
#include "aclnnop/aclnn_swi_glu_grad.h"

#include "infini_train/include/dispatcher.h"
#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

void CheckSwiGLUDtype(const char *op, DataType dtype) {
    CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16)
        << op << " got " << kDataTypeToDesc.at(dtype) << ", supports FP32 and BF16";
}

std::vector<int64_t> SwiGLUOutputShape(const Tensor &input) {
    auto shape = input.Dims();
    CHECK(!shape.empty()) << "SwiGLU requires a packed last dimension";
    CHECK_EQ(shape.back() % 2, 0) << "SwiGLU requires an even packed last dimension";
    shape.back() /= 2;
    return shape;
}

std::shared_ptr<Tensor> SwiGLUForward(const std::shared_ptr<Tensor> &input) {
    CheckSwiGLUDtype("SwiGLUForward", input->Dtype());
    const auto device = input->GetDevice();
    core::DeviceGuard guard(device);
    auto output = std::make_shared<Tensor>(SwiGLUOutputShape(*input), input->Dtype(), device);
    if (output->NumElements() == 0) {
        return output;
    }

    auto x = DescribeContiguousTensor(*input);
    auto y = DescribeContiguousTensor(*output);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnSwiGluGetWorkspaceSize(x.get(), -1, y.get(), size, executor);
        },
        aclnnSwiGlu);
    return output;
}

std::shared_ptr<Tensor> SwiGLUBackward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &dy) {
    CheckSwiGLUDtype("SwiGLUBackward", input->Dtype());
    CheckSwiGLUDtype("SwiGLUBackward", dy->Dtype());
    const auto device = input->GetDevice();
    CHECK(dy->GetDevice() == device && dy->Dims() == SwiGLUOutputShape(*input))
        << "SwiGLUBackward gradient must match the forward output shape and device";
    core::DeviceGuard guard(device);
    const auto dtype = PromoteDataTypes(input->Dtype(), dy->Dtype());
    auto result = std::make_shared<Tensor>(input->Dims(), dtype, device);
    if (result->NumElements() == 0) {
        return result;
    }

    auto compute_input = CastIfNeeded(input, dtype);
    auto compute_dy = CastIfNeeded(dy, dtype);
    auto x = DescribeContiguousTensor(*compute_input);
    auto grad_output = DescribeContiguousTensor(*compute_dy);
    auto grad_input = DescribeContiguousTensor(*result);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnSwiGluGradGetWorkspaceSize(grad_output.get(), x.get(), -1, grad_input.get(), size, executor);
        },
        aclnnSwiGluGrad);
    return result;
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SwiGLUForward, SwiGLUForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SwiGLUBackward, SwiGLUBackward)

} // namespace
} // namespace infini_train::kernels::ascend
