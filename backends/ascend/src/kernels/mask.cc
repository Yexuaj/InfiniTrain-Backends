#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "aclnnop/aclnn_eq_scalar.h"
#include "aclnnop/aclnn_ge_scalar.h"
#include "aclnnop/aclnn_logical_or.h"
#include "aclnnop/aclnn_lt_scalar.h"
#include "aclnnop/aclnn_masked_fill_scalar.h"

#include "infini_train/include/dispatcher.h"
#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

template <auto Prepare = aclnnEqScalarGetWorkspaceSize, auto Launch = aclnnEqScalar>
std::shared_ptr<Tensor> CompareScalar(Tensor &input, float scalar, DataType output_dtype) {
    const auto device = input.GetDevice();
    auto output = std::make_shared<Tensor>(input.Dims(), output_dtype, device);
    if (output->NumElements() == 0) {
        return output;
    }

    auto value = DescribeNumberScalar(scalar, input.Dtype());
    auto input_desc = DescribeContiguousTensor(input);
    const auto out_dtype = output_dtype == DataType::kBOOL ? ACL_BOOL : ToAclDtype(output_dtype);
    auto output_desc = DescribeContiguousTensor(*output, out_dtype);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return Prepare(input_desc.get(), value.get(), output_desc.get(), size, executor);
        },
        Launch);
    return output;
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    auto mask = CompareScalar<aclnnLtScalarGetWorkspaceSize, aclnnLtScalar>(*input, scalar, DataType::kBOOL);
    return CastIfNeeded(mask, input->Dtype());
}

std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    auto mask = CompareScalar<aclnnGeScalarGetWorkspaceSize, aclnnGeScalar>(*input, scalar, DataType::kBOOL);
    return CastIfNeeded(mask, input->Dtype());
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    CHECK(a->GetDevice() == b->GetDevice() && a->Dtype() == b->Dtype() && a->Dims() == b->Dims());
    auto result = std::make_shared<Tensor>(a->Dims(), DataType::kBOOL, a->GetDevice());
    if (result->NumElements() != 0) {
        auto lhs = DescribeContiguousTensor(*a);
        auto rhs = DescribeContiguousTensor(*b);
        auto out = DescribeContiguousTensor(*result);
        RunOperator(a->GetDevice(),
                    [&](uint64_t *size, aclOpExecutor **executor) {
                        return aclnnLogicalOrGetWorkspaceSize(lhs.get(), rhs.get(), out.get(), size, executor);
                    },
                    aclnnLogicalOr);
    }
    // Upstream comparison and logical kernels expose numeric masks.
    return CastIfNeeded(result, a->Dtype());
}

std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    // The dispatcher exposes numeric 0/1 values in the input dtype.
    return CompareScalar(*input, scalar, input->Dtype());
}

std::vector<int64_t> AlignMaskShape(const std::vector<int64_t> &input_dims, const std::vector<int64_t> &mask_dims) {
    CHECK_LE(mask_dims.size(), input_dims.size());
    const auto fits = [&](size_t offset) {
        for (size_t axis = 0; axis < mask_dims.size(); ++axis) {
            if (mask_dims[axis] != 1 && mask_dims[axis] != input_dims[offset + axis]) {
                return false;
            }
        }
        return true;
    };

    // MACA prefers trailing alignment, with leading alignment as a fallback.
    auto offset = input_dims.size() - mask_dims.size();
    if (!fits(offset)) {
        CHECK(fits(0)) << "Mask must broadcast to the input shape";
        offset = 0;
    }
    std::vector<int64_t> aligned(input_dims.size(), 1);
    std::copy(mask_dims.begin(), mask_dims.end(), aligned.begin() + offset);
    return aligned;
}

std::shared_ptr<Tensor> ApplyMask(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &mask,
                                  float value) {
    const auto device = input->GetDevice();
    CHECK(mask->GetDevice() == device);
    const auto mask_dims = AlignMaskShape(input->Dims(), mask->Dims());
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), device);
    if (output->NumElements() == 0) {
        return output;
    }

    // A numeric mask selects exactly the entries equal to one.
    auto bool_mask = mask->Dtype() == DataType::kBOOL ? mask : CompareScalar(*mask, 1.0f, DataType::kBOOL);
    Tensor aligned_mask(*bool_mask, 0, mask_dims);
    auto mask_desc = DescribeContiguousTensor(aligned_mask, ACL_BOOL);
    auto fill = DescribeNumberScalar(value, input->Dtype());
    // CANN fills in place, so copy the input into the independently owned result.
    output->CopyFrom(*input);
    auto output_desc = DescribeContiguousTensor(*output);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnInplaceMaskedFillScalarGetWorkspaceSize(output_desc.get(), mask_desc.get(), fill.get(), size,
                                                                 executor);
        },
        aclnnInplaceMaskedFillScalar);
    return output;
}

std::shared_ptr<Tensor> MaskForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &mask,
                                    float value) {
    return ApplyMask(input, mask, value);
}

std::shared_ptr<Tensor> MaskBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &mask) {
    return ApplyMask(grad_output, mask, 0.0f);
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, EqualsScalarForward, EqualsScalarForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LtScalarForward, LtScalarForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, GeScalarForward, GeScalarForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, OrForward, OrForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MaskForward, MaskForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MaskBackward, MaskBackward)

} // namespace
} // namespace infini_train::kernels::ascend
