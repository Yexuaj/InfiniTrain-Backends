#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "aclnnop/aclnn_amax.h"
#include "aclnnop/aclnn_amin.h"
#include "aclnnop/aclnn_cast.h"
#include "aclnnop/aclnn_eq_tensor.h"
#include "aclnnop/aclnn_expand.h"
#include "aclnnop/aclnn_fill_scalar.h"
#include "aclnnop/aclnn_mean.h"
#include "aclnnop/aclnn_s_where.h"

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "kernels/reduction.h"

namespace infini_train::kernels::ascend {
namespace {

using AclScalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;

AclTensor DescribeFlatTensor(Tensor &tensor) {
    // Fill and Cast operate on the elements independently of the logical shape.
    const int64_t dims[]{static_cast<int64_t>(tensor.NumElements())};
    const int64_t strides[]{1};
    return DescribeTensor(tensor, dims, strides, dims);
}

template <typename T> AclScalar DescribeScalar(Scalar scalar, aclDataType dtype) {
    auto value = scalar.to<T>();
    auto *desc = aclCreateScalar(&value, dtype);
    CHECK(desc != nullptr) << aclGetRecentErrMsg();
    return AclScalar(desc, aclDestroyScalar);
}

AclScalar DescribeFillScalar(Scalar scalar, aclDataType dtype) {
    switch (dtype) {
    case ACL_BOOL:
        return DescribeScalar<bool>(scalar, dtype);
    case ACL_INT32:
        return DescribeScalar<int32_t>(scalar, dtype);
    case ACL_INT64:
        return DescribeScalar<int64_t>(scalar, dtype);
    case ACL_FLOAT16:
        return DescribeScalar<FP16>(scalar, dtype);
    case ACL_BF16:
        return DescribeScalar<BF16>(scalar, dtype);
    default:
        return DescribeScalar<float>(scalar, dtype);
    }
}

void Fill(std::shared_ptr<Tensor> tensor, Scalar scalar) {
    const auto dtype = ToAclDtype(tensor->Dtype());
    if (tensor->NumElements() == 0) {
        return;
    }
    auto input = DescribeFlatTensor(*tensor);
    auto value = DescribeFillScalar(scalar, dtype);
    RunOperator(
        tensor->GetDevice(),
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnInplaceFillScalarGetWorkspaceSize(input.get(), value.get(), size, executor);
        },
        aclnnInplaceFillScalar);
}

std::shared_ptr<Tensor> Cast(std::shared_ptr<Tensor> input, DataType dtype) {
    const auto acl_dtype = ToAclDtype(dtype);
    auto output = std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
    if (input->NumElements() == 0) {
        return output;
    }

    auto src = DescribeFlatTensor(*input);
    auto dst = DescribeFlatTensor(*output);
    RunOperator(
        input->GetDevice(),
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnCastGetWorkspaceSize(src.get(), acl_dtype, dst.get(), size, executor);
        },
        aclnnCast);
    return output;
}

std::shared_ptr<Tensor> NoOpForward(const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &dims) {
    const auto elements = std::accumulate(dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>());
    CHECK_EQ(input->NumElements(), elements);
    return std::make_shared<Tensor>(*input, 0, dims);
}

std::shared_ptr<Tensor> NoOpBackward(const std::vector<int64_t> &dims, const std::shared_ptr<Tensor> &grad_output) {
    return NoOpForward(grad_output, dims);
}

int64_t NormalizeAxis(int64_t axis, int64_t rank) {
    if (axis < 0) {
        axis += rank;
    }
    CHECK_GE(axis, 0);
    CHECK_LT(axis, rank);
    return axis;
}

std::vector<int64_t> ReducedShape(std::vector<int64_t> shape, int64_t axis, bool keep_dim) {
    if (keep_dim) {
        shape[axis] = 1;
    } else {
        shape.erase(shape.begin() + axis);
    }
    return shape;
}

std::shared_ptr<Tensor> SumForward(const std::shared_ptr<Tensor> &input, int64_t dim, bool keep_dim) {
    const int64_t axis = NormalizeAxis(dim, input->Dims().size());
    auto output = std::make_shared<Tensor>(ReducedShape(input->Dims(), axis, keep_dim), input->Dtype(), input->GetDevice());
    if (output->NumElements() != 0) {
        ReduceSum(*input, *output, std::span(&axis, 1), keep_dim);
    }
    return output;
}

std::shared_ptr<Tensor> MeanForward(const std::shared_ptr<Tensor> &input, int64_t dim, bool keep_dim) {
    const int64_t axis = NormalizeAxis(dim, input->Dims().size());
    auto output = std::make_shared<Tensor>(ReducedShape(input->Dims(), axis, keep_dim), input->Dtype(), input->GetDevice());
    if (output->NumElements() != 0) {
        auto axes = DescribeIntArray(std::span(&axis, 1));
        auto source = DescribeContiguousTensor(*input);
        auto result = DescribeContiguousTensor(*output);
        const auto dtype = ToAclDtype(input->Dtype());
        RunOperator(input->GetDevice(),
                    [&](uint64_t *size, aclOpExecutor **executor) {
                        return aclnnMeanGetWorkspaceSize(source.get(), axes.get(), keep_dim, dtype, result.get(),
                                                         size, executor);
                    },
                    aclnnMean);
    }
    return output;
}

template <auto Prepare, auto Launch>
std::shared_ptr<Tensor> ExtremaForward(const char *op, const std::shared_ptr<Tensor> &input, int64_t dim, bool keep_dim) {
    const auto &shape = input->Dims();
    const auto axis = NormalizeAxis(dim, shape.size());
    CHECK_GT(shape[axis], 0) << op << " cannot reduce an empty axis";
    const auto device = input->GetDevice();
    core::DeviceGuard guard(device);
    auto output = std::make_shared<Tensor>(ReducedShape(shape, axis, keep_dim), input->Dtype(), device);
    if (output->NumElements() != 0) {
        auto axes = DescribeIntArray(std::span(&axis, 1));
        auto source = DescribeContiguousTensor(*input);
        auto result = DescribeContiguousTensor(*output);
        // The descriptor helper represents a framework scalar as ACL shape [1].
        const bool acl_keep_dim = keep_dim || output->Dims().empty();
        RunOperator(device,
                    [&](uint64_t *size, aclOpExecutor **executor) {
                        return Prepare(source.get(), axes.get(), acl_keep_dim, result.get(), size, executor);
                    },
                    Launch);
    }
    return output;
}

std::shared_ptr<Tensor> MaxForward(const std::shared_ptr<Tensor> &input, int64_t dim, bool keep_dim) {
    return ExtremaForward<aclnnAmaxGetWorkspaceSize, aclnnAmax>("MaxForward", input, dim, keep_dim);
}

void CheckExtremaDtype(const char *op, DataType dtype) {
    CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16)
        << op << " received " << kDataTypeToDesc.at(dtype) << ", Ascend supports FP32 and BF16";
}

std::shared_ptr<Tensor> MinForward(const std::shared_ptr<Tensor> &input, int64_t dim, bool keep_dim) {
    CheckExtremaDtype("MinForward", input->Dtype());
    return ExtremaForward<aclnnAminGetWorkspaceSize, aclnnAmin>("MinForward", input, dim, keep_dim);
}

std::shared_ptr<Tensor> ExtremaBackward(const char *op, const std::shared_ptr<Tensor> &dy,
                                        const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &reduced,
                                        int64_t dim, bool keep_dim) {
    const auto device = input->GetDevice();
    CHECK(dy->GetDevice() == device && reduced->GetDevice() == device) << op << " requires one device";
    CheckExtremaDtype(op, input->Dtype());
    CheckExtremaDtype(op, dy->Dtype());
    CHECK(reduced->Dtype() == input->Dtype()) << op << " reduced dtype must match input dtype";
    const auto &shape = input->Dims();
    const auto axis = NormalizeAxis(dim, shape.size());
    CHECK_GT(shape[axis], 0) << op << " cannot reduce an empty axis";
    const auto expected = ReducedShape(shape, axis, keep_dim);
    CHECK(dy->Dims() == expected && reduced->Dims() == expected) << op << " expects the forward reduction shape";

    core::DeviceGuard guard(device);
    auto output = std::make_shared<Tensor>(shape, dy->Dtype(), device);
    if (output->NumElements() == 0) {
        return output;
    }

    const auto kept_shape = ReducedShape(shape, axis, true);
    Tensor reduced_view(*reduced, 0, kept_shape);
    Tensor grad_view(*dy, 0, kept_shape);
    Tensor mask(shape, DataType::kBOOL, device);
    auto input_desc = DescribeContiguousTensor(*input);
    auto reduced_desc = DescribeContiguousTensor(reduced_view);
    auto mask_desc = DescribeContiguousTensor(mask);
    RunOperator(device,
                [&](uint64_t *size, aclOpExecutor **executor) {
                    return aclnnEqTensorGetWorkspaceSize(input_desc.get(), reduced_desc.get(), mask_desc.get(), size,
                                                        executor);
                },
                aclnnEqTensor);

    // A pooled scalar broadcasts to every nonmatch, including when dy is NaN or Inf.
    auto zero = std::make_shared<Tensor>(std::vector<int64_t>{}, dy->Dtype(), device);
    Fill(zero, Scalar(0.0f));
    auto grad_desc = DescribeContiguousTensor(grad_view);
    auto zero_desc = DescribeContiguousTensor(*zero);
    auto output_desc = DescribeContiguousTensor(*output);
    RunOperator(device,
                [&](uint64_t *size, aclOpExecutor **executor) {
                    return aclnnSWhereGetWorkspaceSize(mask_desc.get(), grad_desc.get(), zero_desc.get(),
                                                       output_desc.get(), size, executor);
                },
                aclnnSWhere);
    return output;
}

std::shared_ptr<Tensor> MaxBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &reduced, int64_t dim, bool keep_dim) {
    return ExtremaBackward("MaxBackward", dy, input, reduced, dim, keep_dim);
}

std::shared_ptr<Tensor> MinBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> &reduced, int64_t dim, bool keep_dim) {
    return ExtremaBackward("MinBackward", dy, input, reduced, dim, keep_dim);
}

std::shared_ptr<Tensor> ExpandReductionGradient(const std::shared_ptr<Tensor> &grad,
                                                const std::vector<int64_t> &shape, int64_t axis, bool keep_dim,
                                                bool mean) {
    CHECK(grad->Dims() == ReducedShape(shape, axis, keep_dim));
    auto output = std::make_shared<Tensor>(shape, grad->Dtype(), grad->GetDevice());
    if (output->NumElements() == 0) {
        return output;
    }
    // Reinsert the reduced axis before broadcasting the scaled upstream gradient.
    auto scaled = mean ? grad->Mul(1.0f / shape[axis]) : grad;
    Tensor source_view(*scaled, 0, ReducedShape(shape, axis, true));
    auto source = DescribeContiguousTensor(source_view);
    auto result = DescribeContiguousTensor(*output);
    auto dims = DescribeIntArray(shape);
    RunOperator(grad->GetDevice(),
                [&](uint64_t *size, aclOpExecutor **executor) {
                    return aclnnExpandGetWorkspaceSize(source.get(), dims.get(), result.get(), size, executor);
                },
                aclnnExpand);
    return output;
}

std::shared_ptr<Tensor> MeanBackward(const std::shared_ptr<Tensor> &grad, const std::vector<int64_t> &shape,
                                     int64_t axis, bool keep_dim) {
    return ExpandReductionGradient(grad, shape, NormalizeAxis(axis, shape.size()), keep_dim, true);
}

std::shared_ptr<Tensor> SumBackward(const std::shared_ptr<Tensor> &grad, const std::vector<int64_t> &shape,
                                    int64_t axis, bool keep_dim) {
    return ExpandReductionGradient(grad, shape, NormalizeAxis(axis, shape.size()), keep_dim, false);
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SumForward, SumForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MeanForward, MeanForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MaxForward, MaxForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MaxBackward, MaxBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MinForward, MinForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MinBackward, MinBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MeanBackward, MeanBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SumBackward, SumBackward)

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Fill, Fill)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, Cast, Cast)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, NoOpForward, NoOpForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, NoOpBackward, NoOpBackward)

} // namespace
} // namespace infini_train::kernels::ascend
