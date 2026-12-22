#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "aclnn/aclnn_base.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/tensor.h"

#include "runtime/ascend_runtime.h"
#include "runtime/ascend_workspace_arena.h"

namespace infini_train::kernels::ascend {

inline aclDataType ToAclDtype(DataType dtype) {
    switch (dtype) {
    case DataType::kBOOL:
        return ACL_BOOL;
    case DataType::kUINT8:
        return ACL_UINT8;
    case DataType::kINT32:
        return ACL_INT32;
    case DataType::kINT64:
        return ACL_INT64;
    case DataType::kFLOAT32:
        return ACL_FLOAT;
    case DataType::kFLOAT16:
        return ACL_FLOAT16;
    case DataType::kBFLOAT16:
        return ACL_BF16;
    default:
        LOG(FATAL) << "Unsupported Ascend tensor dtype: " << kDataTypeToDesc.at(dtype);
        return ACL_DT_UNDEFINED;
    }
}

using AclTensor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using AclScalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;
using AclIntArray = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;

inline AclIntArray DescribeIntArray(std::span<const int64_t> values) {
    AclIntArray desc(aclCreateIntArray(values.data(), values.size()), aclDestroyIntArray);
    CHECK(desc != nullptr) << aclGetRecentErrMsg();
    return desc;
}

inline AclScalar DescribeFloatingScalar(float scalar, DataType dtype) {
    CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kFLOAT16 || dtype == DataType::kBFLOAT16)
        << "DescribeFloatingScalar requires a floating-point dtype";
    // Match MACA by converting the scalar to the operand dtype before computing.
    FP16 fp16(scalar);
    BF16 bf16(scalar);
    void *value = &scalar;
    if (dtype == DataType::kFLOAT16) {
        value = &fp16;
    } else if (dtype == DataType::kBFLOAT16) {
        value = &bf16;
    }
    AclScalar desc(aclCreateScalar(value, ToAclDtype(dtype)), aclDestroyScalar);
    CHECK(desc != nullptr) << aclGetRecentErrMsg();
    return desc;
}

inline AclScalar DescribeNumberScalar(float scalar, DataType dtype, const char *op = "Ascend") {
    const auto describe = [](auto value, aclDataType acl_dtype) {
        AclScalar desc(aclCreateScalar(&value, acl_dtype), aclDestroyScalar);
        CHECK(desc != nullptr) << aclGetRecentErrMsg();
        return desc;
    };
    switch (dtype) {
    case DataType::kFLOAT32:
    case DataType::kFLOAT16:
    case DataType::kBFLOAT16:
        return DescribeFloatingScalar(scalar, dtype);
    case DataType::kINT64:
        CHECK_GE(static_cast<double>(scalar), -0x1p63) << op << " scalar must fit INT64";
        CHECK_LT(static_cast<double>(scalar), 0x1p63) << op << " scalar must fit INT64";
        return describe(static_cast<int64_t>(scalar), ACL_INT64);
    case DataType::kINT32:
        CHECK_GE(static_cast<double>(scalar), -0x1p31) << op << " scalar must fit INT32";
        CHECK_LT(static_cast<double>(scalar), 0x1p31) << op << " scalar must fit INT32";
        return describe(static_cast<int32_t>(scalar), ACL_INT32);
    case DataType::kUINT8:
        CHECK_GE(scalar, 0.0f) << op << " scalar must fit UINT8";
        CHECK_LT(scalar, 256.0f) << op << " scalar must fit UINT8";
        return describe(static_cast<uint8_t>(scalar), ACL_UINT8);
    case DataType::kBOOL:
        return describe(scalar != 0.0f, ACL_BOOL);
    default:
        LOG(FATAL) << op << " has unsupported Ascend scalar dtype " << static_cast<int>(dtype);
        return AclScalar(nullptr, aclDestroyScalar);
    }
}

inline std::shared_ptr<Tensor> CastIfNeeded(const std::shared_ptr<Tensor> &tensor, DataType dtype) {
    return tensor->Dtype() == dtype ? tensor : std::make_shared<Tensor>(tensor->To(dtype));
}

inline AclTensor DescribeTensor(Tensor &tensor, std::span<const int64_t> view_dims, std::span<const int64_t> strides,
                                std::span<const int64_t> storage_dims, aclDataType dtype) {
    // DataPtr already includes the offset of the framework Tensor view.
    auto *desc = aclCreateTensor(view_dims.data(), view_dims.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                 storage_dims.data(), storage_dims.size(), tensor.DataPtr());
    CHECK(desc != nullptr) << aclGetRecentErrMsg();
    return AclTensor(desc, aclDestroyTensor);
}

inline AclTensor DescribeTensor(Tensor &tensor, std::span<const int64_t> view_dims, std::span<const int64_t> strides,
                                std::span<const int64_t> storage_dims) {
    return DescribeTensor(tensor, view_dims, strides, storage_dims, ToAclDtype(tensor.Dtype()));
}

inline AclTensor DescribeContiguousTensor(Tensor &tensor, aclDataType dtype) {
    const auto &dims = tensor.Dims();
    if (dims.empty()) {
        const int64_t scalar_shape[]{1};
        return DescribeTensor(tensor, scalar_shape, scalar_shape, scalar_shape, dtype);
    }
    const auto strides = ComputeStrides(dims);
    return DescribeTensor(tensor, dims, strides, dims, dtype);
}

inline AclTensor DescribeContiguousTensor(Tensor &tensor) {
    return DescribeContiguousTensor(tensor, ToAclDtype(tensor.Dtype()));
}

// Keep the workspace lease through submission so growth on another host thread
// cannot retire it before the launch.
template <typename Prepare, typename Launch> void RunOperator(Device device, Prepare prepare, Launch launch) {
    core::DeviceGuard device_guard(device);
    auto *guard = core::GetDeviceGuardImpl(device.type());
    auto *stream = guard->GetStream(device);
    const auto acl_stream = core::ascend::GetAclStream(stream);
    uint64_t size = 0;
    aclOpExecutor *executor = nullptr;
    INFINI_ASCEND_CHECK(prepare(&size, &executor));

    auto workspace = core::ascend::AcquireWorkspace(device, stream, size);
    INFINI_ASCEND_CHECK(launch(workspace.Data(), size, executor, acl_stream));
}

} // namespace infini_train::kernels::ascend
