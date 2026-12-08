#include <cstdint>
#include <memory>
#include <vector>

#include "aclnnop/aclnn_eq_tensor.h"
#include "aclnnop/aclnn_scatter.h"
#include "aclnnop/aclnn_topk.h"

#include "infini_train/include/dispatcher.h"
#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

bool IsRoutingFloat(DataType dtype) { return dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16; }

int64_t TopKAxis(int64_t dim, int64_t rank) {
    const auto axis = dim < 0 ? dim + rank : dim;
    CHECK_GE(axis, 0) << "TopK axis out of range";
    CHECK_LT(axis, rank) << "TopK axis out of range";
    return axis;
}

void CheckScatterShapes(const char *op, const std::vector<int64_t> &indexed_shape,
                        const std::vector<int64_t> &original_shape, int64_t axis) {
    CHECK_EQ(indexed_shape.size(), original_shape.size()) << op << " requires equal ranks";
    CHECK_LE(indexed_shape[axis], original_shape[axis]) << op << " too many indices on the selected axis";
    for (size_t dim = 0; dim < original_shape.size(); ++dim) {
        if (dim != static_cast<size_t>(axis)) {
            CHECK_EQ(indexed_shape[dim], original_shape[dim]) << op << " non-selected dimension mismatch";
        }
    }
}

std::shared_ptr<Tensor> ScatterOverwrite(const std::shared_ptr<Tensor> &values, const std::shared_ptr<Tensor> &indices,
                                         const std::vector<int64_t> &dims, int64_t axis) {
    const auto device = values->GetDevice();
    core::DeviceGuard guard(device);
    auto result = std::make_shared<Tensor>(dims, values->Dtype(), device);
    result->Fill(0.0f);
    if (indices->NumElements() == 0) {
        return result;
    }

    // The callers provide in-range, unique indices within each indexed row.
    auto output = DescribeContiguousTensor(*result);
    auto index = DescribeContiguousTensor(*indices);
    auto source = DescribeContiguousTensor(*values);
    constexpr int64_t kOverwrite = 0;
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnInplaceScatterGetWorkspaceSize(output.get(), axis, index.get(), source.get(), kOverwrite, size,
                                                       executor);
        },
        aclnnInplaceScatter);
    return result;
}

std::vector<std::shared_ptr<Tensor>> TopKForward(const std::shared_ptr<Tensor> &input, int64_t k, int64_t dim,
                                                 bool largest, bool sorted) {
    const auto dtype = input->Dtype();
    CHECK(IsRoutingFloat(dtype)) << "TopKForward received " << kDataTypeToDesc.at(dtype)
                                 << ", Ascend supports FP32 and BF16";
    CHECK(sorted) << "TopKForward supports sorted=true";
    auto dims = input->Dims();
    const auto axis = TopKAxis(dim, dims.size());
    CHECK_GT(k, 0) << "TopKForward requires positive k";
    CHECK_LE(k, dims[axis]) << "TopKForward k exceeds the selected axis";
    dims[axis] = k;

    const auto device = input->GetDevice();
    core::DeviceGuard guard(device);
    auto values = std::make_shared<Tensor>(dims, dtype, device);
    auto indices = std::make_shared<Tensor>(dims, DataType::kINT64, device);
    if (values->NumElements() != 0) {
        auto x = DescribeContiguousTensor(*input);
        auto y = DescribeContiguousTensor(*values);
        auto ids = DescribeContiguousTensor(*indices);
        // The native 910B path emits INT64 and orders finite ties by increasing index.
        RunOperator(
            device,
            [&](uint64_t *size, aclOpExecutor **executor) {
                return aclnnTopkGetWorkspaceSize(x.get(), k, axis, largest, sorted, y.get(), ids.get(), size, executor);
            },
            aclnnTopk);
    }
    return {values, indices};
}

std::shared_ptr<Tensor> TopKBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &indices,
                                     const std::vector<int64_t> &input_dims, int64_t dim) {
    CHECK(IsRoutingFloat(dy->Dtype())) << "TopKBackward received " << kDataTypeToDesc.at(dy->Dtype())
                                       << ", Ascend supports FP32 and BF16";
    CHECK(indices->Dtype() == DataType::kINT64)
        << "TopKBackward indices received " << kDataTypeToDesc.at(indices->Dtype()) << ", Ascend supports INT64";
    CHECK(dy->GetDevice() == indices->GetDevice() && dy->Dims() == indices->Dims())
        << "TopKBackward requires matching gradient and index shape and device";
    const auto axis = TopKAxis(dim, input_dims.size());
    CheckScatterShapes("TopKBackward", indices->Dims(), input_dims, axis);
    return ScatterOverwrite(dy, indices, input_dims, axis);
}

std::shared_ptr<Tensor> ScatterForward(const std::shared_ptr<Tensor> &values, const std::shared_ptr<Tensor> &indices,
                                       const std::vector<int64_t> &output_dims) {
    const auto dtype = values->Dtype();
    CHECK(IsRoutingFloat(dtype) || dtype == DataType::kBOOL)
        << "ScatterForward received " << kDataTypeToDesc.at(dtype) << ", Ascend supports FP32, BF16 and BOOL";
    CHECK(indices->Dtype() == DataType::kINT64)
        << "ScatterForward indices received " << kDataTypeToDesc.at(indices->Dtype()) << ", Ascend supports INT64";
    CHECK(values->GetDevice() == indices->GetDevice() && values->Dims() == indices->Dims())
        << "ScatterForward requires matching value and index shape and device";
    CHECK(!output_dims.empty()) << "ScatterForward requires a last axis";
    const auto axis = static_cast<int64_t>(output_dims.size()) - 1;
    CheckScatterShapes("ScatterForward", indices->Dims(), output_dims, axis);
    return ScatterOverwrite(values, indices, output_dims, axis);
}

std::shared_ptr<Tensor> ScatterBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &indices) {
    CHECK(IsRoutingFloat(dy->Dtype())) << "ScatterBackward received " << kDataTypeToDesc.at(dy->Dtype())
                                       << ", Ascend supports FP32 and BF16";
    CHECK(indices->Dtype() == DataType::kINT64)
        << "ScatterBackward indices received " << kDataTypeToDesc.at(indices->Dtype()) << ", Ascend supports INT64";
    const auto device = dy->GetDevice();
    CHECK(device == indices->GetDevice()) << "ScatterBackward requires the same device";
    CHECK(!dy->Dims().empty()) << "ScatterBackward requires a last axis";
    const auto axis = static_cast<int64_t>(dy->Dims().size()) - 1;
    CheckScatterShapes("ScatterBackward", indices->Dims(), dy->Dims(), axis);
    core::DeviceGuard guard(device);
    return Dispatcher::Instance().Call<std::shared_ptr<Tensor>>({device.type(), "GatherForward"}, dy, indices, axis);
}

std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    CHECK(a->Dtype() == DataType::kINT64 && b->Dtype() == DataType::kINT64)
        << "EqualsForward received " << kDataTypeToDesc.at(a->Dtype()) << " and " << kDataTypeToDesc.at(b->Dtype())
        << ", Ascend supports INT64";
    const auto device = a->GetDevice();
    CHECK(device == b->GetDevice() && a->Dims() == b->Dims()) << "EqualsForward requires equal shape and device";
    core::DeviceGuard guard(device);
    auto flags = std::make_shared<Tensor>(a->Dims(), DataType::kBOOL, device);
    if (flags->NumElements() != 0) {
        auto lhs = DescribeContiguousTensor(*a);
        auto rhs = DescribeContiguousTensor(*b);
        auto result = DescribeContiguousTensor(*flags);
        // EqTensor produces a per-element flag. Equal reduces the whole comparison to one flag.
        RunOperator(
            device,
            [&](uint64_t *size, aclOpExecutor **executor) {
                return aclnnEqTensorGetWorkspaceSize(lhs.get(), rhs.get(), result.get(), size, executor);
            },
            aclnnEqTensor);
    }
    return CastIfNeeded(flags, DataType::kINT64);
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, TopKForward, TopKForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, TopKBackward, TopKBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, ScatterForward, ScatterForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, ScatterBackward, ScatterBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, EqualsForward, EqualsForward)

} // namespace
} // namespace infini_train::kernels::ascend
