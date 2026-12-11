#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <span>
#include <vector>

#include "aclnnop/aclnn_copy.h"
#include "aclnnop/aclnn_slice_v2.h"

#include "infini_train/include/dispatcher.h"
#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

std::vector<int64_t> SliceShape(const std::vector<int64_t> &dims, const std::vector<int64_t> &starts,
                                const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
    CHECK_EQ(starts.size(), dims.size());
    CHECK_EQ(ends.size(), dims.size());
    CHECK_EQ(steps.size(), dims.size());
    std::vector<int64_t> shape(dims.size());
    for (size_t axis = 0; axis < dims.size(); ++axis) {
        CHECK_GE(starts[axis], 0) << "Slice start on axis " << axis;
        CHECK_LE(starts[axis], ends[axis]) << "Slice bounds on axis " << axis;
        CHECK_LE(ends[axis], dims[axis]) << "Slice end on axis " << axis;
        CHECK_GT(steps[axis], 0) << "Slice step on axis " << axis;
        const auto length = ends[axis] - starts[axis];
        shape[axis] = length / steps[axis] + (length % steps[axis] != 0);
    }
    return shape;
}

std::shared_ptr<Tensor> SliceForward(const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &starts,
                                     const std::vector<int64_t> &ends, const std::vector<int64_t> &steps) {
    const auto shape = SliceShape(input->Dims(), starts, ends, steps);
    const auto device = input->GetDevice();
    auto output = std::make_shared<Tensor>(shape, input->Dtype(), device);
    if (output->NumElements() == 0) {
        return output;
    }
    if (shape.empty()) {
        output->CopyFrom(*input);
        return output;
    }

    std::vector<int64_t> axes(shape.size());
    std::iota(axes.begin(), axes.end(), int64_t{0});
    auto input_desc = DescribeContiguousTensor(*input);
    auto output_desc = DescribeContiguousTensor(*output);
    auto start_desc = DescribeIntArray(starts);
    auto end_desc = DescribeIntArray(ends);
    auto axes_desc = DescribeIntArray(axes);
    auto step_desc = DescribeIntArray(steps);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnSliceV2GetWorkspaceSize(input_desc.get(), start_desc.get(), end_desc.get(), axes_desc.get(),
                                                step_desc.get(), output_desc.get(), size, executor);
        },
        aclnnSliceV2);
    return output;
}

void CopyIntoSlice(Tensor &output, Tensor &input, const std::vector<int64_t> &starts,
                   std::span<const int64_t> steps = {}) {
    const auto &slice_shape = input.Dims();
    const auto &output_shape = output.Dims();
    auto view_strides = ComputeStrides(output_shape);
    int64_t offset = 0;
    for (size_t axis = 0; axis < output_shape.size(); ++axis) {
        offset += starts[axis] * view_strides[axis];
        if (!steps.empty() && slice_shape[axis] > 1) {
            view_strides[axis] *= steps[axis];
        }
    }

    auto source = DescribeContiguousTensor(input);
    AclTensor view(aclCreateTensor(slice_shape.data(), slice_shape.size(), ToAclDtype(output.Dtype()),
                                   view_strides.data(), offset, ACL_FORMAT_ND, output_shape.data(),
                                   output_shape.size(), output.DataPtr()),
                   aclDestroyTensor);
    CHECK(view != nullptr) << aclGetRecentErrMsg();
    RunOperator(
        output.GetDevice(),
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnInplaceCopyGetWorkspaceSize(view.get(), source.get(), size, executor);
        },
        aclnnInplaceCopy);
}

std::shared_ptr<Tensor> SliceBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &input,
                                      const std::vector<int64_t> &starts, const std::vector<int64_t> &ends,
                                      const std::vector<int64_t> &steps) {
    const auto &input_shape = input->Dims();
    const auto slice_shape = SliceShape(input_shape, starts, ends, steps);
    const auto device = input->GetDevice();
    CHECK(grad_output->GetDevice() == device && grad_output->Dims() == slice_shape);
    auto grad_input = std::make_shared<Tensor>(input_shape, grad_output->Dtype(), device);
    if (grad_input->NumElements() == 0) {
        return grad_input;
    }
    if (input_shape.empty()) {
        grad_input->CopyFrom(*grad_output);
        return grad_input;
    }
    // StridedSliceGrad is unavailable on Ascend 910B. Copy dy into a slice view of zeroed dx.
    grad_input->Fill(0.0f);
    if (grad_output->NumElements() != 0) {
        CopyIntoSlice(*grad_input, *grad_output, starts, steps);
    }
    return grad_input;
}

std::vector<std::shared_ptr<Tensor>> SplitForward(const std::shared_ptr<Tensor> &input, int64_t split_size, int dim) {
    CHECK_GT(split_size, 0);
    CHECK_GE(dim, 0);
    CHECK_LT(static_cast<size_t>(dim), input->Dims().size());
    const auto extent = input->Dims()[dim];
    std::vector<std::shared_ptr<Tensor>> parts;
    for (int64_t start = 0; start < extent;) {
        const int64_t end = start + std::min(split_size, extent - start);
        parts.emplace_back(input->Slice(dim, start, end));
        start = end;
    }
    return parts;
}

std::shared_ptr<Tensor> ConcatForward(const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim) {
    CHECK(!inputs.empty());
    auto shape = inputs.front()->Dims();
    if (dim < 0) {
        dim += static_cast<int64_t>(shape.size());
    }
    CHECK_GE(dim, 0);
    CHECK_LT(static_cast<size_t>(dim), shape.size());
    const auto device = inputs.front()->GetDevice();
    const auto dtype = inputs.front()->Dtype();
    shape[dim] = 0;
    for (const auto &input : inputs) {
        CHECK(input->GetDevice() == device && input->Dtype() == dtype && input->Dims().size() == shape.size());
        auto dims = input->Dims();
        dims[dim] = shape[dim];
        CHECK(dims == shape);
        shape[dim] += input->Dims()[dim];
    }

    auto output = std::make_shared<Tensor>(shape, dtype, device);
    std::vector<int64_t> starts(shape.size(), 0);
    // AllGather returns rank-major shards. Copy each shard into its destination axis span.
    for (const auto &input : inputs) {
        if (input->NumElements() != 0) {
            CopyIntoSlice(*output, *input, starts);
        }
        starts[dim] += input->Dims()[dim];
    }
    return output;
}

std::vector<std::shared_ptr<Tensor>> ConcatBackward(const std::shared_ptr<Tensor> &grad,
                                                    const std::vector<std::vector<int64_t>> &shapes, int64_t dim) {
    if (dim < 0) {
        dim += static_cast<int64_t>(grad->Dims().size());
    }
    std::vector<std::shared_ptr<Tensor>> parts;
    int64_t start = 0;
    for (const auto &shape : shapes) {
        const int64_t end = start + shape.at(dim);
        parts.emplace_back(grad->Slice(dim, start, end));
        start = end;
    }
    return parts;
}

std::shared_ptr<Tensor> SplitBackward(const std::vector<int64_t> &shape, int64_t, int dim,
                                      const std::vector<std::shared_ptr<Tensor>> &grads) {
    auto grad = ConcatForward(grads, dim);
    CHECK(grad->Dims() == shape);
    return grad;
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SliceForward, SliceForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SliceBackward, SliceBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SplitForward, SplitForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SplitBackward, SplitBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, ConcatForward, ConcatForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, ConcatBackward, ConcatBackward)

} // namespace
} // namespace infini_train::kernels::ascend
