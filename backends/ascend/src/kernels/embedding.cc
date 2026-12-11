#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "aclnnop/aclnn_embedding.h"
#include "aclnnop/aclnn_embedding_dense_backward.h"

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

void CheckIndices(const Tensor &input, Device device) {
    CHECK(input.Dtype() == DataType::kINT64 || input.Dtype() == DataType::kINT32)
        << "Ascend Embedding requires INT64 or INT32 indices";
    CHECK(input.GetDevice() == device) << "Ascend Embedding operands must be on the same device";
}

std::vector<int64_t> EmbeddingOutputDims(const Tensor &input, int64_t embedding_dim) {
    auto dims = input.Dims();
    dims.push_back(embedding_dim);
    return dims;
}

AclTensor DescribeIndices(Tensor &input, int64_t num_tokens) {
    // All index positions are independent and retain their order after flattening.
    const int64_t dims[]{num_tokens};
    const int64_t strides[]{1};
    const auto dtype = input.Dtype() == DataType::kINT64 ? ACL_INT64 : ACL_INT32;
    return DescribeTensor(input, dims, strides, dims, dtype);
}

AclTensor DescribeRows(Tensor &tensor, int64_t rows, int64_t embedding_dim) {
    const int64_t dims[]{rows, embedding_dim};
    const int64_t strides[]{embedding_dim, 1};
    return DescribeTensor(tensor, dims, strides, dims);
}

std::shared_ptr<Tensor> EmbeddingForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight) {
    const auto device = weight->GetDevice();
    CheckIndices(*input, device);
    CHECK_EQ(weight->Dims().size(), 2u);
    // FP32 matches the master weights used by GPT-2 autocast. BF16 and FP16 embedding
    // weights are deferred to Phase 3 model operator coverage.
    CHECK(weight->Dtype() == DataType::kFLOAT32) << "Ascend Embedding supports FP32 weights";
    const int64_t vocab_size = weight->Dims()[0];
    const int64_t embedding_dim = weight->Dims()[1];
    auto output = std::make_shared<Tensor>(EmbeddingOutputDims(*input, embedding_dim), weight->Dtype(), device);
    if (output->NumElements() == 0) {
        return output;
    }

    const auto num_tokens = static_cast<int64_t>(input->NumElements());
    auto indices_desc = DescribeIndices(*input, num_tokens);
    auto weight_desc = DescribeRows(*weight, vocab_size, embedding_dim);
    auto output_desc = DescribeRows(*output, num_tokens, embedding_dim);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnEmbeddingGetWorkspaceSize(weight_desc.get(), indices_desc.get(), output_desc.get(), size,
                                                  executor);
        },
        aclnnEmbedding);
    return output;
}

std::shared_ptr<Tensor> EmbeddingBackward(const std::shared_ptr<Tensor> &input, const std::vector<int64_t> &weight_dims,
                                          const std::shared_ptr<Tensor> &grad_output) {
    const auto device = grad_output->GetDevice();
    CheckIndices(*input, device);
    CHECK_EQ(weight_dims.size(), 2u);
    CHECK(grad_output->Dtype() == DataType::kFLOAT32) << "Ascend Embedding supports FP32 gradients";
    const int64_t vocab_size = weight_dims[0];
    const int64_t embedding_dim = weight_dims[1];
    CHECK(grad_output->Dims() == EmbeddingOutputDims(*input, embedding_dim));
    auto grad_weight = std::make_shared<Tensor>(weight_dims, grad_output->Dtype(), device);
    if (grad_weight->NumElements() == 0) {
        return grad_weight;
    }
    if (input->NumElements() == 0) {
        grad_weight->Fill(0.0f);
        return grad_weight;
    }

    const auto num_tokens = static_cast<int64_t>(input->NumElements());
    auto indices_desc = DescribeIndices(*input, num_tokens);
    auto grad_output_desc = DescribeRows(*grad_output, num_tokens, embedding_dim);
    auto grad_weight_desc = DescribeRows(*grad_weight, vocab_size, embedding_dim);
    // CANN takes the no-padding sentinel (-1) in a uint64_t argument.
    constexpr auto kNoPaddingIdx = std::numeric_limits<uint64_t>::max();
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnEmbeddingDenseBackwardGetWorkspaceSize(grad_output_desc.get(), indices_desc.get(),
                                                               static_cast<uint64_t>(vocab_size), kNoPaddingIdx, false,
                                                               grad_weight_desc.get(), size, executor);
        },
        aclnnEmbeddingDenseBackward);
    return grad_weight;
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, EmbeddingForward, EmbeddingForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, EmbeddingBackward, EmbeddingBackward)

} // namespace
} // namespace infini_train::kernels::ascend
