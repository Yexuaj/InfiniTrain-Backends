#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include "aclnnop/aclnn_cast.h"
#include "aclnnop/aclnn_cross_entropy_loss.h"
#include "aclnnop/aclnn_cross_entropy_loss_grad.h"
#include "aclnnop/aclnn_gather.h"
#include "aclnnop/aclnn_logsoftmax.h"
#include "aclnnop/aclnn_scatter.h"

#include "infini_train/include/dispatcher.h"
#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

constexpr int64_t kNoIgnoreLabel = -1;

void CheckLogitsDtype(DataType dtype) {
    CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16) << "Ascend CrossEntropy supports FP32 and BF16";
}

std::vector<int64_t> CrossEntropyMatrixShape(const Tensor &input, const Tensor &target) {
    CHECK_GE(input.Dims().size(), 2u);
    CHECK(input.GetDevice() == target.GetDevice());
    CheckLogitsDtype(input.Dtype());
    CHECK(target.Dtype() == DataType::kINT64 || target.Dtype() == DataType::kUINT8);
    const auto classes = input.Dims().back();
    CHECK_GT(classes, 0);
    const auto rows = static_cast<int64_t>(input.NumElements()) / classes;
    CHECK_EQ(target.NumElements(), rows) << "CrossEntropy needs one label per logits row";
    return {rows, classes};
}

AclTensor DescribeLabels(Tensor &target, int64_t rows, aclDataType dtype) {
    const int64_t dims[]{rows};
    const int64_t strides[]{1};
    return DescribeTensor(target, dims, strides, dims, dtype);
}

std::shared_ptr<Tensor> LongLabels(const std::shared_ptr<Tensor> &target, int64_t rows) {
    if (target->Dtype() == DataType::kINT64) {
        return target;
    }

    // The framework accepts UINT8 labels. Both CANN calls consume INT64 indices.
    auto labels = std::make_shared<Tensor>(std::vector<int64_t>{rows}, DataType::kINT64, target->GetDevice());
    auto src = DescribeLabels(*target, rows, ACL_UINT8);
    auto dst = DescribeLabels(*labels, rows, ACL_INT64);
    RunOperator(
        target->GetDevice(),
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnCastGetWorkspaceSize(src.get(), ACL_INT64, dst.get(), size, executor);
        },
        aclnnCast);
    return labels;
}

std::shared_ptr<Tensor> CrossEntropyForward(const std::shared_ptr<Tensor> &input,
                                            const std::shared_ptr<Tensor> &target) {
    const auto matrix_shape = CrossEntropyMatrixShape(*input, *target);
    const auto device = input->GetDevice();
    auto loss = std::make_shared<Tensor>(std::vector<int64_t>{}, DataType::kFLOAT32, device);
    if (matrix_shape[0] == 0) {
        loss->Fill(std::numeric_limits<float>::quiet_NaN());
        return CastIfNeeded(loss, input->Dtype());
    }

    auto logits = CastIfNeeded(input, DataType::kFLOAT32);
    auto labels = LongLabels(target, matrix_shape[0]);
    // Collapse the leading token axes into rows for CANN's indexed loss.
    Tensor logits_matrix(*logits, 0, matrix_shape);
    Tensor log_probs(matrix_shape, DataType::kFLOAT32, device);
    Tensor zloss({1}, DataType::kFLOAT32, device);
    Tensor zloss_lse({matrix_shape[0]}, DataType::kFLOAT32, device);
    auto logits_desc = DescribeContiguousTensor(logits_matrix);
    auto labels_desc = DescribeLabels(*labels, matrix_shape[0], ACL_INT64);
    auto loss_desc = DescribeContiguousTensor(*loss);
    auto log_probs_desc = DescribeContiguousTensor(log_probs);
    auto zloss_desc = DescribeContiguousTensor(zloss);
    auto lse_desc = DescribeContiguousTensor(zloss_lse);
    char mean[] = "mean";
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnCrossEntropyLossGetWorkspaceSize(
                logits_desc.get(), labels_desc.get(), nullptr, mean, kNoIgnoreLabel, 0.0, 0.0, false, loss_desc.get(),
                log_probs_desc.get(), zloss_desc.get(), lse_desc.get(), size, executor);
        },
        aclnnCrossEntropyLoss);
    return CastIfNeeded(loss, input->Dtype());
}

std::shared_ptr<Tensor> CrossEntropyBackward(const std::shared_ptr<Tensor> &input,
                                             const std::shared_ptr<Tensor> &target,
                                             const std::shared_ptr<Tensor> &grad_output) {
    const auto matrix_shape = CrossEntropyMatrixShape(*input, *target);
    const auto device = input->GetDevice();
    CHECK(grad_output->GetDevice() == device && grad_output->Dims().empty());
    CheckLogitsDtype(grad_output->Dtype());
    auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
    if (matrix_shape[0] == 0) {
        return CastIfNeeded(grad_input, grad_output->Dtype());
    }

    auto logits = CastIfNeeded(input, DataType::kFLOAT32);
    auto dy = CastIfNeeded(grad_output, DataType::kFLOAT32);
    auto labels = LongLabels(target, matrix_shape[0]);
    Tensor logits_matrix(*logits, 0, matrix_shape);
    Tensor grad_matrix(*grad_input, 0, matrix_shape);
    Tensor log_probs(matrix_shape, DataType::kFLOAT32, device);
    auto logits_desc = DescribeContiguousTensor(logits_matrix);
    auto log_probs_desc = DescribeContiguousTensor(log_probs);
    // Autograd saves logits and labels, so reconstruct log probabilities in backward.
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnLogSoftmaxGetWorkspaceSize(logits_desc.get(), 1, log_probs_desc.get(), size, executor);
        },
        aclnnLogSoftmax);

    auto labels_desc = DescribeLabels(*labels, matrix_shape[0], ACL_INT64);
    // The reduced gradient is a rank-0 tensor in the backward API.
    auto dy_desc = DescribeTensor(*dy, {}, {}, {});
    auto dx_desc = DescribeContiguousTensor(grad_matrix);
    char mean[] = "mean";
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnCrossEntropyLossGradGetWorkspaceSize(dy_desc.get(), log_probs_desc.get(), labels_desc.get(),
                                                              nullptr, nullptr, nullptr, mean, kNoIgnoreLabel, 0.0, 0.0,
                                                              dx_desc.get(), size, executor);
        },
        aclnnCrossEntropyLossGrad);
    return CastIfNeeded(grad_input, grad_output->Dtype());
}

std::shared_ptr<Tensor> GatherForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &index,
                                     int64_t dim) {
    CHECK(input->GetDevice() == index->GetDevice() && input->Dims().size() == index->Dims().size());
    CHECK(index->Dtype() == DataType::kINT32 || index->Dtype() == DataType::kINT64);
    auto result = std::make_shared<Tensor>(index->Dims(), input->Dtype(), input->GetDevice());
    if (result->NumElements() != 0) {
        auto source = DescribeContiguousTensor(*input);
        auto ids = DescribeContiguousTensor(*index);
        auto output = DescribeContiguousTensor(*result);
        RunOperator(input->GetDevice(),
                    [&](uint64_t *size, aclOpExecutor **executor) {
                        return aclnnGatherGetWorkspaceSize(source.get(), dim, ids.get(), output.get(), size, executor);
                    },
                    aclnnGather);
    }
    return result;
}

std::shared_ptr<Tensor> VocabParallelCrossEntropyBackward(const std::shared_ptr<Tensor> &grad_output,
                                                         const std::shared_ptr<Tensor> &softmax_local,
                                                         const std::shared_ptr<Tensor> &target_mask,
                                                         const std::shared_ptr<Tensor> &masked_target,
                                                         const std::shared_ptr<Tensor> &valid_mask,
                                                         int64_t vocab_local, int64_t vocab_original, float smoothing) {
    const auto device = softmax_local->GetDevice();
    CHECK_GT(vocab_local, 0);
    CHECK_GT(vocab_original, 0);
    CHECK_EQ(softmax_local->Dims().back(), vocab_local);
    const auto rows = static_cast<int64_t>(softmax_local->NumElements() / vocab_local);
    CHECK_EQ(masked_target->NumElements(), rows);
    CHECK_EQ(target_mask->NumElements(), rows);
    CHECK_EQ(valid_mask->NumElements(), vocab_local);
    CHECK(grad_output->NumElements() == 1 || grad_output->NumElements() == rows);
    CHECK(masked_target->Dtype() == DataType::kINT64);
    const auto dtype = softmax_local->Dtype();
    if (rows == 0) {
        return std::make_shared<Tensor>(softmax_local->Dims(), dtype, device);
    }

    const auto dy = CastIfNeeded(grad_output, dtype)->View({static_cast<int64_t>(grad_output->NumElements()), 1});
    const auto valid = valid_mask->View({1, vocab_local});
    auto probability = softmax_local->View({rows, vocab_local});
    if (smoothing > 0.0f) {
        probability = probability->Add(-smoothing / vocab_original);
    }
    auto result = probability->Mul(dy);

    // Subtract the target term only on the rank that owns the label.
    auto row_scale = target_mask->View({rows, 1})->Add(-1.0f)->Mul(1.0f - smoothing)->Mul(dy);
    const auto indices = masked_target->View({rows, 1});
    auto dx = DescribeContiguousTensor(*result);
    auto target = DescribeContiguousTensor(*indices);
    auto delta = DescribeContiguousTensor(*row_scale);
    constexpr int64_t kScatterAdd = 1;
    RunOperator(device,
                [&](uint64_t *size, aclOpExecutor **executor) {
                    return aclnnInplaceScatterGetWorkspaceSize(dx.get(), 1, target.get(), delta.get(), kScatterAdd,
                                                               size, executor);
                },
                aclnnInplaceScatter);
    // Padded vocabulary columns contribute no gradient.
    return result->Mul(valid)->View(softmax_local->Dims());
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, GatherForward, GatherForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, VocabParallelCrossEntropyBackward, VocabParallelCrossEntropyBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, CrossEntropyForward, CrossEntropyForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, CrossEntropyBackward, CrossEntropyBackward)

} // namespace
} // namespace infini_train::kernels::ascend
