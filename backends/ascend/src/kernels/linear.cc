#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#include "aclnnop/aclnn_add.h"

#include "infini_train/include/dispatcher.h"

#include "kernels/aclnn_utils.h"
#include "kernels/matmul.h"
#include "kernels/reduction.h"

namespace infini_train::kernels::ascend {
namespace {

using enum GemmTranspose;

Tensor FlattenToMatrix(const Tensor &tensor) {
    const auto &dims = tensor.Dims();
    CHECK_GE(dims.size(), 2u) << "Ascend Linear expects at least two input dimensions";
    const auto rows = std::accumulate(dims.begin(), dims.end() - 1, int64_t{1}, std::multiplies<int64_t>{});
    // Collapse all leading dimensions without copying the input storage.
    return Tensor(tensor, 0, {rows, dims.back()});
}

void AddBias(Tensor &matrix, Tensor &bias) {
    auto matrix_desc = DescribeContiguousTensor(matrix);
    auto bias_desc = DescribeContiguousTensor(bias);
    float one = 1.0f;
    std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha(aclCreateScalar(&one, ACL_FLOAT), aclDestroyScalar);
    CHECK(alpha != nullptr) << aclGetRecentErrMsg();
    RunOperator(
        matrix.GetDevice(),
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnInplaceAddGetWorkspaceSize(matrix_desc.get(), bias_desc.get(), alpha.get(), size, executor);
        },
        aclnnInplaceAdd);
}

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                                      bool transpose, const std::shared_ptr<Tensor> &bias) {
    auto input_matrix = FlattenToMatrix(*input);
    const auto &weight_dims = weight->Dims();
    CHECK_EQ(weight_dims.size(), 2u) << "Ascend Linear requires a matrix as weight";
    const int64_t out_features = weight_dims[transpose ? 0 : 1];
    if (bias) {
        CHECK(bias->Dims() == std::vector<int64_t>{out_features})
            << "Ascend Linear bias shape must match output features";
        CHECK(bias->Dtype() == input->Dtype()) << "Ascend Linear bias and input must share a dtype";
        CHECK(bias->GetDevice() == input->GetDevice()) << "Ascend Linear bias and input must be on the same device";
    }

    // With bias, keep the product in FP32 until after the addition.
    const auto product_dtype = bias ? DataType::kFLOAT32 : input->Dtype();
    auto output_matrix
        = MultiplyMatrices(input_matrix, *weight, kNoTranspose, transpose ? kTranspose : kNoTranspose, product_dtype);
    if (bias && output_matrix->NumElements() != 0) {
        auto bias_for_add = CastIfNeeded(bias, product_dtype);
        AddBias(*output_matrix, *bias_for_add);
    }
    output_matrix = CastIfNeeded(output_matrix, input->Dtype());
    auto output_dims = input->Dims();
    output_dims.back() = out_features;
    return std::make_shared<Tensor>(*output_matrix, 0, output_dims);
}

void CheckGradOutputShape(const Tensor &grad_output, std::vector<int64_t> expected_dims, int64_t out_features) {
    CHECK_GE(expected_dims.size(), 2u);
    expected_dims.back() = out_features;
    CHECK(grad_output.Dims() == expected_dims) << "Ascend Linear output gradient shape must match the forward output";
}

std::shared_ptr<Tensor> LinearBackwardInput(const std::shared_ptr<Tensor> &weight,
                                            const std::shared_ptr<Tensor> &grad_output, bool transpose,
                                            int64_t in_features, int64_t out_features,
                                            const std::vector<int64_t> &input_dims) {
    CheckGradOutputShape(*grad_output, input_dims, out_features);
    CHECK_EQ(input_dims.back(), in_features);
    const auto &weight_dims = weight->Dims();
    CHECK_EQ(weight_dims.size(), 2u);
    CHECK_EQ(weight_dims[transpose ? 1 : 0], in_features);
    CHECK_EQ(weight_dims[transpose ? 0 : 1], out_features);

    // The module's weight layout gives dX = dY * W.
    auto dy = CastIfNeeded(grad_output, weight->Dtype());
    auto grad_output_matrix = FlattenToMatrix(*dy);
    auto grad_input = MultiplyMatrices(grad_output_matrix, *weight, kNoTranspose, transpose ? kNoTranspose : kTranspose,
                                       DataType::kFLOAT32);
    return std::make_shared<Tensor>(*grad_input, 0, input_dims);
}

std::shared_ptr<Tensor> LinearBackwardWeight(const std::shared_ptr<Tensor> &input,
                                             const std::shared_ptr<Tensor> &grad_output, bool transpose,
                                             int64_t in_features, int64_t out_features) {
    CheckGradOutputShape(*grad_output, input->Dims(), out_features);
    CHECK_EQ(input->Dims().back(), in_features);

    auto input_matrix = FlattenToMatrix(*input);
    auto dy = CastIfNeeded(grad_output, input->Dtype());
    auto grad_output_matrix = FlattenToMatrix(*dy);
    // Return dW in the original weight layout.
    if (transpose) {
        return MultiplyMatrices(grad_output_matrix, input_matrix, kTranspose, kNoTranspose, DataType::kFLOAT32);
    }
    return MultiplyMatrices(input_matrix, grad_output_matrix, kTranspose, kNoTranspose, DataType::kFLOAT32);
}

std::shared_ptr<Tensor> LinearBackwardBias(const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
    auto grad_output_matrix = FlattenToMatrix(*grad_output);
    CHECK_EQ(grad_output_matrix.Dims().back(), out_features);
    CHECK(grad_output->Dtype() == DataType::kFLOAT32 || grad_output->Dtype() == DataType::kBFLOAT16)
        << "Ascend Linear bias backward supports FP32 and BF16";
    const auto device = grad_output->GetDevice();
    auto grad_bias = std::make_shared<Tensor>(std::vector<int64_t>{out_features}, DataType::kFLOAT32, device);
    if (grad_bias->NumElements() == 0) {
        return grad_bias;
    }
    if (grad_output_matrix.NumElements() == 0) {
        grad_bias->Fill(0.0f);
        return grad_bias;
    }

    // Sum rows to produce one bias gradient per output feature.
    const int64_t row_axes[]{0};
    ReduceSum(grad_output_matrix, *grad_bias, row_axes, false);
    return grad_bias;
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LinearForward, LinearForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LinearBackwardInput, LinearBackwardInput)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LinearBackwardWeight, LinearBackwardWeight)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LinearBackwardBias, LinearBackwardBias)

} // namespace
} // namespace infini_train::kernels::ascend
