#include <cstdint>
#include <memory>
#include <tuple>
#include <vector>

#include "aclnnop/aclnn_layer_norm.h"
#include "aclnnop/aclnn_layer_norm_backward.h"

#include "infini_train/include/dispatcher.h"
#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

using LayerNormResult = std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>;

void CheckLayerNormDtype(DataType dtype) {
    CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kFLOAT16 || dtype == DataType::kBFLOAT16)
        << "Ascend LayerNorm supports FP32, FP16 and BF16";
}

std::vector<int64_t> CheckLayerNormInputs(const Tensor &input, const Tensor &weight, const Tensor &bias) {
    const auto &dims = input.Dims();
    CHECK_EQ(dims.size(), 3u) << "Ascend LayerNorm expects [batch, sequence, features]";
    CHECK_GT(dims[2], 0) << "Ascend LayerNorm requires a positive feature count";
    CHECK_EQ(weight.Dims().size(), 1u);
    CHECK_EQ(bias.Dims().size(), 1u);
    CHECK_GE(weight.Dims()[0], dims[2]);
    CHECK_GE(bias.Dims()[0], dims[2]);
    CHECK(input.GetDevice() == weight.GetDevice() && input.GetDevice() == bias.GetDevice());
    CheckLayerNormDtype(input.Dtype());
    CheckLayerNormDtype(weight.Dtype());
    CheckLayerNormDtype(bias.Dtype());
    return {dims[0], dims[1]};
}

AclTensor DescribeAffinePrefix(Tensor &tensor, int64_t features) {
    // MACA uses the first H entries of each affine parameter.
    const int64_t dims[]{features};
    const int64_t strides[]{1};
    return DescribeTensor(tensor, dims, strides, dims);
}

AclTensor DescribeStats(Tensor &stats) {
    // CANN keeps the normalized axis as a singleton. The framework stores [B, S].
    const int64_t dims[]{stats.Dims()[0], stats.Dims()[1], 1};
    const int64_t strides[]{dims[1], 1, 1};
    return DescribeTensor(stats, dims, strides, dims);
}

LayerNormResult LayerNormForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                                 const std::shared_ptr<Tensor> &bias, float eps) {
    const auto stats_dims = CheckLayerNormInputs(*input, *weight, *bias);
    const auto device = input->GetDevice();
    auto mean = std::make_shared<Tensor>(stats_dims, DataType::kFLOAT32, device);
    auto rstd = std::make_shared<Tensor>(stats_dims, DataType::kFLOAT32, device);
    if (input->NumElements() == 0) {
        return {std::make_shared<Tensor>(input->Dims(), input->Dtype(), device), mean, rstd};
    }

    // Keep normalization and the affine transform in FP32, as in the MACA math.
    auto x = CastIfNeeded(input, DataType::kFLOAT32);
    auto w = CastIfNeeded(weight, DataType::kFLOAT32);
    auto b = CastIfNeeded(bias, DataType::kFLOAT32);
    auto output = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
    const int64_t features = input->Dims()[2];
    const std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> shape(aclCreateIntArray(&features, 1),
                                                                           aclDestroyIntArray);
    CHECK(shape != nullptr) << aclGetRecentErrMsg();
    auto x_desc = DescribeContiguousTensor(*x);
    auto w_desc = DescribeAffinePrefix(*w, features);
    auto b_desc = DescribeAffinePrefix(*b, features);
    auto out_desc = DescribeContiguousTensor(*output);
    auto mean_desc = DescribeStats(*mean);
    auto rstd_desc = DescribeStats(*rstd);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnLayerNormGetWorkspaceSize(x_desc.get(), shape.get(), w_desc.get(), b_desc.get(), eps,
                                                  out_desc.get(), mean_desc.get(), rstd_desc.get(), size, executor);
        },
        aclnnLayerNorm);
    return {CastIfNeeded(output, input->Dtype()), mean, rstd};
}

LayerNormResult LayerNormBackward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                                  const std::shared_ptr<Tensor> &bias, const std::shared_ptr<Tensor> &mean,
                                  const std::shared_ptr<Tensor> &rstd, const std::shared_ptr<Tensor> &grad_output) {
    const auto stats_dims = CheckLayerNormInputs(*input, *weight, *bias);
    const auto device = input->GetDevice();
    CHECK(grad_output->Dims() == input->Dims());
    CHECK(grad_output->GetDevice() == device && mean->GetDevice() == device && rstd->GetDevice() == device);
    CHECK(mean->Dims() == stats_dims && rstd->Dims() == stats_dims);
    CHECK(mean->Dtype() == DataType::kFLOAT32 && rstd->Dtype() == DataType::kFLOAT32);
    CheckLayerNormDtype(grad_output->Dtype());

    auto grad_input = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
    auto grad_weight = std::make_shared<Tensor>(weight->Dims(), DataType::kFLOAT32, device);
    auto grad_bias = std::make_shared<Tensor>(bias->Dims(), DataType::kFLOAT32, device);
    const int64_t features = input->Dims()[2];
    const bool empty = input->NumElements() == 0;
    // CANN writes the active prefix. Unused entries and empty reductions stay zero.
    if (empty || weight->Dims()[0] > features) {
        grad_weight->Fill(0.0f);
    }
    if (empty || bias->Dims()[0] > features) {
        grad_bias->Fill(0.0f);
    }

    if (!empty) {
        // Preserve FP32 upstream gradients from autocast Matmul and Linear.
        auto dy = CastIfNeeded(grad_output, DataType::kFLOAT32);
        auto x = CastIfNeeded(input, DataType::kFLOAT32);
        auto w = CastIfNeeded(weight, DataType::kFLOAT32);
        auto b = CastIfNeeded(bias, DataType::kFLOAT32);
        const std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> shape(aclCreateIntArray(&features, 1),
                                                                               aclDestroyIntArray);
        const bool outputs[]{true, true, true};
        const std::unique_ptr<aclBoolArray, decltype(&aclDestroyBoolArray)> mask(aclCreateBoolArray(outputs, 3),
                                                                                aclDestroyBoolArray);
        CHECK(shape != nullptr && mask != nullptr) << aclGetRecentErrMsg();
        auto dy_desc = DescribeContiguousTensor(*dy);
        auto x_desc = DescribeContiguousTensor(*x);
        auto w_desc = DescribeAffinePrefix(*w, features);
        auto b_desc = DescribeAffinePrefix(*b, features);
        auto mean_desc = DescribeStats(*mean);
        auto rstd_desc = DescribeStats(*rstd);
        auto dx_desc = DescribeContiguousTensor(*grad_input);
        auto dw_desc = DescribeAffinePrefix(*grad_weight, features);
        auto db_desc = DescribeAffinePrefix(*grad_bias, features);
        RunOperator(
            device,
            [&](uint64_t *size, aclOpExecutor **executor) {
                return aclnnLayerNormBackwardGetWorkspaceSize(dy_desc.get(), x_desc.get(), shape.get(), mean_desc.get(),
                                                              rstd_desc.get(), w_desc.get(), b_desc.get(), mask.get(),
                                                              dx_desc.get(), dw_desc.get(), db_desc.get(), size,
                                                              executor);
            },
            aclnnLayerNormBackward);
    }

    return {CastIfNeeded(grad_input, input->Dtype()), CastIfNeeded(grad_weight, weight->Dtype()),
            CastIfNeeded(grad_bias, bias->Dtype())};
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LayerNormForward, LayerNormForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LayerNormBackward, LayerNormBackward)

} // namespace
} // namespace infini_train::kernels::ascend
