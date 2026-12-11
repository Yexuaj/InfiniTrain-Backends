#include <cstdint>
#include <memory>

#include "aclnnop/aclnn_apply_adam_w_v2.h"

#include "infini_train/include/dispatcher.h"
#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

void AdamAccumulateGrad(const std::shared_ptr<Tensor> &grad, const std::shared_ptr<Tensor> &param,
                        const std::shared_ptr<Tensor> &m, const std::shared_ptr<Tensor> &v, float learning_rate,
                        float beta1, float beta2, float eps, int64_t step) {
    const auto device = param->GetDevice();
    const auto dtype = param->Dtype();
    CHECK(grad->GetDevice() == device && m->GetDevice() == device && v->GetDevice() == device);
    CHECK(grad->Dims() == param->Dims() && m->Dims() == param->Dims() && v->Dims() == param->Dims());
    CHECK(m->Dtype() == dtype && v->Dtype() == dtype);
    CHECK_GT(step, 0);
    if (param->NumElements() == 0) {
        return;
    }

    Tensor host_step({1}, DataType::kINT64, Device());
    // The CANN fused kernel advances the completed-step count for bias correction.
    *static_cast<int64_t *>(host_step.DataPtr()) = step - 1;
    // This synchronous H2D copy runs once per parameter tensor. Caching the step scalar
    // on device to avoid these host waits is a performance follow-up after PR #1.
    auto device_step = host_step.To(device);
    const int64_t step_shape[]{1};
    auto step_desc = DescribeTensor(device_step, step_shape, step_shape, step_shape, ACL_INT64);
    auto gradient = CastIfNeeded(grad, dtype);
    auto grad_desc = DescribeContiguousTensor(*gradient);
    auto param_desc = DescribeContiguousTensor(*param);
    auto m_desc = DescribeContiguousTensor(*m);
    auto v_desc = DescribeContiguousTensor(*v);
    // Zero weight decay gives the framework's Adam update with bias correction.
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnApplyAdamWV2GetWorkspaceSize(param_desc.get(), m_desc.get(), v_desc.get(), nullptr,
                                                     grad_desc.get(), step_desc.get(), learning_rate, beta1, beta2,
                                                     0.0f, eps, false, false, size, executor);
        },
        aclnnApplyAdamWV2);
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, AdamAccumulateGrad, AdamAccumulateGrad)

} // namespace
} // namespace infini_train::kernels::ascend
