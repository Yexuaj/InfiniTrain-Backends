#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_cos.h"
#include "aclnnop/aclnn_div.h"
#include "aclnnop/aclnn_eq_scalar.h"
#include "aclnnop/aclnn_eq_tensor.h"
#include "aclnnop/aclnn_exp.h"
#include "aclnnop/aclnn_ge_tensor.h"
#include "aclnnop/aclnn_gt_scalar.h"
#include "aclnnop/aclnn_gt_tensor.h"
#include "aclnnop/aclnn_le_scalar.h"
#include "aclnnop/aclnn_le_tensor.h"
#include "aclnnop/aclnn_log.h"
#include "aclnnop/aclnn_logical_and.h"
#include "aclnnop/aclnn_logical_or.h"
#include "aclnnop/aclnn_lt_tensor.h"
#include "aclnnop/aclnn_mul.h"
#include "aclnnop/aclnn_neg.h"
#include "aclnnop/aclnn_pow.h"
#include "aclnnop/aclnn_reciprocal.h"
#include "aclnnop/aclnn_rsqrt.h"
#include "aclnnop/aclnn_s_where.h"
#include "aclnnop/aclnn_sigmoid.h"
#include "aclnnop/aclnn_sigmoid_backward.h"
#include "aclnnop/aclnn_sin.h"
#include "aclnnop/aclnn_sub.h"
#include "aclnnop/aclnn_tanh.h"
#include "aclnnop/aclnn_tanh_backward.h"
#include "aclnnop/aclnn_zero.h"

#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"
#include "infini_train/include/utils/string_utils.h"

#include "kernels/aclnn_utils.h"
#include "kernels/reduction.h"

namespace infini_train::kernels::ascend {
namespace {

void CheckElementwiseDtype(DataType dtype) {
    CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16) << "Ascend elementwise supports FP32 and BF16";
}

std::vector<int64_t> AlignBroadcastShape(const std::vector<int64_t> &lhs_dims, const std::vector<int64_t> &rhs_dims,
                                         const char *op = "Ascend") {
    CHECK_GE(lhs_dims.size(), rhs_dims.size())
        << op << " broadcasts the right operand to the left shape, got " << utils::DimsToString(lhs_dims) << " and "
        << utils::DimsToString(rhs_dims);
    std::vector<int64_t> aligned_dims(lhs_dims.size(), 1);
    std::copy(rhs_dims.begin(), rhs_dims.end(), aligned_dims.end() - rhs_dims.size());
    for (size_t axis = 0; axis < lhs_dims.size(); ++axis) {
        CHECK(aligned_dims[axis] == 1 || aligned_dims[axis] == lhs_dims[axis])
            << op << " cannot broadcast right operand on axis " << axis << ", got " << utils::DimsToString(lhs_dims)
            << " and " << utils::DimsToString(rhs_dims);
    }
    return aligned_dims;
}

void CheckComparisonDtype(const char *op, DataType dtype) {
    CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16 || dtype == DataType::kINT64)
        << op << " received " << kDataTypeToDesc.at(dtype) << "; Ascend supports FP32, BF16 and INT64";
}

// A BOOL-only API writes to a byte per element, then casts to the dispatcher's numeric dtype.
template <auto Prepare, auto Launch, bool BoolOutput, typename Right>
std::shared_ptr<Tensor> SubmitComparison(Tensor &lhs, Right rhs) {
    const auto device = lhs.GetDevice();
    const auto dtype = lhs.Dtype();
    if (lhs.NumElements() == 0) {
        return std::make_shared<Tensor>(lhs.Dims(), dtype, device);
    }
    auto output = std::make_shared<Tensor>(lhs.Dims(), BoolOutput ? DataType::kBOOL : dtype, device);
    auto self = DescribeContiguousTensor(lhs);
    auto out = DescribeContiguousTensor(*output);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) { return Prepare(self.get(), rhs, out.get(), size, executor); },
        Launch);
    return CastIfNeeded(output, dtype);
}

template <auto Prepare, auto Launch, bool BoolOutput = false>
std::shared_ptr<Tensor> CompareTensors(const char *op, const std::shared_ptr<Tensor> &a,
                                       const std::shared_ptr<Tensor> &b) {
    const auto device = a->GetDevice();
    CHECK(device == b->GetDevice()) << op << " requires both operands on the same device, got " << device << " and "
                                    << b->GetDevice();
    CheckComparisonDtype(op, a->Dtype());
    CheckComparisonDtype(op, b->Dtype());
    const auto aligned_dims = AlignBroadcastShape(a->Dims(), b->Dims(), op);
    const auto dtype = PromoteDataTypes(a->Dtype(), b->Dtype());
    core::DeviceGuard guard(device);
    if (a->NumElements() == 0) {
        return std::make_shared<Tensor>(a->Dims(), dtype, device);
    }

    auto lhs = a->Dtype() == dtype ? a : CastIfNeeded(a->Detach(), dtype);
    auto rhs = b->Dtype() == dtype ? b : CastIfNeeded(b->Detach(), dtype);
    Tensor aligned_rhs(*rhs, 0, aligned_dims);
    auto other = DescribeContiguousTensor(aligned_rhs);
    return SubmitComparison<Prepare, Launch, BoolOutput>(*lhs, other.get());
}

template <auto Prepare, auto Launch, bool BoolOutput = false>
std::shared_ptr<Tensor> CompareScalar(const char *op, const std::shared_ptr<Tensor> &input, float scalar) {
    const auto dtype = input->Dtype();
    CheckComparisonDtype(op, dtype);
    core::DeviceGuard guard(input->GetDevice());
    auto other = DescribeNumberScalar(scalar, dtype, op);
    return SubmitComparison<Prepare, Launch, BoolOutput>(*input, other.get());
}

std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return CompareTensors<aclnnEqTensorGetWorkspaceSize, aclnnEqTensor, true>("EqualsForward", a, b);
}

std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return CompareTensors<aclnnLtTensorGetWorkspaceSize, aclnnLtTensor, true>("LtForward", a, b);
}

std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return CompareTensors<aclnnLeTensorGetWorkspaceSize, aclnnLeTensor>("LeForward", a, b);
}

std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    return CompareScalar<aclnnLeScalarGetWorkspaceSize, aclnnLeScalar>("LeScalarForward", input, scalar);
}

std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return CompareTensors<aclnnGtTensorGetWorkspaceSize, aclnnGtTensor>("GtForward", a, b);
}

std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    return CompareScalar<aclnnGtScalarGetWorkspaceSize, aclnnGtScalar, true>("GtScalarForward", input, scalar);
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return CompareTensors<aclnnGeTensorGetWorkspaceSize, aclnnGeTensor, true>("GeForward", a, b);
}

std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    // The numeric ACLNN path implements nonzero truth, including NaN and infinities.
    return CompareTensors<aclnnLogicalAndGetWorkspaceSize, aclnnLogicalAnd>("AndForward", a, b);
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return CompareTensors<aclnnLogicalOrGetWorkspaceSize, aclnnLogicalOr>("OrForward", a, b);
}

template <auto Prepare, auto Launch>
std::shared_ptr<Tensor> AddOrSub(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    const auto device = a->GetDevice();
    CHECK(device == b->GetDevice()) << "Ascend Add requires both operands on the same device";
    CheckElementwiseDtype(a->Dtype());
    CheckElementwiseDtype(b->Dtype());
    const auto aligned_b_dims = AlignBroadcastShape(a->Dims(), b->Dims());
    const auto dtype = PromoteDataTypes(a->Dtype(), b->Dtype());
    auto output = std::make_shared<Tensor>(a->Dims(), dtype, device);
    if (output->NumElements() == 0) {
        return output;
    }

    auto promoted_a = CastIfNeeded(a, dtype);
    auto promoted_b = CastIfNeeded(b, dtype);
    Tensor aligned_b(*promoted_b, 0, aligned_b_dims);
    auto a_desc = DescribeContiguousTensor(*promoted_a);
    auto b_desc = DescribeContiguousTensor(aligned_b);
    auto out_desc = DescribeContiguousTensor(*output);
    auto alpha = DescribeFloatingScalar(1.0f, DataType::kFLOAT32);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return Prepare(a_desc.get(), b_desc.get(), alpha.get(), out_desc.get(), size, executor);
        },
        Launch);
    return output;
}

std::shared_ptr<Tensor> AddForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return AddOrSub<aclnnAddGetWorkspaceSize, aclnnAdd>(a, b);
}

std::shared_ptr<Tensor> SubForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return AddOrSub<aclnnSubGetWorkspaceSize, aclnnSub>(a, b);
}

std::shared_ptr<Tensor> ReduceBroadcastGradient(Tensor &grad, const std::vector<int64_t> &dims) {
    const auto &out_dims = grad.Dims();
    const auto aligned_dims = AlignBroadcastShape(out_dims, dims);
    auto reduced = std::make_shared<Tensor>(dims, grad.Dtype(), grad.GetDevice());
    if (grad.NumElements() == 0) {
        reduced->Fill(0.0f);
        return reduced;
    }

    Tensor aligned_reduced(*reduced, 0, aligned_dims);
    std::vector<int64_t> axes;
    for (size_t axis = 0; axis < out_dims.size(); ++axis) {
        if (out_dims[axis] != aligned_dims[axis]) {
            axes.push_back(static_cast<int64_t>(axis));
        }
    }
    if (axes.empty()) {
        aligned_reduced.CopyFrom(grad);
    } else {
        ReduceSum(grad, aligned_reduced, axes, true);
    }
    return reduced;
}

std::shared_ptr<Tensor> CopyGradient(Tensor &grad) {
    auto copy = std::make_shared<Tensor>(grad.Dims(), grad.Dtype(), grad.GetDevice());
    copy->CopyFrom(grad);
    return copy;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackward(const std::shared_ptr<Tensor> &grad_output,
                                                                        const std::vector<int64_t> &a_dims,
                                                                        const std::vector<int64_t> &b_dims) {
    CHECK(grad_output->Dims() == a_dims) << "Ascend Add gradient shape must match the forward output";
    CheckElementwiseDtype(grad_output->Dtype());
    // Independently owned gradients allow in-place accumulation by either input.
    return {CopyGradient(*grad_output), ReduceBroadcastGradient(*grad_output, b_dims)};
}

std::shared_ptr<Tensor> AddScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    const auto dtype = input->Dtype();
    if (dtype != DataType::kINT64) {
        CheckElementwiseDtype(dtype);
    }
    const auto device = input->GetDevice();
    auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
    if (output->NumElements() == 0) {
        return output;
    }

    const auto value = DescribeNumberScalar(scalar, dtype);
    const auto alpha = DescribeNumberScalar(1.0f, dtype == DataType::kINT64 ? dtype : DataType::kFLOAT32);
    auto in_desc = DescribeContiguousTensor(*input);
    auto out_desc = DescribeContiguousTensor(*output);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnAddsGetWorkspaceSize(in_desc.get(), value.get(), alpha.get(), out_desc.get(), size, executor);
        },
        aclnnAdds);
    return output;
}

std::shared_ptr<Tensor> AddScalarBackward(const std::shared_ptr<Tensor> &grad_output) {
    return CopyGradient(*grad_output);
}

std::shared_ptr<Tensor> MulScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    const auto dtype = input->Dtype();
    CheckElementwiseDtype(dtype);
    const auto device = input->GetDevice();
    auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
    if (output->NumElements() == 0) {
        return output;
    }

    auto multiplier = DescribeFloatingScalar(scalar, dtype);
    auto in_desc = DescribeContiguousTensor(*input);
    auto out_desc = DescribeContiguousTensor(*output);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnMulsGetWorkspaceSize(in_desc.get(), multiplier.get(), out_desc.get(), size, executor);
        },
        aclnnMuls);
    return output;
}

std::shared_ptr<Tensor> MulScalarBackward(const std::shared_ptr<Tensor> &grad_output, float scalar) {
    // The derivative is the same scalar, applied in the incoming gradient dtype.
    return MulScalarForward(grad_output, scalar);
}

std::shared_ptr<Tensor> NegForward(const std::shared_ptr<Tensor> &input) { return MulScalarForward(input, -1.0f); }

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackward(const std::shared_ptr<Tensor> &grad_output,
                                                                        const std::vector<int64_t> &a_dims,
                                                                        const std::vector<int64_t> &b_dims) {
    auto [da, db] = AddBackward(grad_output, a_dims, b_dims);
    return {std::move(da), NegForward(db)};
}

template <auto Prepare, auto Launch>
std::shared_ptr<Tensor> MulOrDiv(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    const auto device = a->GetDevice();
    CHECK(device == b->GetDevice());
    CheckElementwiseDtype(a->Dtype());
    CheckElementwiseDtype(b->Dtype());
    const auto b_dims = AlignBroadcastShape(a->Dims(), b->Dims());
    const auto dtype = PromoteDataTypes(a->Dtype(), b->Dtype());
    auto output = std::make_shared<Tensor>(a->Dims(), dtype, device);
    if (output->NumElements() == 0) {
        return output;
    }

    auto lhs = CastIfNeeded(a, dtype);
    auto rhs = CastIfNeeded(b, dtype);
    Tensor aligned_rhs(*rhs, 0, b_dims);
    auto lhs_desc = DescribeContiguousTensor(*lhs);
    auto rhs_desc = DescribeContiguousTensor(aligned_rhs);
    auto out_desc = DescribeContiguousTensor(*output);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return Prepare(lhs_desc.get(), rhs_desc.get(), out_desc.get(), size, executor);
        },
        Launch);
    return output;
}

std::shared_ptr<Tensor> MulForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return MulOrDiv<aclnnMulGetWorkspaceSize, aclnnMul>(a, b);
}

std::shared_ptr<Tensor> DivForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return MulOrDiv<aclnnDivGetWorkspaceSize, aclnnDiv>(a, b);
}

template <auto Prepare, auto Launch>
std::shared_ptr<Tensor> UnaryForward(const std::shared_ptr<Tensor> &input) {
    CheckElementwiseDtype(input->Dtype());
    auto result = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    if (result->NumElements() != 0) {
        auto source = DescribeContiguousTensor(*input);
        auto output = DescribeContiguousTensor(*result);
        RunOperator(input->GetDevice(),
                    [&](uint64_t *size, aclOpExecutor **executor) {
                        return Prepare(source.get(), output.get(), size, executor);
                    },
                    Launch);
    }
    return result;
}

std::shared_ptr<Tensor> ExpForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForward<aclnnExpGetWorkspaceSize, aclnnExp>(input);
}

std::shared_ptr<Tensor> LogForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForward<aclnnLogGetWorkspaceSize, aclnnLog>(input);
}

void CheckFloatDtype(const char *op, DataType dtype) {
    CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16)
        << op << " received " << kDataTypeToDesc.at(dtype) << "; Ascend supports FP32 and BF16";
}

void CheckUnaryBackward(const char *op, const Tensor &dy, const Tensor &saved) {
    CHECK(dy.GetDevice() == saved.GetDevice())
        << op << " requires tensors on the same device, got dy=" << dy.GetDevice()
        << " and saved=" << saved.GetDevice();
    CHECK(dy.Dims() == saved.Dims()) << op << " gradient shape must match the saved tensor, got "
                                     << utils::DimsToString(dy.Dims()) << " and " << utils::DimsToString(saved.Dims());
    CheckFloatDtype(op, dy.Dtype());
    CheckFloatDtype(op, saved.Dtype());
}

std::shared_ptr<Tensor> ReciprocalForward(const std::shared_ptr<Tensor> &input) {
    CheckFloatDtype("ReciprocalForward", input->Dtype());
    core::DeviceGuard guard(input->GetDevice());
    return UnaryForward<aclnnReciprocalGetWorkspaceSize, aclnnReciprocal>(input);
}

std::shared_ptr<Tensor> SinForward(const std::shared_ptr<Tensor> &input) {
    CheckFloatDtype("SinForward", input->Dtype());
    core::DeviceGuard guard(input->GetDevice());
    return UnaryForward<aclnnSinGetWorkspaceSize, aclnnSin>(input);
}

std::shared_ptr<Tensor> CosForward(const std::shared_ptr<Tensor> &input) {
    CheckFloatDtype("CosForward", input->Dtype());
    core::DeviceGuard guard(input->GetDevice());
    return UnaryForward<aclnnCosGetWorkspaceSize, aclnnCos>(input);
}

// Evaluate both trig derivatives in FP32 for precision and signed-zero handling,
// then round to the promoted compute dtype before multiplying by dy.
std::shared_ptr<Tensor> SinBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &input) {
    CheckUnaryBackward("SinBackward", *dy, *input);
    core::DeviceGuard guard(input->GetDevice());
    const auto dtype = PromoteDataTypes(dy->Dtype(), input->Dtype());
    auto cosine = CosForward(CastIfNeeded(input, DataType::kFLOAT32));
    return MulForward(dy, CastIfNeeded(cosine, dtype));
}

std::shared_ptr<Tensor> SineWithSignedZero(const std::shared_ptr<Tensor> &input) {
    auto sine = SinForward(input);
    if (input->NumElements() == 0) {
        return sine;
    }

    // CANN Sin returns +0 for -0. Select the original input at both signed zeros.
    const auto device = input->GetDevice();
    auto is_zero = std::make_shared<Tensor>(input->Dims(), DataType::kBOOL, device);
    auto source = DescribeContiguousTensor(*input);
    auto mask = DescribeContiguousTensor(*is_zero);
    auto zero = DescribeFloatingScalar(0.0f, DataType::kFLOAT32);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnEqScalarGetWorkspaceSize(source.get(), zero.get(), mask.get(), size, executor);
        },
        aclnnEqScalar);

    auto corrected = std::make_shared<Tensor>(input->Dims(), DataType::kFLOAT32, device);
    auto native_sine = DescribeContiguousTensor(*sine);
    auto result = DescribeContiguousTensor(*corrected);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnSWhereGetWorkspaceSize(mask.get(), source.get(), native_sine.get(), result.get(), size,
                                               executor);
        },
        aclnnSWhere);
    return corrected;
}

std::shared_ptr<Tensor> CosBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &input) {
    CheckUnaryBackward("CosBackward", *dy, *input);
    core::DeviceGuard guard(input->GetDevice());
    const auto dtype = PromoteDataTypes(dy->Dtype(), input->Dtype());
    auto sine = SineWithSignedZero(CastIfNeeded(input, DataType::kFLOAT32));
    auto negative_sine = UnaryForward<aclnnNegGetWorkspaceSize, aclnnNeg>(CastIfNeeded(sine, dtype));
    return MulForward(dy, negative_sine);
}

std::shared_ptr<Tensor> ReciprocalBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &input) {
    CheckUnaryBackward("ReciprocalBackward", *dy, *input);
    core::DeviceGuard guard(input->GetDevice());
    const auto dtype = PromoteDataTypes(dy->Dtype(), input->Dtype());
    auto x = CastIfNeeded(input, dtype);
    // Preserve the square, reciprocal, negation and multiplication order.
    auto reciprocal = ReciprocalForward(MulForward(x, x));
    auto derivative = UnaryForward<aclnnNegGetWorkspaceSize, aclnnNeg>(reciprocal);
    return MulForward(dy, derivative);
}

std::shared_ptr<Tensor> SigmoidForward(const std::shared_ptr<Tensor> &input) {
    CheckFloatDtype("SigmoidForward", input->Dtype());
    core::DeviceGuard guard(input->GetDevice());
    return UnaryForward<aclnnSigmoidGetWorkspaceSize, aclnnSigmoid>(input);
}

std::shared_ptr<Tensor> SigmoidBackward(const std::shared_ptr<Tensor> &output, const std::shared_ptr<Tensor> &dy) {
    CheckUnaryBackward("SigmoidBackward", *dy, *output);
    const auto device = output->GetDevice();
    const auto dtype = PromoteDataTypes(dy->Dtype(), output->Dtype());
    core::DeviceGuard guard(device);
    auto dx = std::make_shared<Tensor>(output->Dims(), dtype, device);
    if (dx->NumElements() == 0) {
        return dx;
    }

    auto y = CastIfNeeded(output, dtype);
    auto seed = CastIfNeeded(dy, dtype);
    auto saved = DescribeContiguousTensor(*y);
    auto grad_output = DescribeContiguousTensor(*seed);
    auto grad_input = DescribeContiguousTensor(*dx);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnSigmoidBackwardGetWorkspaceSize(grad_output.get(), saved.get(), grad_input.get(), size,
                                                        executor);
        },
        aclnnSigmoidBackward);
    return dx;
}

std::shared_ptr<Tensor> RsqrtForward(const std::shared_ptr<Tensor> &input) {
    CheckFloatDtype("RsqrtForward", input->Dtype());
    core::DeviceGuard guard(input->GetDevice());
    return UnaryForward<aclnnRsqrtGetWorkspaceSize, aclnnRsqrt>(input);
}

std::shared_ptr<Tensor> RsqrtBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &input) {
    CheckUnaryBackward("RsqrtBackward", *dy, *input);
    core::DeviceGuard guard(dy->GetDevice());
    const auto dtype = PromoteDataTypes(dy->Dtype(), input->Dtype());
    auto x = CastIfNeeded(input, dtype);
    // Match the MACA multiplication order, including its non-finite behavior.
    // Fuse the four derivative operations in the Phase 3 performance follow-up.
    auto reciprocal = UnaryForward<aclnnReciprocalGetWorkspaceSize, aclnnReciprocal>(x);
    auto rsqrt = UnaryForward<aclnnRsqrtGetWorkspaceSize, aclnnRsqrt>(x);
    auto derivative = MulScalarForward(MulForward(reciprocal, rsqrt), -0.5f);
    return MulForward(CastIfNeeded(dy, dtype), derivative);
}

std::shared_ptr<Tensor> ExpBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &output) {
    CheckUnaryBackward("ExpBackward", *dy, *output);
    core::DeviceGuard guard(dy->GetDevice());
    return MulForward(dy, output);
}

std::shared_ptr<Tensor> LogBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &input) {
    CheckUnaryBackward("LogBackward", *dy, *input);
    core::DeviceGuard guard(dy->GetDevice());
    const auto dtype = PromoteDataTypes(dy->Dtype(), input->Dtype());
    if (dy->NumElements() == 0) {
        return std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
    }

    auto reciprocal = UnaryForward<aclnnReciprocalGetWorkspaceSize, aclnnReciprocal>(CastIfNeeded(input, dtype));
    return MulForward(dy, reciprocal);
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
DivBackward(const std::shared_ptr<Tensor> &dy, const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    const auto device = a->GetDevice();
    CHECK(dy->GetDevice() == device && b->GetDevice() == device) << "DivBackward requires tensors on the same device";
    CHECK(dy->Dims() == a->Dims()) << "DivBackward gradient shape must match the forward output";
    CheckFloatDtype("DivBackward", dy->Dtype());
    CheckFloatDtype("DivBackward", a->Dtype());
    CheckFloatDtype("DivBackward", b->Dtype());
    const auto aligned_b_dims = AlignBroadcastShape(a->Dims(), b->Dims());
    const auto dtype = PromoteDataTypes(a->Dtype(), b->Dtype());
    core::DeviceGuard guard(device);

    if (dy->NumElements() == 0) {
        auto da = std::make_shared<Tensor>(a->Dims(), dtype, device);
        auto db = std::make_shared<Tensor>(b->Dims(), dtype, device);
        if (db->NumElements() != 0) {
            auto desc = DescribeContiguousTensor(*db);
            RunOperator(device,
                        [&](uint64_t *size, aclOpExecutor **executor) {
                            return aclnnInplaceZeroGetWorkspaceSize(desc.get(), size, executor);
                        },
                        aclnnInplaceZero);
        }
        return {std::move(da), std::move(db)};
    }

    auto grad = CastIfNeeded(dy, dtype);
    auto lhs = CastIfNeeded(a, dtype);
    auto rhs = CastIfNeeded(b, dtype);
    // Preserve the MACA derivative order at zero and other non-finite inputs.
    auto da = MulForward(grad, UnaryForward<aclnnReciprocalGetWorkspaceSize, aclnnReciprocal>(rhs));
    auto local_db = DivForward(UnaryForward<aclnnNegGetWorkspaceSize, aclnnNeg>(lhs), MulForward(rhs, rhs));
    auto db = MulForward(grad, local_db);

    const size_t leading_axes = aligned_b_dims.size() - b->Dims().size();
    std::vector<int64_t> axes;
    for (size_t axis = 0; axis < aligned_b_dims.size(); ++axis) {
        if (axis < leading_axes || aligned_b_dims[axis] != a->Dims()[axis]) {
            axes.push_back(static_cast<int64_t>(axis));
        }
    }
    if (axes.empty()) {
        return {std::move(da), std::move(db)};
    }

    auto reduced = std::make_shared<Tensor>(b->Dims(), dtype, device);
    Tensor aligned_output(*reduced, 0, aligned_b_dims);
    ReduceSum(*db, aligned_output, axes, /*keep_dims=*/true);
    return {std::move(da), std::move(reduced)};
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackward(const std::shared_ptr<Tensor> &grad_output,
                                                                        const std::shared_ptr<Tensor> &a,
                                                                        const std::shared_ptr<Tensor> &b) {
    CHECK(grad_output->Dims() == a->Dims());
    const auto dtype = PromoteDataTypes(a->Dtype(), b->Dtype());
    auto dy = CastIfNeeded(grad_output, dtype);
    auto grad_a = MulForward(dy, b);
    auto grad_b = MulForward(dy, a);
    if (grad_b->Dims() != b->Dims()) {
        grad_b = ReduceBroadcastGradient(*grad_b, b->Dims());
    }
    return {grad_a, grad_b};
}

std::shared_ptr<Tensor> PowForward(const std::shared_ptr<Tensor> &input, float scalar, bool scalar_is_base) {
    const auto dtype = input->Dtype();
    CheckElementwiseDtype(dtype);
    const auto device = input->GetDevice();
    auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
    if (output->NumElements() == 0) {
        return output;
    }

    auto value = DescribeFloatingScalar(scalar, dtype);
    auto in_desc = DescribeContiguousTensor(*input);
    auto out_desc = DescribeContiguousTensor(*output);
    if (scalar_is_base) {
        RunOperator(
            device,
            [&](uint64_t *size, aclOpExecutor **executor) {
                return aclnnPowScalarTensorGetWorkspaceSize(value.get(), in_desc.get(), out_desc.get(), size, executor);
            },
            aclnnPowScalarTensor);
    } else {
        RunOperator(
            device,
            [&](uint64_t *size, aclOpExecutor **executor) {
                return aclnnPowTensorScalarGetWorkspaceSize(in_desc.get(), value.get(), out_desc.get(), size, executor);
            },
            aclnnPowTensorScalar);
    }
    return output;
}

std::shared_ptr<Tensor> PowBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &input,
                                    float scalar, bool scalar_is_base) {
    CheckUnaryBackward("PowBackward", *grad_output, *input);
    core::DeviceGuard guard(input->GetDevice());
    const auto dtype = PromoteDataTypes(grad_output->Dtype(), input->Dtype());
    const float value = dtype == DataType::kBFLOAT16 ? static_cast<float>(BF16(scalar)) : scalar;
    if (!scalar_is_base && value == 0.0f) {
        // A constant power has zero derivative, including at x == 0.
        auto grad = std::make_shared<Tensor>(input->Dims(), dtype, input->GetDevice());
        grad->Fill(0.0f);
        return grad;
    }
    auto x = CastIfNeeded(input, dtype);
    auto power = PowForward(x, scalar_is_base ? value : value - 1.0f, scalar_is_base);
    auto derivative = MulScalarForward(power, scalar_is_base ? std::log(value) : value);
    return MulForward(grad_output, derivative);
}

std::shared_ptr<Tensor> TanhForward(const std::shared_ptr<Tensor> &input) {
    const auto dtype = input->Dtype();
    CheckElementwiseDtype(dtype);
    const auto device = input->GetDevice();
    auto output = std::make_shared<Tensor>(input->Dims(), dtype, device);
    if (output->NumElements() == 0) {
        return output;
    }

    auto x_desc = DescribeContiguousTensor(*input);
    auto y_desc = DescribeContiguousTensor(*output);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnTanhGetWorkspaceSize(x_desc.get(), y_desc.get(), size, executor);
        },
        aclnnTanh);
    return output;
}

std::shared_ptr<Tensor> TanhBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &output) {
    const auto device = output->GetDevice();
    CHECK(grad_output->Dims() == output->Dims() && grad_output->GetDevice() == device);
    const auto dtype = PromoteDataTypes(grad_output->Dtype(), output->Dtype());
    CheckElementwiseDtype(dtype);
    auto grad_input = std::make_shared<Tensor>(output->Dims(), dtype, device);
    if (grad_input->NumElements() == 0) {
        return grad_input;
    }

    // The derivative uses the saved tanh output, 1 - y*y.
    auto dy = CastIfNeeded(grad_output, dtype);
    auto y = CastIfNeeded(output, dtype);
    auto dy_desc = DescribeContiguousTensor(*dy);
    auto y_desc = DescribeContiguousTensor(*y);
    auto dx_desc = DescribeContiguousTensor(*grad_input);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnTanhBackwardGetWorkspaceSize(dy_desc.get(), y_desc.get(), dx_desc.get(), size, executor);
        },
        aclnnTanhBackward);
    return grad_input;
}

void AccumulateGrad(const std::shared_ptr<Tensor> &gradient, float rate, const std::shared_ptr<Tensor> &tensor) {
    const auto device = tensor->GetDevice();
    CHECK(gradient->GetDevice() == device && gradient->Dims() == tensor->Dims());
    CheckElementwiseDtype(gradient->Dtype());
    const auto dtype = tensor->Dtype();
    CheckElementwiseDtype(dtype);
    if (tensor->NumElements() == 0) {
        return;
    }

    // The destination belongs to the autograd or optimizer caller and keeps its dtype.
    auto source = CastIfNeeded(gradient, dtype);
    if (dtype == DataType::kBFLOAT16 && rate != 1.0f) {
        source = MulScalarForward(source, rate);
        rate = 1.0f;
    }
    auto alpha = DescribeFloatingScalar(rate, DataType::kFLOAT32);
    auto dst_desc = DescribeContiguousTensor(*tensor);
    auto src_desc = DescribeContiguousTensor(*source);
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return aclnnInplaceAddGetWorkspaceSize(dst_desc.get(), src_desc.get(), alpha.get(), size, executor);
        },
        aclnnInplaceAdd);
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, EqualsForward, EqualsForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LtForward, LtForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LeForward, LeForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LeScalarForward, LeScalarForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, GtForward, GtForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, GtScalarForward, GtScalarForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, GeForward, GeForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, AndForward, AndForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, OrForward, OrForward)

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, AddForward, AddForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, AddBackward, AddBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, AddScalarForward, AddScalarForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, AddScalarBackward, AddScalarBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SubForward, SubForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SubBackward, SubBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, NegForward, NegForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, NegBackward, NegForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, DivForward, DivForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, DivBackward, DivBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, ExpForward, ExpForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, ExpBackward, ExpBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LogForward, LogForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, LogBackward, LogBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MulForward, MulForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MulBackward, MulBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MulScalarForward, MulScalarForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MulScalarBackward, MulScalarBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, ReciprocalForward, ReciprocalForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, ReciprocalBackward, ReciprocalBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SinForward, SinForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SinBackward, SinBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, CosForward, CosForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, CosBackward, CosBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SigmoidForward, SigmoidForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, SigmoidBackward, SigmoidBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, RsqrtForward, RsqrtForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, RsqrtBackward, RsqrtBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, PowForward, PowForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, PowBackward, PowBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, TanhForward, TanhForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, TanhBackward, TanhBackward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, AccumulateGrad, AccumulateGrad)

} // namespace
} // namespace infini_train::kernels::ascend
