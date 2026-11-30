#include "kernels/matmul.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <span>
#include <vector>

#include "aclnnop/aclnn_batch_matmul.h"
#include "aclnnop/aclnn_mm.h"

#include "infini_train/include/dispatcher.h"

#include "kernels/aclnn_utils.h"

namespace infini_train::kernels::ascend {
namespace {

using enum GemmTranspose;

std::array<int64_t, 2> MatrixViewDims(std::span<const int64_t> dims, GemmTranspose transpose) {
    const int64_t rows = dims[dims.size() - 2];
    const int64_t cols = dims.back();
    return transpose == kTranspose ? std::array{cols, rows} : std::array{rows, cols};
}

AclTensor DescribeMatrix(Tensor &tensor, int64_t batch_count, GemmTranspose transpose) {
    const auto [rows, cols] = MatrixViewDims(tensor.Dims(), kNoTranspose);
    const auto [view_rows, view_cols] = MatrixViewDims(tensor.Dims(), transpose);
    const std::array storage_dims{batch_count, rows, cols};
    const std::array view_dims{batch_count, view_rows, view_cols};
    // Transpose only the last two axes. Adjacent matrices are still rows * cols elements apart.
    const auto strides = transpose == kTranspose ? std::array{rows * cols, int64_t{1}, cols}
                                                 : std::array{rows * cols, cols, int64_t{1}};
    // BatchMatMul takes one flattened batch axis. A single matrix uses the 2D Mm descriptor.
    const size_t first_dim = batch_count > 1 ? 0 : 1;
    return DescribeTensor(tensor, std::span(view_dims).subspan(first_dim), std::span(strides).subspan(first_dim),
                          std::span(storage_dims).subspan(first_dim));
}

} // namespace

std::shared_ptr<Tensor> MultiplyMatrices(Tensor &lhs, Tensor &rhs, GemmTranspose lhs_transpose,
                                         GemmTranspose rhs_transpose, DataType output_dtype) {
    const auto &lhs_dims = lhs.Dims();
    const auto &rhs_dims = rhs.Dims();
    CHECK_GE(lhs_dims.size(), 2u) << "Ascend Matmul requires at least two dimensions";
    CHECK_EQ(lhs_dims.size(), rhs_dims.size()) << "Ascend Matmul requires operands with the same rank";
    CHECK(std::equal(lhs_dims.begin(), lhs_dims.end() - 2, rhs_dims.begin()))
        << "Ascend Matmul batch dimensions must match";
    const auto [m, k] = MatrixViewDims(lhs_dims, lhs_transpose);
    const auto [rhs_k, n] = MatrixViewDims(rhs_dims, rhs_transpose);
    CHECK_EQ(k, rhs_k) << "Ascend Matmul contraction dimensions must match";
    const auto input_dtype = lhs.Dtype();
    CHECK(input_dtype == DataType::kFLOAT32 || input_dtype == DataType::kBFLOAT16)
        << "Ascend Matmul supports FP32 and BF16 inputs";
    CHECK(input_dtype == rhs.Dtype()) << "Ascend Matmul requires operands with the same dtype";
    CHECK(output_dtype == input_dtype || output_dtype == DataType::kFLOAT32);
    const auto device = lhs.GetDevice();
    CHECK(device == rhs.GetDevice()) << "Ascend Matmul requires both operands on the same device";

    auto output_dims = lhs_dims;
    output_dims[output_dims.size() - 2] = m;
    output_dims.back() = n;
    auto output = std::make_shared<Tensor>(output_dims, output_dtype, device);
    if (output->NumElements() == 0) {
        return output;
    }
    if (k == 0) {
        // Each element is an empty sum when the contraction dimension is zero.
        output->Fill(0.0f);
        return output;
    }

    const int64_t batch_count
        = std::accumulate(lhs_dims.begin(), lhs_dims.end() - 2, int64_t{1}, std::multiplies<int64_t>{});
    auto lhs_desc = DescribeMatrix(lhs, batch_count, lhs_transpose);
    auto rhs_desc = DescribeMatrix(rhs, batch_count, rhs_transpose);
    auto out_desc = DescribeMatrix(*output, batch_count, kNoTranspose);
    const auto prepare = batch_count > 1 ? aclnnBatchMatMulGetWorkspaceSize : aclnnMmGetWorkspaceSize;
    const auto launch = batch_count > 1 ? aclnnBatchMatMul : aclnnMm;
    constexpr int8_t kKeepDtype = 0;
    RunOperator(
        device,
        [&](uint64_t *size, aclOpExecutor **executor) {
            return prepare(lhs_desc.get(), rhs_desc.get(), out_desc.get(), kKeepDtype, size, executor);
        },
        launch);
    return output;
}

namespace {

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other) {
    return MultiplyMatrices(*input, *other, kNoTranspose, kNoTranspose, input->Dtype());
}

std::shared_ptr<Tensor> MatmulBackwardInput(const std::shared_ptr<Tensor> &other,
                                            const std::shared_ptr<Tensor> &grad_output,
                                            const std::vector<int64_t> &input_dims) {
    // dA = dY * B^T.
    // Match the saved operand for the product and write the gradient directly in FP32.
    auto dy = CastIfNeeded(grad_output, other->Dtype());
    auto grad_input = MultiplyMatrices(*dy, *other, kNoTranspose, kTranspose, DataType::kFLOAT32);
    CHECK(grad_input->Dims() == input_dims) << "Ascend Matmul left gradient shape must match the saved input shape";
    return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOther(const std::shared_ptr<Tensor> &input,
                                            const std::shared_ptr<Tensor> &grad_output,
                                            const std::vector<int64_t> &other_dims) {
    // dB = A^T * dY.
    auto dy = CastIfNeeded(grad_output, input->Dtype());
    auto grad_other = MultiplyMatrices(*input, *dy, kTranspose, kNoTranspose, DataType::kFLOAT32);
    CHECK(grad_other->Dims() == other_dims) << "Ascend Matmul right gradient shape must match the saved input shape";
    return grad_other;
}

REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MatmulForward, MatmulForward)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MatmulBackwardInput, MatmulBackwardInput)
REGISTER_KERNEL(Device::DeviceType::kPrivateUse1, MatmulBackwardOther, MatmulBackwardOther)

} // namespace
} // namespace infini_train::kernels::ascend
