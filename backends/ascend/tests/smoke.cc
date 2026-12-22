#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/comm.h"
#include "infini_train/include/autograd/function.h"
#include "infini_train/include/autograd/linear.h"
#include "infini_train/include/autograd/normalization.h"
#include "infini_train/include/autograd/scatter_add.h"
#include "infini_train/include/common/hook.h"
#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/ccl/ccl_common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/linear.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/sparse.h"
#include "infini_train/include/nn/modules/transformer/causal_self_attention.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/process_group.h"
#include "infini_train/include/nn/parallel/tensor_parallel.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/nn/parallel/work.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/scalar.h"
#include "infini_train/include/tensor.h"

#include "infini_train_ascend/backend.h"
#include "runtime/ascend_memory_pool.h"

namespace {

using ElementwiseTensor = std::shared_ptr<infini_train::Tensor>;
using ElementwiseGradients = std::pair<ElementwiseTensor, ElementwiseTensor>;
using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;

float RoundElementwise(float value, DataType dtype) {
    return dtype == DataType::kBFLOAT16 ? static_cast<float>(infini_train::BF16(value)) : value;
}

ElementwiseTensor MakeElementwiseTensor(Device device, DataType dtype, const std::vector<int64_t> &shape,
                                        std::span<const float> values) {
    auto tensor = std::make_shared<Tensor>(shape, dtype, device);
    CHECK_EQ(tensor->NumElements(), values.size());
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    auto *stream = runtime->GetStream(device);
    if (dtype == DataType::kBFLOAT16) {
        std::vector<infini_train::BF16> encoded;
        encoded.reserve(values.size());
        for (float value : values) {
            encoded.emplace_back(value);
        }
        runtime->MemcpyAsync(tensor->DataPtr(), encoded.data(), tensor->SizeInBytes(),
                             infini_train::core::MemcpyKind::kH2D, stream);
    } else {
        runtime->MemcpyAsync(tensor->DataPtr(), values.data(), tensor->SizeInBytes(),
                             infini_train::core::MemcpyKind::kH2D, stream);
    }
    return tensor;
}

std::vector<float> ReadElementwiseTensor(Tensor &tensor) {
    if (tensor.NumElements() == 0) {
        return {};
    }
    auto host = tensor.To(Device());
    if (tensor.Dtype() == DataType::kBFLOAT16) {
        auto *data = static_cast<const infini_train::BF16 *>(host.DataPtr());
        std::vector<float> result;
        result.reserve(tensor.NumElements());
        for (size_t i = 0; i < tensor.NumElements(); ++i) {
            result.push_back(static_cast<float>(data[i]));
        }
        return result;
    }
    auto *data = static_cast<const float *>(host.DataPtr());
    return {data, data + tensor.NumElements()};
}

void CheckElementwiseValues(const char *label, const ElementwiseTensor &tensor, Device device, DataType dtype,
                            const std::vector<int64_t> &shape, std::span<const float> reference, bool exact = false,
                            bool check_zero_sign = false) {
    CHECK(tensor) << label;
    CHECK(tensor->GetDevice() == device && tensor->Dims() == shape) << label;
    CHECK(tensor->Dtype() == dtype)
        << label << " expected " << infini_train::kDataTypeToDesc.at(dtype) << ", got "
        << infini_train::kDataTypeToDesc.at(tensor->Dtype());
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    runtime->SynchronizeStream(runtime->GetStream(device));
    const auto values = ReadElementwiseTensor(*tensor);
    CHECK_EQ(values.size(), reference.size()) << label;
    const auto bf16 = dtype == DataType::kBFLOAT16;
    const double atol = bf16 ? 2e-2 : 1e-5;
    const double rtol = bf16 ? 2e-2 : 1e-4;
    double max_abs = 0, max_rel = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        const auto expected = reference[i];
        const auto actual = values[i];
        if (std::isnan(expected)) {
            CHECK(std::isnan(actual)) << label << " element " << i << " expected NaN, got " << actual;
        } else if (std::isinf(expected)) {
            CHECK_EQ(actual, expected) << label << " infinity at element " << i;
        } else {
            CHECK(std::isfinite(actual)) << label << " finite at element " << i << ", got " << actual;
            const double error = std::abs(double(actual) - expected);
            max_abs = std::max(max_abs, error);
            if (expected != 0) {
                max_rel = std::max(max_rel, error / std::abs(expected));
            }
            if (exact || expected == 0) {
                CHECK_EQ(actual, expected) << label << " element " << i;
                if (expected == 0 && check_zero_sign) {
                    CHECK_EQ(std::signbit(actual), std::signbit(expected)) << label << " zero sign at element " << i;
                }
            } else {
                CHECK_LE(error, atol + rtol * std::abs(expected)) << label << " element " << i;
            }
        }
    }
    std::cout << "PASS: " << label << " " << (bf16 ? "BF16" : "FP32") << " max_abs=" << max_abs
              << " max_rel=" << max_rel << std::endl;
}

std::pair<std::vector<float>, std::vector<float>>
ReferenceDivBackward(std::span<const float> dy, std::span<const float> a, std::span<const float> b,
                     const std::vector<int64_t> &a_shape, const std::vector<int64_t> &b_shape, DataType dtype) {
    std::vector<float> da(a.size());
    std::vector<double> sums(b.size());
    const size_t leading = a_shape.size() - b_shape.size();
    const auto round = [dtype](float x) { return RoundElementwise(x, dtype); };
    for (size_t i = 0; i < a.size(); ++i) {
        size_t remaining = i, b_index = 0, b_stride = 1;
        for (size_t axis = a_shape.size(); axis-- > leading;) {
            const auto coordinate = remaining % a_shape[axis];
            remaining /= a_shape[axis];
            const auto extent = b_shape[axis - leading];
            b_index += extent == 1 ? 0 : coordinate * b_stride;
            b_stride *= extent;
        }
        const auto denominator = round(b[b_index]);
        const auto grad = round(dy[i]);
        da[i] = round(grad * round(1.0f / denominator));
        const auto contribution = round(grad * round(-round(a[i]) / round(denominator * denominator)));
        if (a_shape == b_shape) {
            sums[b_index] = contribution;
        } else {
            sums[b_index] += contribution;
        }
    }
    std::vector<float> db;
    db.reserve(sums.size());
    for (double sum : sums) {
        db.push_back(round(static_cast<float>(sum)));
    }
    return {std::move(da), std::move(db)};
}

ElementwiseGradients DispatchDivBackward(Device device, const ElementwiseTensor &dy, const ElementwiseTensor &a,
                                         const ElementwiseTensor &b) {
    return infini_train::Dispatcher::Instance().Call<ElementwiseGradients>({device.type(), "DivBackward"}, dy, a, b);
}

ElementwiseTensor DispatchUnaryBackward(Device device, const char *op, const ElementwiseTensor &dy,
                                        const ElementwiseTensor &saved) {
    return infini_train::Dispatcher::Instance().Call<ElementwiseTensor>({device.type(), op}, dy, saved);
}

constexpr std::array kCoverageUnaryOps{"ReciprocalBackward", "SinBackward", "CosBackward"};
constexpr std::array kCoverageTriangleOps{"TrilForward", "TrilBackward", "TriuBackward"};
constexpr auto kFp32 = DataType::kFLOAT32;
constexpr auto kBf16 = DataType::kBFLOAT16;

using OuterGradients = std::tuple<ElementwiseTensor, ElementwiseTensor>;

OuterGradients DispatchOuterBackward(const ElementwiseTensor &a, const ElementwiseTensor &b,
                                     const ElementwiseTensor &dy) {
    return infini_train::Dispatcher::Instance().Call<OuterGradients>({a->GetDevice().type(), "OuterBackward"}, a, b,
                                                                     dy);
}

ElementwiseTensor DispatchTriangle(const char *op, const ElementwiseTensor &input, int64_t diagonal) {
    return infini_train::Dispatcher::Instance().Call<ElementwiseTensor>({input->GetDevice().type(), op}, input,
                                                                        diagonal);
}

std::vector<float> ReferenceCoverageUnary(std::string_view op, std::span<const float> x, std::span<const float> dy,
                                          DataType x_dtype, DataType dy_dtype) {
    const auto dtype = infini_train::PromoteDataTypes(x_dtype, dy_dtype);
    const auto round = [dtype](float value) { return RoundElementwise(value, dtype); };
    std::vector<float> expected(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const float input = RoundElementwise(x[i], x_dtype);
        const float seed = RoundElementwise(dy[i], dy_dtype);
        const float derivative = op == "SinBackward" ? round(std::cos(input))
                               : op == "CosBackward" ? -round(std::sin(input))
                                                     : -round(1.0f / round(input * input));
        expected[i] = round(seed * derivative);
    }
    return expected;
}

void CheckCoverageUnary(Device device) {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array x_values{0.3751f, -1.2f, 0.0f,  -0.0f, inf,   -inf,  nan,    1e-18f,   -1e-20f,
                              2e-19f,  1.0f,  -2.0f, 0.0f,  -0.0f, 1e19f, -1e20f, -0.1877f, 2.0f};
    const std::array dy{2.0f, -3.006f, 2.0f, 3.0f, 2.0f,  -2.0f, 1.0f,   -0.75f, -1.5f,
                        0.5f, nan,     inf,  0.0f, -0.0f, 0.5f,  -0.25f, 0.7f,   -inf};
    const std::vector<int64_t> shape{3, 6}, empty{2, 0, 3};

    for (const auto *op : kCoverageUnaryOps) {
        auto x = x_values;
        if (std::string_view(op) != "ReciprocalBackward") {
            x[14] = 8.5f;
            x[15] = -11.0f;
        }
        for (auto x_dtype : {kFp32, kBf16}) {
            for (auto dy_dtype : {kFp32, kBf16}) {
                const auto dtype = infini_train::PromoteDataTypes(x_dtype, dy_dtype);
                const auto input = MakeElementwiseTensor(device, x_dtype, shape, x);
                const auto seed = MakeElementwiseTensor(device, dy_dtype, shape, dy);
                const auto expected = ReferenceCoverageUnary(op, x, dy, x_dtype, dy_dtype);
                const auto label = std::string(op) + " x=" + infini_train::kDataTypeToDesc.at(x_dtype)
                                 + " dy=" + infini_train::kDataTypeToDesc.at(dy_dtype);
                CheckElementwiseValues(label.c_str(), DispatchUnaryBackward(device, op, seed, input), device, dtype,
                                       shape, expected, false, true);
                CheckElementwiseValues(op,
                                       DispatchUnaryBackward(device, op,
                                                             MakeElementwiseTensor(device, dy_dtype, empty, {}),
                                                             MakeElementwiseTensor(device, x_dtype, empty, {})),
                                       device, dtype, empty, {});
                if (x_dtype == kFp32 && dy_dtype == kFp32) {
                    input->RequiresGrad();
                    const std::string_view name(op);
                    const auto output = name == "SinBackward" ? input->Sin()
                                      : name == "CosBackward" ? input->Cos()
                                                              : input->Reciprocal();
                    output->Backward(seed);
                    CheckElementwiseValues((std::string(op) + " autograd").c_str(), input->grad(), device, dtype, shape,
                                           expected, false, true);
                }
            }
        }
    }

    for (auto dtype : {kFp32, kBf16}) {
        auto base = MakeElementwiseTensor(device, dtype, {2}, std::array{0.0f, -2.0f})->RequiresGrad();
        base->Pow(0.0f)->Backward(MakeElementwiseTensor(device, dtype, {2}, std::array{1.0f, -1.0f}));
        CheckElementwiseValues("PowBackward zero exponent", base->grad(), device, dtype, {2}, std::array{0.0f, 0.0f});
    }
}

void CheckCoverageOuter(Device device) {
    const std::array av{2.0f, -1.0f}, da{5.0f, -11.0f};
    const std::array bv{3.0f, 4.0f, -2.0f}, db{3.0f, 4.0f, 2.0f};
    const std::array seed_values{1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 4.0f};
    for (auto a_dtype : {kFp32, kBf16}) {
        for (auto b_dtype : {kFp32, kBf16}) {
            const auto a = MakeElementwiseTensor(device, a_dtype, {2}, av);
            const auto b = MakeElementwiseTensor(device, b_dtype, {3}, bv);
            for (auto dy_dtype : {kFp32, kBf16}) {
                const auto dy = MakeElementwiseTensor(device, dy_dtype, {2, 3}, seed_values);
                const auto [got_a, got_b] = DispatchOuterBackward(a, b, dy);
                const auto label = std::string("OuterBackward a=") + infini_train::kDataTypeToDesc.at(a_dtype)
                                 + " b=" + infini_train::kDataTypeToDesc.at(b_dtype)
                                 + " dy=" + infini_train::kDataTypeToDesc.at(dy_dtype);
                CheckElementwiseValues((label + " da").c_str(), got_a, device, kFp32, {2}, da, true, true);
                CheckElementwiseValues((label + " db").c_str(), got_b, device, kFp32, {3}, db, true, true);
                if (a_dtype == kFp32 && b_dtype == kFp32 && dy_dtype == kFp32) {
                    a->RequiresGrad();
                    b->RequiresGrad();
                    a->Outer(b)->Backward(dy);
                    CheckElementwiseValues("OuterBackward autograd da", a->grad(), device, kFp32, {2}, da, true, true);
                    CheckElementwiseValues("OuterBackward autograd db", b->grad(), device, kFp32, {3}, db, true, true);
                }
            }
        }
        const auto empty = MakeElementwiseTensor(device, a_dtype, {0}, {});
        const auto a = MakeElementwiseTensor(device, a_dtype, {2}, av);
        const auto left_dy = MakeElementwiseTensor(device, a_dtype, {0, 2}, {});
        const auto right_dy = MakeElementwiseTensor(device, a_dtype, {2, 0}, {});
        const auto empty_dy = MakeElementwiseTensor(device, a_dtype, {0, 0}, {});
        const auto [left, right_sum] = DispatchOuterBackward(empty, a, left_dy);
        const auto [left_sum, right] = DispatchOuterBackward(a, empty, right_dy);
        const auto [empty_a, empty_b] = DispatchOuterBackward(empty, empty, empty_dy);
        const std::array<float, 2> zeros{};
        CheckElementwiseValues("OuterBackward left empty", left, device, kFp32, {0}, {});
        CheckElementwiseValues("OuterBackward right empty sum", right_sum, device, kFp32, {2}, zeros, true, true);
        CheckElementwiseValues("OuterBackward left empty sum", left_sum, device, kFp32, {2}, zeros, true, true);
        CheckElementwiseValues("OuterBackward right empty", right, device, kFp32, {0}, {});
        CheckElementwiseValues("OuterBackward both empty da", empty_a, device, kFp32, {0}, {});
        CheckElementwiseValues("OuterBackward both empty db", empty_b, device, kFp32, {0}, {});
    }

    // MatmulBackwardInput returns dy = seed @ weights.T in FP32. All inputs are exact
    // in BF16, but dy[0] = 1 + 1/1024 would lose its low bit if rounded to BF16.
    const std::array weights{1.0f, 0.03125f, 2.0f, -0.5f, -1.0f, 1.5f};
    const std::array seed{1.0f, 0.03125f, -0.5f, 2.0f};
    std::array<float, 6> dy{};
    std::array<float, 2> expected_a{};
    std::array<float, 3> expected_b{};
    for (size_t i = 0; i < av.size(); ++i) {
        for (size_t j = 0; j < bv.size(); ++j) {
            const auto grad = seed[2 * i] * weights[2 * j] + seed[2 * i + 1] * weights[2 * j + 1];
            dy[i * bv.size() + j] = grad;
            expected_a[i] += grad * bv[j];
            expected_b[j] += grad * av[i];
        }
    }
    // Tensor::set_grad requires the leaf and gradient dtypes to match. A one-row Linear
    // with zero input yields its bias in BF16 and passes the FP32 gradient back unchanged.
    const auto a = MakeElementwiseTensor(device, kFp32, {2}, av)->RequiresGrad();
    const auto b = MakeElementwiseTensor(device, kFp32, {3}, bv)->RequiresGrad();
    const auto as_bf16 = [&](const ElementwiseTensor &bias) {
        const auto size = bias->Dims()[0];
        auto input = MakeElementwiseTensor(device, kBf16, {1, 1}, std::array{0.0f});
        auto weight = MakeElementwiseTensor(device, kBf16, {size, 1}, std::vector<float>(size, 0.0f));
        infini_train::AutocastGuard autocast(device.type(), kBf16);
        return std::make_shared<infini_train::autograd::Linear>()->Apply({input, weight, bias})[0]->View({size});
    };
    const auto lhs = as_bf16(a);
    const auto rhs = as_bf16(b);
    CHECK(lhs->Dtype() == kBf16 && rhs->Dtype() == kBf16);
    const auto [got_a, got_b] = DispatchOuterBackward(lhs, rhs, MakeElementwiseTensor(device, kFp32, {2, 3}, dy));
    CheckElementwiseValues("BF16 OuterBackward FP32 dy da", got_a, device, kFp32, {2}, expected_a, true);
    CheckElementwiseValues("BF16 OuterBackward FP32 dy db", got_b, device, kFp32, {3}, expected_b, true);

    const auto empty = MakeElementwiseTensor(device, kBf16, {0}, {});
    const auto empty_dy = MakeElementwiseTensor(device, kFp32, {0, 3}, {});
    const auto [empty_a, zero_b] = DispatchOuterBackward(empty, rhs, empty_dy);
    CheckElementwiseValues("BF16 OuterBackward FP32 dy empty da", empty_a, device, kFp32, {0}, {});
    CheckElementwiseValues("BF16 OuterBackward FP32 dy empty sum", zero_b, device, kFp32, {3}, std::array<float, 3>{});

    const auto outer = lhs->Outer(rhs);
    const auto product = outer->Matmul(MakeElementwiseTensor(device, kBf16, {3, 2}, weights));
    CHECK(outer->Dtype() == kBf16 && product->Dtype() == kBf16);
    ElementwiseTensor incoming;
    auto hook = outer->grad_fn()->RegisterBackwardPreHook(
        [&](auto *, const auto &grads) { incoming = grads.at(0); });
    product->Backward(MakeElementwiseTensor(device, kBf16, {2, 2}, seed));
    hook->Remove();
    CheckElementwiseValues("BF16 Outer -> Matmul incoming dy", incoming, device, kFp32, {2, 3}, dy, true);
    CheckElementwiseValues("BF16 Outer -> Matmul autograd da", a->grad(), device, kFp32, {2}, expected_a, true);
    CheckElementwiseValues("BF16 Outer -> Matmul autograd db", b->grad(), device, kFp32, {3}, expected_b, true);
}

std::vector<float> ReferenceTriangle(std::span<const float> input, int64_t rows, int64_t cols, bool lower,
                                     int64_t diagonal, DataType dtype) {
    std::vector<float> expected(input.size());
    for (int64_t i = 0; i < static_cast<int64_t>(input.size()); ++i) {
        const auto relative_col = i % cols - (i / cols) % rows;
        if (lower ? relative_col <= diagonal : relative_col >= diagonal) {
            expected[i] = RoundElementwise(input[i], dtype);
        }
    }
    return expected;
}

void CheckCoverageTriangle(Device device, const char *op, DataType dtype) {
    namespace F = infini_train::nn::function;
    const bool lower = std::string_view(op).starts_with("Tril");
    const std::array<float, 6> matrix{1, 2, 3, 4, 5, 6};
    const std::array<float, 6> expected
        = lower ? std::array<float, 6>{1, 0, 0, 4, 5, 0} : std::array<float, 6>{0, 2, 3, 0, 0, 6};
    const auto input = MakeElementwiseTensor(device, dtype, {2, 3}, matrix);
    CheckElementwiseValues(op, DispatchTriangle(op, input, lower ? 0 : 1), device, dtype, {2, 3}, expected, true, true);
    if (std::string_view(op).ends_with("Backward")) {
        const auto leaf = MakeElementwiseTensor(device, dtype, {2, 3}, matrix)->RequiresGrad();
        const auto output = lower ? F::Tril(leaf, 0) : F::Triu(leaf, 1);
        output->Backward(input);
        CheckElementwiseValues((std::string(op) + " autograd").c_str(), leaf->grad(), device, dtype, {2, 3}, expected,
                               true, true);
    }

    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 30> batch{1, 2,    nan, 4, -inf, -0.0f, 7, 8,    9,  10, inf, 12, 13, 14,    15,
                                      2, -inf, 4,   5, nan,  7,     8, 0.0f, 10, 11, 12,  13, 14, -0.0f, inf};
    const std::vector<int64_t> shape{2, 3, 5};
    const auto batched = MakeElementwiseTensor(device, dtype, shape, batch);
    for (const int64_t diagonal : {-20, -1, 0, 1, 20}) {
        const auto label = std::string(op) + " batch diagonal=" + std::to_string(diagonal);
        CheckElementwiseValues(label.c_str(), DispatchTriangle(op, batched, diagonal), device, dtype, shape,
                               ReferenceTriangle(batch, 3, 5, lower, diagonal, dtype), true, true);
    }
    for (const auto &empty : {std::vector<int64_t>{0, 3, 5}, {2, 0, 5}, {2, 3, 0}}) {
        CheckElementwiseValues(op, DispatchTriangle(op, MakeElementwiseTensor(device, dtype, empty, {}), -1), device,
                               dtype, empty, {});
    }
}

template <typename Submit> auto BenchmarkCoverage(Device device, const char *op, DataType dtype, Submit submit) {
    constexpr int warmups = 5, samples = 20;
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    auto *stream = runtime->GetStream(device);
    runtime->SynchronizeStream(stream);
    const auto *precision = dtype == kFp32 ? "FP32" : dtype == kBf16 ? "BF16" : "INT64";
    std::cout << "WARMUP " << precision << " " << op << std::endl;
    for (int i = 0; i < warmups; ++i) {
        const auto result = submit();
        runtime->SynchronizeStream(stream);
    }
    runtime->ResetMemPoolHighWatermarks(device);
    const auto [input_live, input_reserved] = runtime->GetMemPoolPeakMB(device);
    std::cout << "STEADY_BEGIN " << precision << " " << op << std::endl;
    std::array<double, samples> elapsed{};
    decltype(submit()) result;
    for (int i = 0; i < samples; ++i) {
        const auto start = std::chrono::steady_clock::now();
        auto output = submit();
        runtime->SynchronizeStream(stream);
        elapsed[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (i == samples - 1) {
            result = std::move(output);
        }
    }
    std::cout << "STEADY_END " << precision << " " << op << std::endl;
    const auto [live, reserved] = runtime->GetMemPoolPeakMB(device);
    std::ranges::sort(elapsed);
    std::cout << "BENCH " << precision << " " << op << " p50_us=" << (elapsed[9] + elapsed[10]) / 2
              << " p95_us=" << elapsed[18] << " input_live_mib=" << input_live
              << " input_reserved_mib=" << input_reserved << " live_peak_mib=" << live
              << " reserved_peak_mib=" << reserved << " warmups=" << warmups << " samples=" << samples << std::endl;
    return result;
}

void MeasureOperatorCoverage(Device device, const char *op, DataType dtype) {
    constexpr int64_t m = 2048, n = 512, size = m * n;
    std::vector<float> dy(size);
    for (size_t i = 0; i < dy.size(); ++i) { dy[i] = float(int((19 * i + 7 * (i / n)) % 31) - 13) / 32; }
    const std::string_view name(op);
    if (name == "OuterBackward") {
        std::vector<float> av(m), bv(n), da(m), db(n);
        for (int64_t i = 0; i < m; ++i) { av[i] = float(i % 17 - 7) / 16; }
        for (int64_t i = 0; i < n; ++i) { bv[i] = float(i % 13 - 4) / 16; }
        for (int64_t i = 0; i < m; ++i) {
            for (int64_t j = 0; j < n; ++j) {
                da[i] += dy[i * n + j] * bv[j];
                db[j] += dy[i * n + j] * av[i];
            }
        }
        const auto a = MakeElementwiseTensor(device, dtype, {m}, av);
        const auto b = MakeElementwiseTensor(device, dtype, {n}, bv);
        const auto seed = MakeElementwiseTensor(device, dtype, {m, n}, dy);
        const auto [got_a, got_b]
            = BenchmarkCoverage(device, op, dtype, [&] { return DispatchOuterBackward(a, b, seed); });
        CheckElementwiseValues("OuterBackward large da", got_a, device, kFp32, {m}, da);
        CheckElementwiseValues("OuterBackward large db", got_b, device, kFp32, {n}, db);
        std::cout << "OUTPUT bytes=" << got_a->SizeInBytes() + got_b->SizeInBytes() << std::endl;
    } else if (std::ranges::find(kCoverageUnaryOps, name) != kCoverageUnaryOps.end()) {
        const std::vector<int64_t> shape{16, 128, 512};
        std::vector<float> x(size);
        for (int64_t i = 0; i < size; ++i) { x[i] = 0.3125f + float(i % 59) / 64; }
        const auto input = MakeElementwiseTensor(device, dtype, shape, x);
        const auto seed = MakeElementwiseTensor(device, dtype, shape, dy);
        const auto result
            = BenchmarkCoverage(device, op, dtype, [&] { return DispatchUnaryBackward(device, op, seed, input); });
        CheckElementwiseValues(op, result, device, dtype, shape, ReferenceCoverageUnary(op, x, dy, dtype, dtype));
        std::cout << "OUTPUT bytes=" << result->SizeInBytes() << std::endl;
    } else {
        CHECK(std::ranges::find(kCoverageTriangleOps, name) != kCoverageTriangleOps.end()) << name;
        const std::vector<int64_t> shape{1024, 1024};
        const auto input = MakeElementwiseTensor(device, dtype, shape, dy);
        const auto result = BenchmarkCoverage(device, op, dtype, [&] { return DispatchTriangle(op, input, 1); });
        CheckElementwiseValues(op, result, device, dtype, shape,
                               ReferenceTriangle(dy, 1024, 1024, name.starts_with("Tril"), 1, dtype), true, true);
        std::cout << "OUTPUT bytes=" << result->SizeInBytes() << std::endl;
    }
}

void RejectOperatorCoverage(Device device, std::string_view mode) {
    const auto make = [](Device where, DataType dtype, const std::vector<int64_t> &shape) {
        return std::make_shared<Tensor>(shape, dtype, where);
    };
    const auto a = make(device, kFp32, {2});
    const auto b = make(device, kFp32, {3});
    if (mode == "outer-shape") {
        DispatchOuterBackward(a, b, make(device, kFp32, {3, 2}));
    } else if (mode == "outer-dtype") {
        DispatchOuterBackward(a, b, make(device, DataType::kINT32, {2, 3}));
    } else if (mode == "outer-device") {
        DispatchOuterBackward(a, b, make(Device(), kFp32, {2, 3}));
    } else if (mode == "unary-shape") {
        DispatchUnaryBackward(device, "SinBackward", a, b);
    } else if (mode == "unary-dtype") {
        DispatchUnaryBackward(device, "ReciprocalBackward", a, make(device, DataType::kFLOAT16, {2}));
    } else if (mode == "unary-device") {
        DispatchUnaryBackward(device, "CosBackward", a, make(Device(), kFp32, {2}));
    } else if (mode == "pow-input-dtype" || mode == "pow-grad-dtype") {
        const auto input = mode == "pow-input-dtype" ? make(device, DataType::kINT64, {2}) : a;
        const auto dy = mode == "pow-grad-dtype" ? make(device, DataType::kINT32, {2}) : a;
        infini_train::Dispatcher::Instance().Call<ElementwiseTensor>({device.type(), "PowBackward"}, dy, input,
                                                                     0.0f, false);
    } else if (mode == "triangle-rank") {
        DispatchTriangle("TrilForward", a, 0);
    } else if (mode == "triangle-dtype") {
        DispatchTriangle("TriuBackward", make(device, DataType::kINT32, {2, 2}), 1);
    } else {
        LOG(FATAL) << "Unknown operator coverage rejection mode " << mode;
    }
    LOG(FATAL) << "Invalid operator coverage input was accepted " << mode;
}

void CheckElementwiseBackward(Device device) {
    const std::array<float, 6> a_fixed{2, 4, 8, 6, 8, 12}, dy_fixed{1, -2, 3, 4, 5, -6};
    const std::array<float, 3> b_fixed{2, 4, 2};
    const std::array<float, 6> da_fixed{0.5f, -0.5f, 1.5f, 2, 1.25f, -3};
    const std::array<float, 3> db_fixed{-6.5f, -2, 12};
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto ones = MakeElementwiseTensor(device, DataType::kFLOAT32, {6}, std::array<float, 6>{1, 1, 1, 1, 1, 1});
    const auto backward = [&](const ElementwiseTensor &output, const ElementwiseTensor &seed) {
        if (output->Dtype() == seed->Dtype()) {
            output->Backward(seed);
        } else {
            // Tensor::Backward checks the root dtype. The FP32 multiply supplies
            // a mixed-dtype seed to the BF16 operation through its autograd edge.
            const auto scale = std::make_shared<Tensor>(*ones, 0, output->Dims());
            output->Mul(scale)->Backward(seed);
        }
    };
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        const auto make = [&](const std::vector<int64_t> &shape, std::span<const float> values) {
            return MakeElementwiseTensor(device, dtype, shape, values);
        };
        auto a = make({2, 3}, a_fixed);
        auto b = make({3}, b_fixed);
        auto dy = MakeElementwiseTensor(device, DataType::kFLOAT32, {2, 3}, dy_fixed);
        auto [da, db] = DispatchDivBackward(device, dy, a, b);
        CheckElementwiseValues("DivBackward exact da (FP32 dy)", da, device, dtype, {2, 3}, da_fixed, true);
        CheckElementwiseValues("DivBackward exact db (FP32 dy)", db, device, dtype, {3}, db_fixed, true);

        a->RequiresGrad();
        b->RequiresGrad();
        for (int pass : {1, 2}) {
            backward(a->Div(b), dy);
            auto want_a = da_fixed;
            auto want_b = db_fixed;
            for (auto &value : want_a) {
                value *= pass;
            }
            for (auto &value : want_b) {
                value *= pass;
            }
            CheckElementwiseValues("Div autograd accumulated da", a->grad(), device, dtype, {2, 3}, want_a, true);
            CheckElementwiseValues("Div autograd accumulated db", b->grad(), device, dtype, {3}, want_b, true);
        }

        const auto check_div = [&](const char *label, const std::vector<int64_t> &a_shape,
                                   const std::vector<int64_t> &b_shape, std::span<const float> a_values,
                                   std::span<const float> b_values, std::span<const float> dy_values, bool signed_zero) {
            const auto [want_a, want_b] = ReferenceDivBackward(dy_values, a_values, b_values, a_shape, b_shape, dtype);
            auto left = make(a_shape, a_values);
            auto right = make(b_shape, b_values);
            auto seed = make(a_shape, dy_values);
            auto [grad_a, grad_b] = DispatchDivBackward(device, seed, left, right);
            CheckElementwiseValues(label, grad_a, device, dtype, a_shape, want_a, false, signed_zero);
            CheckElementwiseValues(label, grad_b, device, dtype, b_shape, want_b, false, signed_zero);
        };
        std::array<float, 24> large_a{}, large_dy{};
        for (size_t i = 0; i < large_a.size(); ++i) {
            large_a[i] = (int(i % 11) - 4) / 4.0f;
            large_dy[i] = (int(i % 7) - 3) / 2.0f;
        }
        check_div("DivBackward right axes [1,3,1]", {2, 3, 4}, {1, 3, 1}, large_a, b_fixed, large_dy, false);
        check_div("DivBackward omitted axis [3,1]", {2, 3, 4}, {3, 1}, large_a, b_fixed, large_dy, false);
        check_div("DivBackward scalar", {2, 3}, {}, a_fixed, std::span(b_fixed).first(1), dy_fixed, false);
        check_div("DivBackward empty da, zero db", {2, 0, 3}, {1, 1, 3}, {}, b_fixed, {}, false);
        check_div("DivBackward empty da and db", {2, 0, 3}, {0, 3}, {}, {}, {}, false);
        const std::array<float, 6> special_b{0.0f, -0.0f, inf, -inf, nan, 1e-18f};
        check_div("DivBackward same shape signed zero and nonfinite", {6}, {6}, a_fixed, special_b, dy_fixed, true);
        check_div("DivBackward reduced nonfinite", {2, 3}, {3}, a_fixed, std::span(special_b).first(3), dy_fixed,
                  false);

        const std::vector<int64_t> shape{6};
        const std::array<float, 6> exp_x{-1.0f, 2.0f, -0.25f, 100.0f, -inf, nan};
        const std::array<float, 6> log_x{2.0f, -2.0f, 0.0f, -0.0f, inf, nan};
        for (bool exponential : {true, false}) {
            const char *op = exponential ? "ExpBackward" : "LogBackward";
            auto operand = make(shape, exponential ? exp_x : log_x)->RequiresGrad();
            auto forward = [&]() { return exponential ? operand->Exp() : operand->Log(); };
            auto output = forward();
            auto saved = exponential ? output : operand;
            std::array<float, 6> accumulated{};
            for (bool first : {true, false}) {
                const auto grad_dtype = first ? dtype : DataType::kFLOAT32;
                const auto result_dtype = infini_train::PromoteDataTypes(dtype, grad_dtype);
                const auto seed = MakeElementwiseTensor(device, grad_dtype, shape, dy_fixed);
                std::array<float, 6> ref{};
                for (size_t i = 0; i < ref.size(); ++i) {
                    const auto x = RoundElementwise(exponential ? exp_x[i] : log_x[i], dtype);
                    const auto derivative = exponential ? RoundElementwise(std::exp(x), dtype)
                                                        : RoundElementwise(1.0f / x, result_dtype);
                    ref[i] = RoundElementwise(RoundElementwise(dy_fixed[i], grad_dtype) * derivative, result_dtype);
                }
                CheckElementwiseValues(op, DispatchUnaryBackward(device, op, seed, saved),
                                       device, result_dtype, shape, ref, false, true);
                backward(first ? output : forward(), seed);
                for (size_t i = 0; i < ref.size(); ++i) {
                    const auto leaf_grad = RoundElementwise(ref[i], dtype);
                    accumulated[i] = first ? leaf_grad : RoundElementwise(accumulated[i] + leaf_grad, dtype);
                }
                // An initialized leaf gradient keeps its dtype on mixed-dtype accumulation.
                CheckElementwiseValues(exponential ? "Exp autograd" : "Log autograd", operand->grad(), device, dtype,
                                       shape, accumulated, false, true);
            }
            auto empty = make({2, 0, 3}, {});
            CheckElementwiseValues("unary empty gradient", DispatchUnaryBackward(device, op, empty, empty),
                                   device, dtype, {2, 0, 3}, {});
        }

        const auto storage = make({7}, std::array<float, 7>{0, 2, 4, 1, 2, 4, 1});
        const auto offset = infini_train::kDataTypeToSize.at(dtype);
        const auto view = std::make_shared<Tensor>(*storage, offset, shape);
        const auto seed = make(shape, dy_fixed);
        std::array<float, 6> view_grad{};
        for (size_t i = 0; i < view_grad.size(); ++i) {
            view_grad[i] = dy_fixed[i] / std::array<float, 3>{2, 4, 1}[i % 3];
        }
        auto grad = DispatchUnaryBackward(device, "LogBackward", seed, view);
        for (int iter = 0; iter < 8; ++iter) {
            grad = DispatchUnaryBackward(device, "LogBackward", seed, view);
        }
        CheckElementwiseValues("LogBackward offset view and queued pool reuse", grad, device, dtype, shape,
                               view_grad, true);
    }

    // Characterize 910B behavior on a BF16 subnormal whose reciprocal is representable in FP32.
    const std::array<float, 2> subnormals{std::ldexp(1.0f, -127), -std::ldexp(1.0f, -127)};
    const auto subnormal = MakeElementwiseTensor(device, DataType::kBFLOAT16, {2}, subnormals);
    const auto seed = MakeElementwiseTensor(device, DataType::kFLOAT32, {2}, std::array<float, 2>{1, 1});
    auto result = DispatchUnaryBackward(device, "LogBackward", seed, subnormal);
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    runtime->SynchronizeStream(runtime->GetStream(device));
    const auto stored = ReadElementwiseTensor(*subnormal);
    const auto actual = ReadElementwiseTensor(*result);
    for (size_t i = 0; i < actual.size(); ++i) {
        CHECK_EQ(stored[i], subnormals[i]);
        CHECK_EQ(std::signbit(actual[i]), std::signbit(subnormals[i]));
        if (std::isfinite(actual[i])) {
            CHECK_EQ(actual[i], 1.0f / subnormals[i]);
        } else {
            CHECK(std::isinf(actual[i]));
        }
    }
    std::cout << "PASS: BF16 subnormal input to FP32 LogBackward gives " << actual[0] << ", " << actual[1] << std::endl;
}

void MeasureElementwiseBackward(Device device) {
    constexpr int warmups = 5, samples = 20;
    const std::vector<int64_t> shape{16, 128, 512}, b_shape{1, 128, 1};
    constexpr size_t size = 16 * 128 * 512;
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    auto *stream = runtime->GetStream(device);
    std::vector<float> a(size), dy(size);
    std::array<float, 128> b{};
    for (size_t i = 0; i < size; ++i) {
        a[i] = 0.5f + float(i % 7) / 8;
        dy[i] = (int(i % 13) - 5) / 8.0f;
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b[i] = 1.0f + float(i % 5) / 4;
    }
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        const auto *precision = dtype == DataType::kFLOAT32 ? "FP32" : "BF16";
        const auto bytes = infini_train::kDataTypeToSize.at(dtype);
        for (const char *op : {"ExpBackward", "LogBackward", "DivBackward"}) {
            const std::string_view name(op);
            const bool division = name == "DivBackward";
            const bool logarithm = name == "LogBackward";
            const auto x = MakeElementwiseTensor(device, dtype, shape, a);
            const auto seed = MakeElementwiseTensor(device, dtype, shape, dy);
            const auto right = division ? MakeElementwiseTensor(device, dtype, b_shape, b) : nullptr;
            const auto submit = [&]() -> ElementwiseGradients {
                if (division) {
                    return DispatchDivBackward(device, seed, x, right);
                }
                return {DispatchUnaryBackward(device, op, seed, x), nullptr};
            };

            const auto report_peak = [&](const char *phase) {
                const auto [used, reserved] = runtime->GetMemPoolPeakMB(device);
                std::cout << "POOL " << precision << " " << op << " " << phase << " live_peak_mib=" << used
                          << " reserved_peak_mib=" << reserved << std::endl;
            };
            runtime->SynchronizeStream(stream);
            runtime->ResetMemPoolHighWatermarks(device);
            report_peak("baseline");
            std::cout << "BEGIN " << precision << " " << op << " warmup" << std::endl;
            for (int i = 0; i < warmups; ++i) {
                const auto result = submit();
                runtime->SynchronizeStream(stream);
            }
            report_peak("warmup");
            runtime->SynchronizeStream(stream);
            runtime->ResetMemPoolHighWatermarks(device);
            report_peak("steady_baseline");
            std::cout << "BEGIN " << precision << " " << op << " steady" << std::endl;
            std::array<double, samples> elapsed_us{};
            ElementwiseGradients result;
            for (int i = 0; i < samples; ++i) {
                const auto start = std::chrono::steady_clock::now();
                auto gradients = submit();
                runtime->SynchronizeStream(stream);
                elapsed_us[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                if (i == samples - 1) {
                    result = std::move(gradients);
                }
            }
            report_peak("steady");
            std::ranges::sort(elapsed_us);
            std::cout << "BENCH " << precision << " " << op << " output_bytes="
                      << (size + (division ? b.size() : 0)) * bytes << " median_us="
                      << (elapsed_us[samples / 2 - 1] + elapsed_us[samples / 2]) / 2
                      << " p95_us=" << elapsed_us[18] << " warmups=" << warmups << " samples=" << samples << std::endl;

            if (division) {
                const auto [da, db] = ReferenceDivBackward(dy, a, b, shape, b_shape, dtype);
                CheckElementwiseValues("training-scale DivBackward da", result.first, device, dtype, shape, da);
                CheckElementwiseValues("training-scale DivBackward db", result.second, device, dtype, b_shape, db);
            } else {
                std::vector<float> reference(size);
                for (size_t i = 0; i < size; ++i) {
                    const auto factor = logarithm ? RoundElementwise(1.0f / a[i], dtype) : a[i];
                    reference[i] = RoundElementwise(dy[i] * factor, dtype);
                }
                CheckElementwiseValues(op, result.first, device, dtype, shape, reference);
            }
        }
    }
}

std::vector<int64_t> ExtremaOutputShape(std::vector<int64_t> shape, size_t axis, bool keep_dim) {
    shape.erase(shape.begin() + axis);
    if (keep_dim) {
        shape.insert(shape.begin() + axis, 1);
    }
    return shape;
}

size_t ExtremaStride(const std::vector<int64_t> &shape, size_t axis) {
    return std::accumulate(shape.begin() + axis + 1, shape.end(), size_t{1}, std::multiplies<>{});
}

std::vector<float> ReferenceExtrema(std::span<const float> values, const std::vector<int64_t> &shape, size_t axis,
                                    bool maximum, DataType dtype) {
    const size_t stride = ExtremaStride(shape, axis);
    const size_t width = shape[axis];
    const float identity = maximum ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    std::vector<float> reduced(values.size() / width, identity);
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t slice = i / (width * stride) * stride + i % stride;
        const float value = RoundElementwise(values[i], dtype);
        reduced[slice] = maximum ? std::max(reduced[slice], value) : std::min(reduced[slice], value);
    }
    return reduced;
}

std::vector<float> ReferenceExtremaBackward(std::span<const float> values, std::span<const float> reduced,
                                            std::span<const float> dy, const std::vector<int64_t> &shape, size_t axis,
                                            DataType dtype, DataType grad_dtype) {
    const size_t stride = ExtremaStride(shape, axis);
    const size_t width = shape[axis];
    std::vector<float> grad(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t slice = i / (width * stride) * stride + i % stride;
        if (RoundElementwise(values[i], dtype) == reduced[slice]) {
            grad[i] = RoundElementwise(dy[slice], grad_dtype);
        }
    }
    return grad;
}

ElementwiseTensor DispatchExtremaForward(const ElementwiseTensor &input, int64_t axis, bool keep_dim, bool maximum) {
    return infini_train::Dispatcher::Instance().Call<ElementwiseTensor>(
        {input->GetDevice().type(), maximum ? "MaxForward" : "MinForward"}, input, axis, keep_dim);
}

ElementwiseTensor DispatchExtremaBackward(const ElementwiseTensor &dy, const ElementwiseTensor &input,
                                          const ElementwiseTensor &reduced, int64_t axis, bool keep_dim, bool maximum) {
    return infini_train::Dispatcher::Instance().Call<ElementwiseTensor>(
        {input->GetDevice().type(), maximum ? "MaxBackward" : "MinBackward"}, dy, input, reduced, axis, keep_dim);
}

void CheckExtremaBackward(Device device) {
    const std::vector<int64_t> fixed_shape{2, 3};
    const std::array<float, 6> fixed{2, 2, -1, 4, 0, 0};
    const std::array<float, 2> seed{3, -2};
    const std::array<float, 6> max_grad{3, 3, 0, -2, 0, 0}, min_grad{0, 0, 3, 0, -2, -2};
    const std::array<float, 2> max_values{2, 4}, min_values{-1, 0};
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    auto *stream = runtime->GetStream(device);
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        const auto make = [&](const std::vector<int64_t> &shape, std::span<const float> data) {
            return MakeElementwiseTensor(device, dtype, shape, data);
        };
        for (bool keep_dim : {false, true}) {
            const auto shape = ExtremaOutputShape(fixed_shape, 1, keep_dim);
            const auto x = make(fixed_shape, fixed);
            const auto dy = make(shape, seed);
            const auto fp32_dy = MakeElementwiseTensor(device, DataType::kFLOAT32, shape, seed);
            for (bool maximum : {true, false}) {
                const auto reduced = DispatchExtremaForward(x, -1, keep_dim, maximum);
                const auto *forward_name = maximum ? "MaxForward fixed" : "MinForward fixed";
                const auto *backward_name = maximum ? "MaxBackward exact ties" : "MinBackward exact ties";
                const auto &expected = maximum ? max_grad : min_grad;
                CheckElementwiseValues(forward_name, reduced, device, dtype, shape, maximum ? max_values : min_values, true);
                CheckElementwiseValues(backward_name, DispatchExtremaBackward(dy, x, reduced, -1, keep_dim, maximum),
                                       device, dtype, fixed_shape, expected, true, true);
                CheckElementwiseValues("FP32 dy and saved extrema",
                                       DispatchExtremaBackward(fp32_dy, x, reduced, -1, keep_dim, maximum),
                                       device, DataType::kFLOAT32, fixed_shape, expected, true, true);
            }
        }

        const auto check_graph = [&](const char *label, const ElementwiseTensor &input, std::span<const float> values,
                                     int64_t dim, bool keep_dim, std::span<const float> upstream,
                                     bool check_accumulation = false) {
            const auto &shape = input->Dims();
            const size_t axis = dim < 0 ? dim + static_cast<int64_t>(shape.size()) : dim;
            const auto output_shape = ExtremaOutputShape(shape, axis, keep_dim);
            CHECK(input->RequiresGrad());
            auto dy = make(output_shape, upstream);
            for (bool maximum : {true, false}) {
                const auto ref = ReferenceExtrema(values, shape, axis, maximum, dtype);
                const auto ref_grad = ReferenceExtremaBackward(values, ref, upstream, shape, axis, dtype, dtype);
                const auto forward = [&] { return maximum ? input->Max(dim, keep_dim) : input->Min(dim, keep_dim); };
                auto reduced = forward();
                CheckElementwiseValues(label, reduced, device, dtype, output_shape, ref, true);
                reduced->Backward(dy);
                reduced.reset();
                CheckElementwiseValues(label, input->grad(), device, dtype, shape, ref_grad, true, true);
                if (check_accumulation) {
                    forward()->Backward(dy);
                    runtime->SynchronizeStream(stream);
                    const auto *op = maximum ? "Max" : "Min";
                    std::cout << "GRAPH_BEGIN " << infini_train::kDataTypeToDesc.at(dtype) << " " << op << std::endl;
                    forward()->Backward(dy);
                    std::cout << "GRAPH_END " << infini_train::kDataTypeToDesc.at(dtype) << " " << op << std::endl;
                    auto expected = ref_grad;
                    for (float &value : expected) {
                        value *= 3;
                    }
                    CheckElementwiseValues("Max/Min leaf gradient accumulation", input->grad(), device, dtype, shape,
                                           expected, true, true);
                }
                input->ZeroGrad(true);
            }
        };
        check_graph("Max/Min autograd last axis", make(fixed_shape, fixed), fixed, -1, false, seed, /*check_accumulation=*/true);
        check_graph("Max/Min autograd first axis", make(fixed_shape, fixed), fixed, 0, true,
                    std::array<float, 3>{2, -3, 5});
        const std::array<float, 12> middle{1, 2, 1, -1, 1, 4, 0, -2, 3, -2, 3, 1};
        check_graph("Max/Min middle axis", make({2, 3, 2}, middle), middle, -2, false,
                    std::array<float, 4>{2, -3, 5, -7});
        check_graph("Max/Min axis length one", make({2, 1, 3}, fixed), fixed, 1, true,
                    std::array<float, 6>{1, -2, 3, -4, 5, -6});
        check_graph("Max/Min scalar result", make({3}, std::span(fixed).first(3)), std::span(fixed).first(3), 0,
                    false, std::span(seed).first(1));
        check_graph("Max/Min non-reduced empty axis", make({3, 0, 2}, {}), {}, 0, false, {});
        const std::array<float, 9> zeros_and_ties{99, 0, -0.0f, 0, -0.0f, -3, -3, -3, -3};
        auto offset_storage = make({9}, zeros_and_ties);
        auto offset_input = std::make_shared<Tensor>(*offset_storage, infini_train::kDataTypeToSize.at(dtype),
                                                     std::vector<int64_t>{2, 4});
        check_graph("Max/Min signed-zero ties and offset view", offset_input,
                    std::span(zeros_and_ties).subspan(1), 1, true, std::array<float, 2>{3, -5});

        const std::vector<int64_t> special_shape{6, 4};
        const std::array<float, 24> special{nan, 2, 2, -1, 3, nan, -2, -2, 4, 4, 0, nan,
                                            nan, nan, nan, nan, inf, inf, -inf, -inf, 1, 1, 0, 0};
        const std::array<float, 6> nonfinite_dy{inf, -inf, nan, 7, nan, -inf};
        const auto x = make(special_shape, special);
        const auto dy = make({6}, nonfinite_dy);
        for (bool maximum : {true, false}) {
            const auto saved = DispatchExtremaForward(x, 1, false, maximum);
            CHECK(saved->Dims() == std::vector<int64_t>{6} && saved->Dtype() == dtype && saved->GetDevice() == device);
            runtime->SynchronizeStream(stream);
            const auto observed = ReadElementwiseTensor(*saved);
            const auto reference = ReferenceExtrema(special, special_shape, 1, maximum, dtype);
            for (size_t i = 0; i < observed.size(); ++i) {
                if (i >= 4 || !std::isnan(observed[i])) {
                    CHECK_EQ(observed[i], reference[i]) << "NaN behavior slice " << i;
                }
            }
            const auto *label = maximum ? "Max" : "Min";
            std::cout << "SPECIAL " << label << " " << infini_train::kDataTypeToDesc.at(dtype) << " saved";
            for (float value : observed) {
                std::cout << " " << value;
            }
            std::cout << std::endl;
            const auto expected = ReferenceExtremaBackward(special, observed, nonfinite_dy, special_shape, 1, dtype, dtype);
            const auto actual = DispatchExtremaBackward(dy, x, saved, 1, false, maximum);
            CheckElementwiseValues("nonfinite dy and observed saved values", actual, device, dtype, special_shape,
                                   expected, true, true);
            std::cout << "SPECIAL " << label << " " << infini_train::kDataTypeToDesc.at(dtype) << " grad";
            for (float value : ReadElementwiseTensor(*actual)) {
                std::cout << " " << value;
            }
            std::cout << std::endl;

            std::array<float, 6> nan_values;
            nan_values.fill(nan);
            const auto nan_saved = make({6}, nan_values);
            CheckElementwiseValues("saved NaN selects no gradients",
                                   DispatchExtremaBackward(dy, x, nan_saved, 1, false, maximum),
                                   device, dtype, special_shape, std::array<float, 24>{}, true, true);
        }
    }
}

void MeasureExtrema(Device device) {
    constexpr int warmups = 5, samples = 20;
    const std::vector<int64_t> shape{16, 128, 512};
    const size_t size = 16 * 128 * 512;
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    auto *stream = runtime->GetStream(device);
    std::vector<float> values(size);
    for (size_t i = 0; i < size; ++i) {
        // Adjacent pairs tie on either measured axis.
        values[i] = static_cast<float>((i % 512) / 2 % 11 + ((i / 512) % 128) / 2 % 13);
    }
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        const auto *precision = dtype == DataType::kFLOAT32 ? "FP32" : "BF16";
        const auto bytes = infini_train::kDataTypeToSize.at(dtype);
        const auto input = MakeElementwiseTensor(device, dtype, shape, values);
        for (int64_t axis : {-1, 1}) {
            const size_t normal_axis = axis < 0 ? axis + static_cast<int64_t>(shape.size()) : axis;
            const auto out_shape = ExtremaOutputShape(shape, normal_axis, false);
            std::vector<float> seeds(size / shape[normal_axis]);
            for (size_t i = 0; i < seeds.size(); ++i) {
                seeds[i] = float(int(i % 13) - 5) / 2;
            }
            for (std::string_view op : {"MinForward", "MaxBackward", "MinBackward"}) {
                const bool forward = op == "MinForward";
                const bool maximum = op == "MaxBackward";
                const auto dy = forward ? nullptr : MakeElementwiseTensor(device, dtype, out_shape, seeds);
                const auto saved = forward ? nullptr : DispatchExtremaForward(input, axis, false, maximum);
                const auto submit = [&] {
                    return forward ? DispatchExtremaForward(input, axis, false, false)
                                   : DispatchExtremaBackward(dy, input, saved, axis, false, maximum);
                };
                const auto peak = [&](const char *phase) {
                    const auto [live, reserved] = runtime->GetMemPoolPeakMB(device);
                    std::cout << "POOL " << precision << " " << op << " " << axis << " " << phase << " live_mib="
                              << live << " reserved_mib=" << reserved << std::endl;
                };
                runtime->SynchronizeStream(stream);
                runtime->ResetMemPoolHighWatermarks(device);
                peak("input_baseline");
                std::cout << "BEGIN " << precision << " " << op << " " << axis << " warmup" << std::endl;
                for (int i = 0; i < warmups; ++i) {
                    const auto output = submit();
                    runtime->SynchronizeStream(stream);
                }
                peak("warmup");
                runtime->SynchronizeStream(stream);
                runtime->ResetMemPoolHighWatermarks(device);
                peak("steady_baseline");
                std::cout << "BEGIN " << precision << " " << op << " " << axis << " steady" << std::endl;
                std::array<double, samples> elapsed{};
                ElementwiseTensor output;
                for (int i = 0; i < samples; ++i) {
                    const auto start = std::chrono::steady_clock::now();
                    auto result = submit();
                    runtime->SynchronizeStream(stream);
                    elapsed[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                    if (i == samples - 1) {
                        output = std::move(result);
                    }
                }
                peak("steady");
                std::ranges::sort(elapsed);
                std::cout << "BENCH " << precision << " " << op << " axis=" << axis
                          << " output_bytes=" << output->SizeInBytes() << " mask_bytes=" << (forward ? 0 : size)
                          << " zero_bytes=" << (forward ? 0 : bytes) << " median_us="
                          << (elapsed[samples / 2 - 1] + elapsed[samples / 2]) / 2
                          << " p95_us=" << elapsed[18] << " warmups=" << warmups << " samples=" << samples << std::endl;
                const auto reference = ReferenceExtrema(values, shape, normal_axis, maximum, dtype);
                if (forward) {
                    CheckElementwiseValues("training MinForward", output, device, dtype, out_shape, reference, true);
                } else {
                    const auto grad = ReferenceExtremaBackward(values, reference, seeds, shape, normal_axis, dtype, dtype);
                    CheckElementwiseValues("training extrema backward", output, device, dtype, shape, grad, true, true);
                }
            }
        }
    }
}

void RejectInvalidExtrema(Device device, std::string_view mode) {
    const auto fp32 = [&](std::vector<int64_t> shape) {
        return std::make_shared<Tensor>(shape, DataType::kFLOAT32, device);
    };
    if (mode == "--extrema-bad-axis") {
        DispatchExtremaForward(fp32({2, 3}), -3, false, false);
    } else if (mode == "--extrema-rank-zero") {
        DispatchExtremaForward(fp32({}), 0, false, false);
    } else if (mode == "--extrema-empty-axis") {
        DispatchExtremaForward(fp32({2, 0}), 1, false, false);
    } else if (mode == "--extrema-bad-dtype") {
        const auto half = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT16, device);
        DispatchExtremaForward(half, 0, false, false);
    } else if (mode == "--extrema-bad-gradient") {
        DispatchExtremaBackward(fp32({2, 1}), fp32({2, 3}), fp32({2}), 1, false, true);
    } else {
        LOG(FATAL) << "Unknown extrema smoke mode " << mode;
    }
    LOG(FATAL) << "Invalid extrema arguments were accepted " << mode;
}

ElementwiseTensor MakeGatherIndex(Device device, DataType dtype, const std::vector<int64_t> &shape,
                                  std::span<const int64_t> values) {
    auto index = std::make_shared<Tensor>(shape, dtype, device);
    CHECK_EQ(index->NumElements(), values.size());
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    auto *stream = runtime->GetStream(device);
    if (dtype == DataType::kINT32) {
        std::vector<int32_t> narrow;
        narrow.reserve(values.size());
        for (int64_t value : values) {
            CHECK_GE(value, std::numeric_limits<int32_t>::min());
            CHECK_LE(value, std::numeric_limits<int32_t>::max());
            narrow.push_back(static_cast<int32_t>(value));
        }
        runtime->MemcpyAsync(index->DataPtr(), narrow.data(), index->SizeInBytes(),
                             infini_train::core::MemcpyKind::kH2D, stream);
    } else {
        CHECK(dtype == DataType::kINT64);
        runtime->MemcpyAsync(index->DataPtr(), values.data(), index->SizeInBytes(),
                             infini_train::core::MemcpyKind::kH2D, stream);
    }
    return index;
}

ElementwiseTensor DispatchGatherBackward(const ElementwiseTensor &dy, const ElementwiseTensor &index, int64_t dim,
                                         const std::vector<int64_t> &input_dims) {
    return infini_train::Dispatcher::Instance().Call<ElementwiseTensor>(
        {dy->GetDevice().type(), "GatherBackward"}, dy, index, dim, input_dims);
}

std::vector<size_t> ReferenceGatherOffsets(std::span<const int64_t> index, const std::vector<int64_t> &index_shape,
                                           const std::vector<int64_t> &target, size_t axis) {
    std::vector<size_t> offsets(index.size());
    for (size_t i = 0; i < index.size(); ++i) {
        int64_t selected = index[i];
        if (selected < 0) {
            selected += target[axis];
        }
        selected = std::clamp(selected, int64_t{0}, target[axis] - 1);

        size_t source_offset = i;
        size_t stride = 1;
        for (size_t d = target.size(); d-- > 0;) {
            const auto coordinate = source_offset % index_shape[d];
            source_offset /= index_shape[d];
            offsets[i] += (d == axis ? selected : coordinate) * stride;
            stride *= target[d];
        }
    }
    return offsets;
}

std::vector<float> ReferenceScatterAdd(std::span<const size_t> offsets, std::span<const float> dy,
                                       const std::vector<int64_t> &shape, DataType dtype) {
    CHECK_EQ(offsets.size(), dy.size());
    std::vector<double> sum(std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>{}));
    for (size_t i = 0; i < dy.size(); ++i) {
        sum.at(offsets[i]) += RoundElementwise(dy[i], dtype);
    }
    std::vector<float> output;
    output.reserve(sum.size());
    for (auto x : sum) {
        output.push_back(RoundElementwise(static_cast<float>(x), dtype));
    }
    return output;
}

std::vector<float> ReferenceGather(std::span<const size_t> offsets, std::span<const float> input, DataType dtype) {
    std::vector<float> output;
    output.reserve(offsets.size());
    for (auto offset : offsets) {
        output.push_back(RoundElementwise(input[offset], dtype));
    }
    return output;
}

ElementwiseTensor ApplyScatterAdd(const ElementwiseTensor &values, const ElementwiseTensor &index, int64_t dim,
                                  const std::vector<int64_t> &output_shape) {
    return std::make_shared<infini_train::autograd::ScatterAdd>(dim, output_shape)->Apply({values, index}).at(0);
}

void CheckClippedGather(Device device) {
    const std::array<int64_t, 4> ids{-5, -4, -1, 4};
    for (const auto index_dtype : {DataType::kINT32, DataType::kINT64}) {
        const auto index = MakeGatherIndex(device, index_dtype, {4}, ids);
        for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
            const auto data = MakeElementwiseTensor(device, dtype, {4}, std::array{7.0f, 4.0f, -1.0f, 5.0f});
            const auto dy = MakeElementwiseTensor(device, dtype, {4}, std::array{1.0f, 2.0f, 4.0f, 8.0f});
            CheckElementwiseValues("GatherForward clips signed indices", data->Gather(-1, index), device, dtype, {4},
                                   std::array{7.0f, 7.0f, 5.0f, 5.0f}, true);
            CheckElementwiseValues("GatherBackward clips signed indices", DispatchGatherBackward(dy, index, -1, {4}),
                                   device, dtype, {4}, std::array{3.0f, 0.0f, 0.0f, 12.0f}, true);
        }
    }
}

void CheckGatherBackward(Device device) {
    const std::vector<int64_t> target{2, 4}, indices_shape{2, 3};
    const std::array<int64_t, 6> ids{1, 1, -1, 0, 0, 2};
    const std::array<float, 6> updates{2, 3, 5, -1, 4, 6};
    const std::array<float, 8> exact{0, 5, 0, 5, 3, 0, 6, 0};
    const std::array<int64_t, 4> clipped_ids{-5, -4, -1, 4};
    const std::array<float, 4> clipped_updates{1, 2, 4, 8}, clipped_exact{3, 0, 0, 12};
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    auto *stream = runtime->GetStream(device);
    for (auto index_dtype : {DataType::kINT32, DataType::kINT64}) {
        const auto make_index = [&](const std::vector<int64_t> &shape, std::span<const int64_t> data) {
            return MakeGatherIndex(device, index_dtype, shape, data);
        };
        std::cout << "INDEX " << infini_train::kDataTypeToDesc.at(index_dtype) << std::endl;
        for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
            const auto make = [&](const std::vector<int64_t> &shape, std::span<const float> data) {
                return MakeElementwiseTensor(device, dtype, shape, data);
            };
            const auto index = make_index(indices_shape, ids);
            const auto delta = make(indices_shape, updates);
            CheckElementwiseValues("GatherBackward exact repeated indices", DispatchGatherBackward(delta, index, -1, target),
                                   device, dtype, target, exact, true, true);

            const auto edge_index = make_index({4}, clipped_ids);
            const auto edge_dy = make({4}, clipped_updates);
            CheckElementwiseValues("GatherBackward clips signed indices", DispatchGatherBackward(edge_dy, edge_index, 0, {4}),
                                   device, dtype, {4}, clipped_exact, true, true);
            CheckElementwiseValues("ScatterAdd forward clips signed indices", ApplyScatterAdd(edge_dy, edge_index, 0, {4}),
                                   device, dtype, {4}, clipped_exact, true, true);

            const auto wide = index_dtype == DataType::kINT64;
            const std::array<int64_t, 2> limits{wide ? std::numeric_limits<int64_t>::min()
                                                   : std::numeric_limits<int32_t>::min(),
                                                wide ? std::numeric_limits<int64_t>::max()
                                                     : std::numeric_limits<int32_t>::max()};
            const auto extreme_index = make_index({2}, limits);
            const auto extreme_dy = make({2}, std::array<float, 2>{3, 5});
            CheckElementwiseValues("integer limits clamp without overflow",
                                   DispatchGatherBackward(extreme_dy, extreme_index, 0, {4}),
                                   device, dtype, {4}, std::array<float, 4>{3, 0, 0, 5}, true, true);
            for (const auto cap : {int64_t{0}, int64_t{4}}) {
                const std::vector<int64_t> out_shape{2, cap};
                const std::vector<float> zeros(2 * cap);
                CheckElementwiseValues("empty index and seed",
                                       DispatchGatherBackward(make({2, 0}, {}), make_index({2, 0}, {}), -1, out_shape),
                                       device, dtype, out_shape, zeros, true, true);
            }

            // Non-last axis with more updates than target rows and a shorter non-gather axis.
            const std::vector<int64_t> out_shape{3, 2}, src_shape{4, 1};
            const std::array<int64_t, 4> graph_ids{1, -3, -1, 1};
            const std::array<float, 4> values{2, -4, 5, 1};
            const std::array<float, 6> dense{3, 4, -2, 6, 1, -3};
            const auto addresses = ReferenceGatherOffsets(graph_ids, src_shape, out_shape, 0);
            const auto dense_values = make(out_shape, dense)->RequiresGrad();
            const auto sparse_values = make(src_shape, values)->RequiresGrad();
            const auto scatter_reference = ReferenceScatterAdd(addresses, values, out_shape, dtype);
            const auto gather_reference = ReferenceGather(addresses, dense, dtype);
            const auto padded = make_index({5}, std::array<int64_t, 5>{999, 1, -3, -1, 1});
            const auto graph_index = std::make_shared<Tensor>(*padded, infini_train::kDataTypeToSize.at(index_dtype),
                                                              src_shape)->RequiresGrad();
            const auto gather_seed = make(src_shape, values);
            const auto scatter_seed = make(out_shape, dense);
            for (bool gather : {true, false}) {
                const auto forward = [&] {
                    return gather ? dense_values->Gather(0, graph_index) : ApplyScatterAdd(sparse_values, graph_index, 0, out_shape);
                };
                const auto &forward_reference = gather ? gather_reference : scatter_reference;
                const auto &output_shape = gather ? src_shape : out_shape;
                auto output = forward();
                CheckElementwiseValues(gather ? "Tensor::Gather forward" : "ScatterAdd forward", output,
                                       device, dtype, output_shape, forward_reference, true);
                const auto &seed = gather ? gather_seed : scatter_seed;
                output->Backward(seed);
                output.reset();
                forward()->Backward(seed);
                runtime->SynchronizeStream(stream);
                const auto *op = gather ? "Gather" : "ScatterAdd";
                const auto *precision = dtype == DataType::kFLOAT32 ? "FP32" : "BF16";
                std::cout << "GRAPH_BEGIN " << precision << " " << infini_train::kDataTypeToDesc.at(index_dtype)
                          << " " << op << std::endl;
                forward()->Backward(seed);
                std::cout << "GRAPH_END " << precision << " " << infini_train::kDataTypeToDesc.at(index_dtype)
                          << " " << op << std::endl;

                auto expected = gather ? scatter_reference : gather_reference;
                for (float &value : expected) {
                    value *= 3;
                }
                const auto &leaf = gather ? dense_values : sparse_values;
                CheckElementwiseValues(op, leaf->grad(), device, dtype, leaf->Dims(), expected, true, true);
                CHECK(!graph_index->grad()) << op << " must leave index gradient unset";
            }
        }
    }
}

void MeasureGatherBackward(Device device) {
    constexpr int warmups = 5, samples = 20;
    constexpr size_t rows = 1024, updates_per_row = 1024, target_width = 4096;
    const std::vector<int64_t> index_shape{rows, updates_per_row}, target{rows, target_width};
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    auto *stream = runtime->GetStream(device);
    std::vector<int64_t> ids(rows * updates_per_row);
    std::vector<float> updates(ids.size());
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        const auto *precision = dtype == DataType::kFLOAT32 ? "FP32" : "BF16";
        for (auto index_dtype : {DataType::kINT32, DataType::kINT64}) {
            const auto *id_type = index_dtype == DataType::kINT32 ? "INT32" : "INT64";
            for (size_t destinations : {1024, 1, 4}) {
                for (size_t i = 0; i < ids.size(); ++i) {
                    const size_t row = i / updates_per_row, column = i % updates_per_row;
                    ids[i] = (row * 17 + (column % destinations) * 3) % target_width;
                    updates[i] = destinations == 1 ? 1.0f : float(int((i * 11 + row) % 29) - 13) / 16;
                }
                const auto index = MakeGatherIndex(device, index_dtype, index_shape, ids);
                const auto dy = MakeElementwiseTensor(device, dtype, index_shape, updates);
                const auto peak = [&](const char *phase) {
                    const auto [live, reserved] = runtime->GetMemPoolPeakMB(device);
                    std::cout << "POOL " << precision << " " << id_type << " " << destinations << " " << phase
                              << " live_mib=" << live << " reserved_mib=" << reserved << std::endl;
                };
                runtime->SynchronizeStream(stream);
                runtime->ResetMemPoolHighWatermarks(device);
                peak("input_baseline");
                std::cout << "BEGIN " << precision << " " << id_type << " " << destinations << " warmup" << std::endl;
                for (int i = 0; i < warmups; ++i) {
                    const auto output = DispatchGatherBackward(dy, index, 1, target);
                    runtime->SynchronizeStream(stream);
                }
                peak("warmup");
                runtime->SynchronizeStream(stream);
                runtime->ResetMemPoolHighWatermarks(device);
                peak("steady_baseline");
                std::cout << "BEGIN " << precision << " " << id_type << " " << destinations << " steady" << std::endl;
                std::array<double, samples> elapsed{};
                ElementwiseTensor output;
                for (int i = 0; i < samples; ++i) {
                    const auto start = std::chrono::steady_clock::now();
                    auto result = DispatchGatherBackward(dy, index, 1, target);
                    runtime->SynchronizeStream(stream);
                    elapsed[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                    if (i == samples - 1) {
                        output = std::move(result);
                    }
                }
                peak("steady");
                std::ranges::sort(elapsed);
                std::cout << "BENCH " << precision << " " << id_type << " targets_per_row=" << destinations
                          << " updates_per_target=" << updates_per_row / destinations << " output_bytes=" << output->SizeInBytes()
                          << " median_us=" << (elapsed[samples / 2 - 1] + elapsed[samples / 2]) / 2
                          << " p95_us=" << elapsed[18] << " warmups=" << warmups << " samples=" << samples << std::endl;
                const auto addresses = ReferenceGatherOffsets(ids, index_shape, target, 1);
                const auto expected = ReferenceScatterAdd(addresses, updates, target, dtype);
                CheckElementwiseValues("training-scale GatherBackward", output, device, dtype, target, expected, true, true);
            }
        }
    }
}

using TensorComparison = ElementwiseTensor (Tensor::*)(const ElementwiseTensor &);
constexpr auto kInt64 = DataType::kINT64;
constexpr std::array<std::pair<const char *, TensorComparison>, 6> kTensorComparisons{{
    {"EqualsForward", &Tensor::Equals},
    {"LtForward", &Tensor::Lt},
    {"LeForward", &Tensor::Le},
    {"GtForward", &Tensor::Gt},
    {"GeForward", &Tensor::Ge},
    {"AndForward", &Tensor::And},
}};

template <typename Right>
ElementwiseTensor DispatchComparison(const char *op, const ElementwiseTensor &lhs, const Right &rhs) {
    return infini_train::Dispatcher::Instance().Call<ElementwiseTensor>({lhs->GetDevice().type(), op}, lhs, rhs);
}

template <typename T> bool ReferenceComparison(std::string_view op, T lhs, T rhs) {
    if (op == "EqualsForward") {
        return lhs == rhs;
    }
    if (op == "LtForward") {
        return lhs < rhs;
    }
    if (op == "LeForward" || op == "LeScalarForward") {
        return lhs <= rhs;
    }
    if (op == "GtForward" || op == "GtScalarForward") {
        return lhs > rhs;
    }
    if (op == "GeForward") {
        return lhs >= rhs;
    }
    CHECK(op == "AndForward") << op;
    return lhs != 0 && rhs != 0;
}

void CheckComparisonResult(const char *label, const ElementwiseTensor &output, const ElementwiseTensor &lhs,
                           DataType dtype, std::span<const float> expected) {
    const auto device = lhs->GetDevice();
    if (dtype != kInt64) {
        CheckElementwiseValues(label, output, device, dtype, lhs->Dims(), expected, true, true);
        return;
    }

    CHECK(output->GetDevice() == device && output->Dims() == lhs->Dims() && output->Dtype() == kInt64) << label;
    CHECK_EQ(output->NumElements(), expected.size()) << label;
    if (!expected.empty()) {
        const auto host = output->To(Device());
        const auto *data = static_cast<const int64_t *>(host.DataPtr());
        for (size_t i = 0; i < expected.size(); ++i) {
            CHECK_EQ(data[i], static_cast<int64_t>(expected[i])) << label << " element " << i;
        }
    }
    std::cout << "PASS: " << label << " INT64 max_abs=0" << std::endl;
}

template <typename T>
std::vector<float> ReferenceComparisonTensor(const char *op, const std::vector<T> &lhs, const std::vector<T> &rhs,
                                             size_t last_extent) {
    // The fixtures use matching shapes, scalar tensors, or a vector of values along axis 1.
    std::vector<float> expected(lhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
        const size_t other = rhs.size() == lhs.size() ? i : (i / last_extent) % rhs.size();
        expected[i] = ReferenceComparison(op, lhs[i], rhs[other]);
    }
    return expected;
}

template <typename T>
void CheckTensorComparisons(const ElementwiseTensor &lhs, const ElementwiseTensor &rhs, DataType dtype,
                            const std::vector<T> &x, const std::vector<T> &y) {
    for (const auto &[op, forward] : kTensorComparisons) {
        const auto output = ((*lhs).*forward)(rhs);
        const auto expected = ReferenceComparisonTensor(op, x, y, lhs->Dims().empty() ? 1 : lhs->Dims().back());
        CheckComparisonResult(op, output, lhs, dtype, expected);
    }
}

template <typename T>
void CheckScalarComparisons(const ElementwiseTensor &lhs, const std::vector<T> &values, float scalar, T converted) {
    for (const auto *op : {"LeScalarForward", "GtScalarForward"}) {
        std::vector<float> expected(values.size());
        for (size_t i = 0; i < values.size(); ++i) { expected[i] = ReferenceComparison(op, values[i], converted); }
        const auto output = std::string_view(op) == "LeScalarForward" ? lhs->Le(scalar) : lhs->Gt(scalar);
        CheckComparisonResult(op, output, lhs, lhs->Dtype(), expected);
    }
}

void CheckComparisons(Device device) {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr int64_t high = int64_t{1} << 53;
    const std::vector<float> x{nan,  nan,        -0.0f,  0.0f,   -inf,      inf,   -1.0f, 0.5f,
                               1.0f, 1.0078125f, 1.003f, -1.9f,  1.015625f, 1.02f, 2.0f,  -2.0f,
                               3.0f, -0.25f,     256.0f, 258.0f, -0.0f,     nan,   inf,   0.0f};
    const std::vector<float> y{1.0f,       0.0f,  -2.0f,      0.0f,   -inf,      -inf,  nan,  -0.5f,
                               1.0078125f, 1.0f,  1.0078125f, -1.9f,  1.015625f, 1.01f, 3.0f, 2.0f,
                               -3.0f,      0.25f, 258.0f,     256.0f, -0.0f,     nan,   inf,  -0.0f};
    const std::vector<float> bcast{0.0f, nan, 1.0078125f}, scalar_tensor{-1.0f};
    const std::vector<int64_t> xi{high + 1, high, INT64_MIN, INT64_MAX, 0, -1, 1, 4, -high - 1, high + 3, 257, 259,
                                  -9,       -3,   -2,        2,         3, 8,  0, 1, 255,       261,      -1,  -3};
    const std::vector<int64_t> yi{high, high + 1, INT64_MAX, INT64_MIN, 0,  1, -1, 4, -high, high + 5, 256, 260,
                                  0,    -4,       -2,        2,         -3, 4, 5,  0, 256,   260,      10,  -3};
    const std::vector<int64_t> bcast_i{high, 0, INT64_MIN}, scalar_i{high + 1};
    const std::vector<int64_t> shape{2, 3, 4}, rhs_shape{1, 3, 1}, empty_shape{0, 3, 4};

    const auto quantize = [](std::vector<float> values, DataType dtype) {
        for (float &value : values) { value = RoundElementwise(value, dtype); }
        return values;
    };
    for (auto dtype : {kFp32, kBf16}) {
        const auto lhs = MakeElementwiseTensor(device, dtype, shape, x);
        const auto stored = quantize(x, dtype);
        CheckTensorComparisons(lhs, MakeElementwiseTensor(device, dtype, shape, y), dtype, stored, quantize(y, dtype));
        CheckTensorComparisons(lhs, MakeElementwiseTensor(device, dtype, rhs_shape, bcast), dtype, stored,
                               quantize(bcast, dtype));
        CheckTensorComparisons(lhs, MakeElementwiseTensor(device, dtype, {}, scalar_tensor), dtype, stored,
                               scalar_tensor);
        const auto empty = MakeElementwiseTensor(device, dtype, empty_shape, {});
        CheckTensorComparisons(empty, MakeElementwiseTensor(device, dtype, rhs_shape, bcast), dtype, {}, bcast);
        for (float value : {1.003f, -1.9f, -0.0f, inf, -inf, nan}) {
            CheckScalarComparisons(lhs, stored, value, RoundElementwise(value, dtype));
        }
        CheckScalarComparisons(empty, {}, 1.003f, RoundElementwise(1.003f, dtype));
    }
    const auto ints = MakeGatherIndex(device, kInt64, shape, xi);
    CheckTensorComparisons(ints, MakeGatherIndex(device, kInt64, shape, yi), kInt64, xi, yi);
    CheckTensorComparisons(ints, MakeGatherIndex(device, kInt64, rhs_shape, bcast_i), kInt64, xi, bcast_i);
    CheckTensorComparisons(ints, MakeGatherIndex(device, kInt64, {}, scalar_i), kInt64, xi, scalar_i);
    const auto empty_ints = MakeGatherIndex(device, kInt64, empty_shape, {});
    CheckTensorComparisons(empty_ints, MakeGatherIndex(device, kInt64, rhs_shape, bcast_i), kInt64, {}, bcast_i);
    for (float value : {2.9f, -1.9f, -0.0f, static_cast<float>(high), -0x1p63f}) {
        CheckScalarComparisons(ints, xi, value, static_cast<int64_t>(value));
    }
    CheckScalarComparisons(empty_ints, {}, -1.9f, int64_t{-1});

    const auto fp = MakeElementwiseTensor(device, kFp32, shape, x);
    const auto bf = MakeElementwiseTensor(device, kBf16, shape, y);
    const std::vector<float> xi_float(xi.begin(), xi.end());
    CheckTensorComparisons(fp, bf, kFp32, x, quantize(y, kBf16));
    CheckTensorComparisons(bf, fp, kFp32, quantize(y, kBf16), x);
    CheckTensorComparisons(fp, ints, kFp32, x, xi_float);
    CheckTensorComparisons(ints, fp, kFp32, xi_float, x);
    CheckTensorComparisons(bf, ints, kBf16, quantize(y, kBf16), quantize(xi_float, kBf16));
    CheckTensorComparisons(ints, bf, kBf16, quantize(xi_float, kBf16), quantize(y, kBf16));

    const auto seed = MakeElementwiseTensor(device, kFp32, {2}, std::array{nan, nan});
    const auto truth = MakeElementwiseTensor(device, kFp32, {2}, std::array{1.0f, 0.0f});
    CheckComparisonResult("EqualsForward NaN == NaN", seed->Equals(seed), seed, kFp32, std::array{0.0f, 0.0f});
    CheckComparisonResult("AndForward NaN & [1,0]", seed->And(truth), seed, kFp32, std::array{1.0f, 0.0f});
}

template <typename T>
void MeasureComparisonTyped(Device device, const char *op, DataType lhs_dtype, DataType rhs_dtype,
                            std::string_view layout) {
    const auto scalar_op = std::string_view(op).find("Scalar") != std::string_view::npos;
    CHECK(scalar_op ? layout == "scalar" : (layout == "same" || layout == "broadcast")) << layout;
    const std::vector<int64_t> shape{16, 128, 512},
        rhs_shape = layout == "broadcast" ? std::vector<int64_t>{1, 128, 1} : shape;
    constexpr size_t size = 16 * 128 * 512;
    constexpr int64_t high = int64_t{1} << 53;
    std::vector<T> x(size), y(scalar_op ? 0 : layout == "broadcast" ? 128 : size);
    const auto make_values = [](std::vector<T> &values, int multiplier, DataType dtype) {
        for (size_t i = 0; i < values.size(); ++i) {
            const auto value = static_cast<int>(i * multiplier % 41) - 20;
            if constexpr (std::is_same_v<T, int64_t>) {
                values[i] = value == 0 ? 0 : high + value;
            } else {
                values[i] = RoundElementwise(value / 16.0f, dtype);
            }
        }
    };
    const auto make_tensor = [&](DataType dtype, const std::vector<int64_t> &dims, const std::vector<T> &values) {
        if constexpr (std::is_same_v<T, int64_t>) {
            return MakeGatherIndex(device, dtype, dims, values);
        } else {
            return MakeElementwiseTensor(device, dtype, dims, values);
        }
    };
    make_values(x, 17, lhs_dtype);
    make_values(y, 7, rhs_dtype);
    const auto lhs = make_tensor(lhs_dtype, shape, x);
    const auto dtype = infini_train::PromoteDataTypes(lhs_dtype, rhs_dtype);
    ElementwiseTensor output;
    std::vector<float> expected;
    if (scalar_op) {
        constexpr float scalar = std::is_same_v<T, int64_t> ? float(high) : 0.503f;
        const T converted
            = std::is_same_v<T, int64_t> ? static_cast<T>(scalar) : static_cast<T>(RoundElementwise(scalar, dtype));
        output = BenchmarkCoverage(device, op, dtype, [&] { return DispatchComparison(op, lhs, scalar); });
        expected.resize(x.size());
        for (size_t i = 0; i < x.size(); ++i) { expected[i] = ReferenceComparison(op, x[i], converted); }
    } else {
        const auto rhs = make_tensor(rhs_dtype, rhs_shape, y);
        output = BenchmarkCoverage(device, op, dtype, [&] { return DispatchComparison(op, lhs, rhs); });
        expected = ReferenceComparisonTensor(op, x, y, shape.back());
    }
    CheckComparisonResult(op, output, lhs, dtype, expected);
    std::cout << "OUTPUT bytes=" << output->SizeInBytes() << std::endl;
}

void RejectComparison(Device device, std::string_view mode) {
    const auto make = [](Device where, DataType dtype, const std::vector<int64_t> &shape) {
        return std::make_shared<Tensor>(shape, dtype, where);
    };
    const auto lhs = make(device, kFp32, {2, 3, 4});
    if (mode == "device") {
        lhs->Lt(make(Device(), kFp32, {2, 3, 4}));
    } else if (mode == "shape") {
        lhs->Le(make(device, kFp32, {2, 2, 4}));
    } else if (mode == "or-shape") {
        make(device, kFp32, {2, 3})->Or(make(device, kFp32, {2}));
    } else if (mode == "rank") {
        lhs->Ge(make(device, kFp32, {1, 2, 3, 4}));
    } else if (mode == "dtype") {
        lhs->And(make(device, DataType::kINT32, {2, 3, 4}));
    } else if (mode == "scalar-overflow") {
        make(device, kInt64, {3})->Le(0x1p63f);
    } else if (mode == "scalar-underflow") {
        make(device, kInt64, {0})->Gt(-std::numeric_limits<float>::infinity());
    } else if (mode == "scalar-nan") {
        make(device, kInt64, {3})->Gt(std::numeric_limits<float>::quiet_NaN());
    } else if (mode == "scalar-dtype") {
        make(device, DataType::kFLOAT16, {3})->Le(1.5f);
    } else {
        LOG(FATAL) << "Unknown comparison rejection mode " << mode;
    }
    LOG(FATAL) << "Invalid comparison input was accepted " << mode;
}

void RejectInvalidGather(Device device, std::string_view mode) {
    const auto tensor = [&](const std::vector<int64_t> &shape, DataType type) {
        return std::make_shared<Tensor>(shape, type, device);
    };
    const auto dy = tensor({1, 2}, mode == "--gather-bad-dtype" ? DataType::kFLOAT16 : DataType::kFLOAT32);
    const auto index = tensor(mode == "--gather-bad-shape" ? std::vector<int64_t>{1, 1} : std::vector<int64_t>{1, 2},
                              mode == "--gather-bad-index" ? DataType::kFLOAT32 : DataType::kINT64);
    if (mode == "--gather-bad-axis") {
        DispatchGatherBackward(dy, index, -3, {1, 4});
    } else if (mode == "--gather-empty-axis") {
        DispatchGatherBackward(dy, index, 1, {1, 0});
    } else if (mode == "--gather-bad-non-gather") {
        DispatchGatherBackward(dy, index, 0, {1, 1});
    } else if (mode == "--gather-bad-index" || mode == "--gather-bad-shape" || mode == "--gather-bad-dtype") {
        DispatchGatherBackward(dy, index, 1, {1, 4});
    } else {
        LOG(FATAL) << "Unknown Gather smoke mode " << mode;
    }
    LOG(FATAL) << "Invalid GatherBackward arguments were accepted " << mode;
}

void CheckOrBroadcast(Device device) {
    const std::vector<int64_t> lhs_shape{2, 3}, rhs_shape{3};
    const std::array<float, 6> zeros{}, expected{0, 1, 0, 0, 1, 0};
    const std::array<float, 3> rhs_values{0, 1, 0};
    for (const auto dtype : {kFp32, kBf16}) {
        const auto lhs = MakeElementwiseTensor(device, dtype, lhs_shape, zeros);
        const auto rhs = MakeElementwiseTensor(device, dtype, rhs_shape, rhs_values);
        CheckComparisonResult("OrForward trailing broadcast", lhs->Or(rhs), lhs, dtype, expected);
    }
    const auto ints = MakeGatherIndex(device, kInt64, lhs_shape, std::array<int64_t, 6>{});
    const auto int_rhs = MakeGatherIndex(device, kInt64, rhs_shape, std::array<int64_t, 3>{0, 1, 0});
    CheckComparisonResult("OrForward trailing broadcast", ints->Or(int_rhs), ints, kInt64, expected);
    const auto floats = MakeElementwiseTensor(device, kFp32, rhs_shape, rhs_values);
    CheckComparisonResult("OrForward mixed dtype promotion", ints->Or(floats), ints, kFp32, expected);
}

template <typename T>
void CheckNumberScalar(Device device, DataType dtype, const std::array<T, 3> &values) {
    const std::vector<int64_t> shape{3};
    Tensor host(shape, dtype);
    std::copy(values.begin(), values.end(), static_cast<T *>(host.DataPtr()));
    const auto input = std::make_shared<Tensor>(host.To(device));
    const auto verify = [&](const char *label, const ElementwiseTensor &output, const std::array<T, 3> &expected) {
        CHECK(output->GetDevice() == device && output->Dims() == shape && output->Dtype() == dtype) << label;
        const auto host_output = output->To(Device());
        const auto *actual = static_cast<const T *>(host_output.DataPtr());
        for (size_t i = 0; i < expected.size(); ++i) {
            if constexpr (std::is_same_v<T, infini_train::BF16>) {
                CHECK_EQ(static_cast<float>(actual[i]), static_cast<float>(expected[i])) << label << " element " << i;
            } else {
                CHECK_EQ(actual[i], expected[i]) << label << " element " << i;
            }
        }
    };

    verify("EqualsScalarForward one", input->Equals(1.0f), {T(1), T(0), T(0)});
    const auto zero_mask = input->Equals(0.0f);
    verify("EqualsScalarForward zero", zero_mask, {T(0), T(1), T(0)});
    std::cout << "PASS: EqualsScalarForward scalar storage " << infini_train::kDataTypeToDesc.at(dtype) << std::endl;
    // CANN 9.2.0 supports UINT8 scalar comparison but excludes UINT8 from InplaceMaskedFillScalar.
    if (dtype != DataType::kUINT8) {
        verify("ApplyMask zero", input->MaskedFill(input, 0.0f), {T(0), T(0), values[2]});
        verify("ApplyMask one", input->MaskedFill(zero_mask, 1.0f), {T(1), T(1), values[2]});
        std::cout << "PASS: ApplyMask scalar storage " << infini_train::kDataTypeToDesc.at(dtype) << std::endl;
    }
}

void CheckNumberScalars(Device device) {
    CheckNumberScalar(device, DataType::kINT32, std::array<int32_t, 3>{1, 0, 1065353216});
    CheckNumberScalar(device, DataType::kINT64, std::array<int64_t, 3>{1, 0, -9});
    CheckNumberScalar(device, DataType::kUINT8, std::array<uint8_t, 3>{1, 0, 255});
    CheckNumberScalar(device, kFp32, std::array{1.0f, 0.0f, -3.5f});
    using infini_train::BF16;
    CheckNumberScalar(device, kBf16, std::array{BF16(1.0f), BF16(0.0f), BF16(-3.5f)});

    Tensor host({2}, DataType::kBOOL);
    auto *values = static_cast<bool *>(host.DataPtr());
    values[0] = true;
    values[1] = false;
    const auto input = std::make_shared<Tensor>(host.To(device));
    const auto check = [&](const ElementwiseTensor &result, bool first, bool second) {
        CHECK(result->Dims() == input->Dims() && result->Dtype() == DataType::kBOOL);
        const auto host_result = result->To(Device());
        const auto *actual = static_cast<const bool *>(host_result.DataPtr());
        CHECK_EQ(actual[0], first);
        CHECK_EQ(actual[1], second);
    };
    check(input->Equals(1.0f), true, false);
    const auto false_mask = input->Equals(0.0f);
    check(false_mask, false, true);
    check(input->MaskedFill(input, 0.0f), false, false);
    check(input->MaskedFill(false_mask, 1.0f), true, true);
    std::cout << "PASS: EqualsScalarForward and ApplyMask scalar storage BOOL" << std::endl;
}

void CheckSplitMixedGradients(Device device) {
    const std::vector<int64_t> small{2, 2}, wide{2, 4};
    const std::array<float, 4> x_values{1, -2, 3, 1}, v_values{2, -1, 1, 3}, ones{1, 1, 1, 1};
    const std::array<float, 8> w_values{1, 2, 3, 4, -2, 1, 0, 2};
    const auto make_leaves = [&](Device where) {
        return std::array{
            std::make_shared<Tensor>(x_values.data(), small, kFp32, where)->RequiresGrad(),
            std::make_shared<Tensor>(w_values.data(), wide, kFp32, where)->RequiresGrad(),
            std::make_shared<Tensor>(v_values.data(), small, kFp32, where)->RequiresGrad(),
        };
    };
    for (const bool matmul_first : {false, true}) {
        const auto cpu = make_leaves(Device());
        const auto cpu_parts = cpu[0]->Matmul(cpu[1])->Split(2, 1);
        const auto cpu_result = matmul_first ? cpu_parts[0]->Matmul(cpu[2])->Add(cpu_parts[1])
                                             : cpu_parts[0]->Add(cpu_parts[1]->Matmul(cpu[2]));
        cpu_result->Backward(std::make_shared<Tensor>(ones.data(), small, kFp32));

        const auto npu = make_leaves(device);
        std::shared_ptr<infini_train::autograd::Function> split;
        const auto result = [&] {
            infini_train::AutocastGuard autocast(device.type(), kBf16);
            const auto parts = npu[0]->Matmul(npu[1])->Split(2, 1);
            split = parts[0]->grad_fn();
            return matmul_first ? parts[0]->Matmul(npu[2])->Add(parts[1]) : parts[0]->Add(parts[1]->Matmul(npu[2]));
        }();
        CHECK(result->Dtype() == kBf16);
        auto hook = split->RegisterBackwardPreHook([&](auto *, const auto &grads) {
            CHECK_EQ(grads.size(), 2);
            CHECK(grads[matmul_first ? 0 : 1]->Dtype() == kFp32);
            CHECK(grads[matmul_first ? 1 : 0]->Dtype() == kBf16);
        });
        result->Backward(MakeElementwiseTensor(device, kBf16, small, ones));
        hook->Remove();
        const auto *order = matmul_first ? "SplitBackward Matmul + identity" : "SplitBackward identity + Matmul";
        for (size_t i = 0; i < cpu.size(); ++i) {
            CheckElementwiseValues(order, npu[i]->grad(), device, kFp32, cpu[i]->Dims(),
                                   ReadElementwiseTensor(*cpu[i]->grad()), true);
        }
    }
}

void CheckPoolReclaim(Device device) {
    auto *runtime = infini_train::core::GetDeviceGuardImpl(device.type());
    using infini_train::core::ascend::ReclaimAscendMemoryPool;
    constexpr size_t bytes = 8 * 1024 * 1024;
    const std::vector<int64_t> shape{bytes / sizeof(float)};
    const auto live = MakeElementwiseTensor(device, kFp32, {1}, std::array{13.0f});
    ReclaimAscendMemoryPool(device);
    {
        auto cached = std::make_shared<Tensor>(shape, kFp32, device);
        cached->Fill(1.0f);
    }
    runtime->ResetMemPoolHighWatermarks(device);
    const auto reserved_before = runtime->GetMemPoolPeakMB(device).second;
    CHECK_GE(ReclaimAscendMemoryPool(device), bytes);
    runtime->ResetMemPoolHighWatermarks(device);
    const auto reserved_after = runtime->GetMemPoolPeakMB(device).second;
    CHECK_GE(reserved_before, reserved_after + 8);
    CheckElementwiseValues("Reclaim preserves live allocations", live, device, kFp32, {1}, std::array{13.0f}, true);
    const auto next = std::make_shared<Tensor>(shape, kFp32, device);
    next->Fill(2.0f);
    auto tail = std::make_shared<Tensor>(*next, bytes - sizeof(float), std::vector<int64_t>{1});
    CheckElementwiseValues("Allocation after pool reclaim", tail, device, kFp32, {1}, std::array{2.0f}, true);
    std::cout << "PASS: Ascend reserved MiB reduced from " << reserved_before << " to " << reserved_after << std::endl;
}

void CheckGradientAccumulationAndSgd(infini_train::Device device) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;

    const std::vector<int64_t> shape{2, 2};
    const std::array<float, 4> initial{1, -2, 3, 4};
    const std::array<float, 4> first{2, -1, 3, -4};
    const std::array<float, 4> second{-4, 2, 5, -3};
    const auto make = [&](const auto &values) {
        return std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32, device);
    };
    auto param = make(initial)->RequiresGrad();
    (param * 2.0f)->Backward(make(first));
    (param * -0.5f)->Backward(make(second));
    CHECK(param->grad() && param->grad()->Dims() == shape && param->grad()->Dtype() == DataType::kFLOAT32);
    const auto before_step = param->grad()->To(Device());
    const auto *gradient = static_cast<const float *>(before_step.DataPtr());
    std::array<float, 4> expected_grad;
    for (size_t i = 0; i < expected_grad.size(); ++i) {
        expected_grad[i] = 2.0f * first[i] - 0.5f * second[i];
        CHECK_EQ(gradient[i], expected_grad[i]);
    }
    std::cout << "PASS: two backward passes accumulate exactly into the same leaf gradient" << std::endl;

    constexpr float rate = 0.25f;
    infini_train::optimizers::SGD sgd(std::vector<std::shared_ptr<Tensor>>{param}, rate);
    const auto *grad_storage = param->grad()->DataPtr();
    sgd.Step();
    CHECK_EQ(param->grad()->DataPtr(), grad_storage);
    const auto host_param = param->Detach()->To(Device());
    const auto host_grad = param->grad()->To(Device());
    const auto *updated = static_cast<const float *>(host_param.DataPtr());
    const auto *unchanged_gradient = static_cast<const float *>(host_grad.DataPtr());
    for (size_t i = 0; i < initial.size(); ++i) {
        CHECK_EQ(updated[i], initial[i] - rate * expected_grad[i]);
        CHECK_EQ(unchanged_gradient[i], expected_grad[i]);
    }
    std::cout << "PASS: SGD subtracts learning rate times accumulated gradient in place" << std::endl;
}

void CheckAdamUpdate(infini_train::Device device) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;
    using infini_train::optimizers::Adam;

    const std::vector<int64_t> shape{2, 2};
    const std::array<float, 4> initial{1, -2, 3, 4};
    const std::array<std::array<float, 4>, 2> gradients{{{2, -1, 0.5f, -4}, {-3, 0.75f, 1.25f, -0.5f}}};
    const auto make = [&](const auto &values, Device target) {
        return std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32, target);
    };
    const auto check = [&](Tensor &actual, const Tensor &expected) {
        CHECK(actual.Dims() == shape && actual.Dtype() == DataType::kFLOAT32 && actual.GetDevice() == device);
        const auto host = actual.Detach()->To(Device());
        const auto *data = static_cast<const float *>(host.DataPtr());
        const auto *want = static_cast<const float *>(expected.DataPtr());
        for (size_t i = 0; i < initial.size(); ++i) {
            CHECK_LE(std::abs(data[i] - want[i]), 2e-6f)
                << "Adam element " << i << " actual " << data[i] << " expected " << want[i];
        }
    };
    auto host_param = make(initial, Device());
    auto dev_param = make(initial, device);
    constexpr float rate = 0.125f, beta1 = 0.75f, beta2 = 0.875f, eps = 0.04f;
    Adam cpu(std::vector<std::shared_ptr<Tensor>>{host_param}, rate, beta1, beta2, eps);
    Adam ascend(std::vector<std::shared_ptr<Tensor>>{dev_param}, rate, beta1, beta2, eps);
    for (const auto &gradient : gradients) {
        host_param->set_grad(make(gradient, Device()));
        dev_param->set_grad(make(gradient, device));
        cpu.Step();
        ascend.Step();
        check(*dev_param, *host_param);
        const auto host_state = cpu.StateDict();
        const auto dev_state = ascend.StateDict();
        check(*dev_state.at("adam.m.0"), *host_state.at("adam.m.0"));
        check(*dev_state.at("adam.v.0"), *host_state.at("adam.v.0"));
    }
    std::cout << "PASS: two fused Adam steps match CPU parameters and both moments" << std::endl;
}

void CheckCrossEntropy(infini_train::Device device) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;
    using infini_train::nn::Linear;

    const std::vector<int64_t> shape{2, 2, 3};
    const std::array<float, 12> values{224, 222, 220, 2, -1, 0, -220, -222, -224, 1, 4, -3};
    const std::array<int64_t, 4> ids{2, 0, 1, 1};
    constexpr float upstream = 1.25f;
    const std::vector<int64_t> scalar_shape;
    const auto make_seed = [&](Device target, DataType dtype) {
        auto fp32 = std::make_shared<Tensor>(&upstream, scalar_shape, DataType::kFLOAT32, target);
        return dtype == DataType::kFLOAT32 ? fp32 : std::make_shared<Tensor>(fp32->To(dtype));
    };
    const auto make_labels = [&](DataType dtype) {
        auto labels = std::make_shared<Tensor>(std::vector<int64_t>{2, 2}, dtype, Device());
        if (dtype == DataType::kINT64) {
            std::copy(ids.begin(), ids.end(), static_cast<int64_t *>(labels->DataPtr()));
        } else {
            std::copy(ids.begin(), ids.end(), static_cast<uint8_t *>(labels->DataPtr()));
        }
        return labels;
    };
    const auto check = [device](Tensor &actual, const Tensor &expected, DataType dtype, float tolerance) {
        CHECK(actual.Dims() == expected.Dims() && actual.Dtype() == dtype && actual.GetDevice() == device);
        const auto host = actual.To(DataType::kFLOAT32).To(Device());
        const auto *data = static_cast<const float *>(host.DataPtr());
        const auto *want = static_cast<const float *>(expected.DataPtr());
        for (size_t i = 0; i < actual.NumElements(); ++i) {
            CHECK_LE(std::abs(data[i] - want[i]), tolerance) << "CrossEntropy element " << i;
        }
    };

    infini_train::nn::CrossEntropyLoss loss_fn;
    for (const auto label_dtype : {DataType::kINT64, DataType::kUINT8}) {
        const auto dtype = label_dtype == DataType::kINT64 ? DataType::kFLOAT32 : DataType::kBFLOAT16;
        const auto tolerance = dtype == DataType::kFLOAT32 ? 2e-6f : 8e-3f;
        const auto host_labels = make_labels(label_dtype);
        auto labels = std::make_shared<Tensor>(host_labels->To(device));
        auto host_logits = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32, Device())->RequiresGrad();
        auto expected = loss_fn({host_logits, host_labels}).at(0);
        expected->Backward(make_seed(Device(), DataType::kFLOAT32));

        auto logits = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32, device);
        if (dtype == DataType::kBFLOAT16) {
            logits = std::make_shared<Tensor>(logits->To(dtype));
        }
        logits->RequiresGrad();
        auto loss = loss_fn({logits, labels}).at(0);
        check(*loss, *expected, dtype, tolerance);
        loss->Backward(make_seed(device, dtype));
        CHECK(logits->grad());
        check(*logits->grad(), *host_logits->grad(), dtype, tolerance);
    }
    std::cout << "PASS: indexed CrossEntropy loss and logits gradient match CPU for INT64 and UINT8 labels"
              << std::endl;

    const std::array<float, 9> weights{0.5f, 0, 0, 0, 0.5f, 0, 0, 0, 0.5f};
    const Tensor host_weight(weights.data(), {3, 3}, DataType::kFLOAT32, Device());
    auto host_labels = make_labels(DataType::kINT64);
    auto dev_labels = std::make_shared<Tensor>(host_labels->To(device));
    Linear host_linear(3, 3, false, Device());
    Linear device_linear(3, 3, false, device);
    host_linear.parameter(Linear::kParamWeightName)->CopyFrom(host_weight);
    device_linear.parameter(Linear::kParamWeightName)->CopyFrom(host_weight);
    auto host_input = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32, Device())->RequiresGrad();
    auto dev_input = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32, device)->RequiresGrad();
    auto expected = loss_fn({host_linear({host_input}).at(0), host_labels}).at(0);
    auto loss = loss_fn({device_linear({dev_input}).at(0), dev_labels}).at(0);
    expected->Backward();
    loss->Backward();
    check(*loss, *expected, DataType::kFLOAT32, 2e-6f);
    check(*dev_input->grad(), *host_input->grad(), DataType::kFLOAT32, 2e-6f);
    check(*device_linear.parameter(Linear::kParamWeightName)->grad(),
          *host_linear.parameter(Linear::kParamWeightName)->grad(), DataType::kFLOAT32, 3e-5f);
    std::cout << "PASS: Linear and CrossEntropy match CPU loss, input gradient and weight gradient" << std::endl;
}

void CheckNewGelu(infini_train::Device device) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;

    const std::vector<int64_t> shape{2, 3};
    const std::array<float, 6> values{-3.0f, -1.25f, -0.25f, 0.0f, 0.5f, 2.5f};
    const std::array<float, 6> seed{1.0f, -2.0f, 0.5f, 4.0f, -1.5f, 2.0f};
    const auto make_tensor = [&](const auto &data, DataType dtype, Device target) {
        auto fp32 = std::make_shared<Tensor>(data.data(), shape, DataType::kFLOAT32, target);
        return dtype == DataType::kFLOAT32 ? fp32 : std::make_shared<Tensor>(fp32->To(dtype));
    };
    infini_train::nn::NewGELU gelu;
    auto cpu_input = make_tensor(values, DataType::kFLOAT32, Device())->RequiresGrad();
    auto reference = gelu({cpu_input}).at(0);
    reference->Backward(make_tensor(seed, DataType::kFLOAT32, Device()));

    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        const bool bf16 = dtype == DataType::kBFLOAT16;
        const auto check = [&](Tensor &actual, const Tensor &expected, float tolerance) {
            CHECK(actual.Dims() == shape && actual.Dtype() == dtype && actual.GetDevice() == device);
            auto host = actual.To(DataType::kFLOAT32).To(Device());
            const auto *readback = static_cast<const float *>(host.DataPtr());
            const auto *want = static_cast<const float *>(expected.DataPtr());
            for (size_t i = 0; i < values.size(); ++i) {
                CHECK_LE(std::abs(readback[i] - want[i]), tolerance) << "NewGELU element " << i;
            }
        };
        auto input = make_tensor(values, dtype, device)->RequiresGrad();
        auto output = gelu({input}).at(0);
        check(*output, *reference, bf16 ? 8e-3f : 2e-6f);
        output->Backward(make_tensor(seed, dtype, device));
        CHECK(input->grad() != nullptr);
        check(*input->grad(), *cpu_input->grad(), bf16 ? 2e-2f : 2e-6f);
        std::cout << "PASS: " << (bf16 ? "BF16" : "FP32") << " NewGELU module forward and backward match CPU"
                  << std::endl;
    }
}

void CheckAttentionSoftmax(infini_train::Device device) {
    using infini_train::BF16;
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Dispatcher;
    using infini_train::Tensor;
    using infini_train::nn::function::Softmax;

    const std::vector<int64_t> shape{1, 2, 2, 3};
    const std::array<float, 12> scores{224, 222, 220, 2, 2, 2, -222, -224, -220, -4, 2, 3};
    const std::array<float, 12> seed{1.00390625f, -4, 2, 2, -3, 1, 5, 3, 2, 0, -1, 4};
    constexpr float scale = 0.5015f;
    auto fp32_seed = std::make_shared<Tensor>(seed.data(), shape, DataType::kFLOAT32, device);
    const auto check_values = [&](Tensor &actual, const auto &expected, DataType dtype, float tol) {
        CHECK(actual.Dims() == shape && actual.Dtype() == dtype && actual.GetDevice() == device);
        auto readback = actual.To(DataType::kFLOAT32).To(Device());
        const auto *values = static_cast<const float *>(readback.DataPtr());
        for (size_t i = 0; i < expected.size(); ++i) {
            CHECK_LE(std::abs(values[i] - expected[i]), tol) << "Attention element " << i;
        }
    };

    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        const bool bf16 = dtype == DataType::kBFLOAT16;
        const auto round = [bf16](float value) { return bf16 ? static_cast<float>(BF16(value)) : value; };
        auto input = std::make_shared<Tensor>(scores.data(), shape, DataType::kFLOAT32, device);
        auto dy = fp32_seed;
        if (bf16) {
            input = std::make_shared<Tensor>(input->To(dtype));
            dy = std::make_shared<Tensor>(dy->To(dtype));
        }
        input->RequiresGrad();
        auto scaled = input * scale;
        std::array<float, 12> expected_scaled;
        for (size_t i = 0; i < scores.size(); ++i) {
            expected_scaled[i] = round(round(scores[i]) * round(scale));
        }
        check_values(*scaled, expected_scaled, dtype, 0.0f);

        auto probabilities = Softmax(scaled, -1);
        CHECK(probabilities->Dims() == shape && probabilities->Dtype() == dtype && probabilities->GetDevice() == device);
        auto host = probabilities->To(DataType::kFLOAT32).To(Device());
        const auto *p = static_cast<const float *>(host.DataPtr());
        std::array<float, 12> expected_grad, expected_mixed_grad;
        for (size_t row = 0; row < scores.size(); row += 3) {
            // The first row would overflow a naive FP32 exponential after scaling.
            const double max_score = std::max({expected_scaled[row], expected_scaled[row + 1], expected_scaled[row + 2]});
            double exp_sum = 0.0, prob_sum = 0.0, dot = 0.0, mixed_dot = 0.0;
            std::array<double, 3> exps;
            for (size_t col = 0; col < exps.size(); ++col) {
                const size_t i = row + col;
                exps[col] = std::exp(expected_scaled[i] - max_score);
                exp_sum += exps[col];
                prob_sum += p[i];
                dot += static_cast<double>(p[i]) * round(seed[i]);
                mixed_dot += static_cast<double>(p[i]) * seed[i];
            }
            CHECK_LE(std::abs(prob_sum - 1.0), bf16 ? 4e-3 : 1e-6);
            for (size_t col = 0; col < exps.size(); ++col) {
                const size_t i = row + col;
                CHECK_LE(std::abs(p[i] - exps[col] / exp_sum), bf16 ? 2e-3 : 1e-6) << "Softmax element " << i;
                const float dx = static_cast<float>(p[i] * (round(seed[i]) - dot));
                expected_grad[i] = round(round(dx) * round(scale));
                expected_mixed_grad[i] = static_cast<float>(p[i] * (seed[i] - mixed_dot));
            }
        }

        probabilities->Backward(dy);
        CHECK(input->grad() != nullptr);
        check_values(*input->grad(), expected_grad, dtype, bf16 ? 8e-3f : 1e-6f);
        std::cout << "PASS: " << (bf16 ? "BF16" : "FP32")
                  << " attention score scaling and last-axis Softmax match reference values, row sums and gradients"
                  << std::endl;

        if (bf16) {
            auto mixed_grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {device.type(), "SoftmaxBackward"}, fp32_seed, probabilities, int64_t{-1});
            check_values(*mixed_grad, expected_mixed_grad, DataType::kFLOAT32, 1e-6f);
            auto scaled_grad = Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {device.type(), "MulScalarBackward"}, mixed_grad, scale);
            for (auto &value : expected_mixed_grad) {
                value *= scale;
            }
            check_values(*scaled_grad, expected_mixed_grad, DataType::kFLOAT32, 1e-6f);
            std::cout << "PASS: BF16 Softmax probabilities preserve FP32 upstream gradients through scaling"
                      << std::endl;
        }
    }

    const std::vector<int64_t> empty_shape{1, 2, 3, 0};
    auto empty_input = std::make_shared<Tensor>(empty_shape, DataType::kFLOAT32, device)->RequiresGrad();
    auto empty_output = Softmax(empty_input * scale, -1);
    CHECK(empty_output->Dims() == empty_shape && empty_output->NumElements() == 0);
    empty_output->Backward(std::make_shared<Tensor>(empty_shape, DataType::kFLOAT32, device));
    CHECK(empty_input->grad() && empty_input->grad()->Dims() == empty_shape && empty_input->grad()->NumElements() == 0);
    std::cout << "PASS: attention score scaling and Softmax handle an empty last axis" << std::endl;
}

void CheckSlice(infini_train::Device device) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;

    const auto make_tensor = [&](std::span<const float> values, const std::vector<int64_t> &shape, DataType dtype) {
        Tensor host(values.data(), shape, DataType::kFLOAT32);
        auto tensor = std::make_shared<Tensor>(host.To(device));
        return dtype == DataType::kFLOAT32 ? tensor : std::make_shared<Tensor>(tensor->To(dtype));
    };
    const auto check_values = [](Tensor &tensor, std::span<const float> expected) {
        CHECK_EQ(tensor.NumElements(), expected.size());
        const auto host = tensor.To(DataType::kFLOAT32).To(Device());
        const auto *actual = static_cast<const float *>(host.DataPtr());
        for (size_t i = 0; i < expected.size(); ++i) {
            CHECK_EQ(actual[i], expected[i]) << "Slice value at flat index " << i;
        }
    };

    const std::vector<int64_t> qkv_shape{2, 2, 6};
    const std::vector<int64_t> head_shape{2, 2, 2};
    std::array<float, 24> qkv_values{};
    for (size_t i = 0; i < qkv_values.size(); ++i) { qkv_values[i] = i + 1; }
    const std::array<float, 8> seed{1, 2, 3, 5, 7, 11, 13, 17};
    for (auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        auto input = make_tensor(qkv_values, qkv_shape, DataType::kFLOAT32)->RequiresGrad();
        std::shared_ptr<Tensor> qkv;
        if (dtype == DataType::kBFLOAT16) {
            // Keep the leaf in FP32 and produce a BF16 QKV activation through autocast.
            std::array<float, 72> projection_values{};
            for (size_t i = 0; i < 6; ++i) {
                projection_values[i * 7] = 1;
                projection_values[36 + i * 7] = 1;
            }
            auto projection = make_tensor(projection_values, {2, 6, 6}, DataType::kFLOAT32);
            infini_train::AutocastGuard autocast(device.type());
            qkv = input->Matmul(projection);
        } else {
            qkv = input->View(qkv_shape);
        }
        const auto q = qkv->Slice(2, 0, 2);
        const auto k = qkv->Slice(2, 2, 4);
        const auto v = qkv->Slice(2, 4, 6);
        for (const auto &part : {q, k, v}) { CHECK(part->Dims() == head_shape && part->Dtype() == dtype); }
        check_values(*q, std::array<float, 8>{1, 2, 7, 8, 13, 14, 19, 20});
        check_values(*k, std::array<float, 8>{3, 4, 9, 10, 15, 16, 21, 22});
        check_values(*v, std::array<float, 8>{5, 6, 11, 12, 17, 18, 23, 24});

        auto combined = q + k * 2.0f + v * 3.0f;
        // Matmul produces FP32 intermediate gradients even when the root and seed are BF16.
        auto identity = make_tensor(std::array<float, 8>{1, 0, 0, 1, 1, 0, 0, 1}, head_shape, dtype);
        combined->Matmul(identity)->Backward(make_tensor(seed, head_shape, dtype));
        CHECK(input->grad() && input->grad()->Dims() == qkv_shape);
        CHECK(input->grad()->Dtype() == DataType::kFLOAT32);
        check_values(*input->grad(), std::array<float, 24>{1, 2,  2,  4,  3,  6,  3,  5,  6,  10, 9,  15,
                                                           7, 11, 14, 22, 21, 33, 13, 17, 26, 34, 39, 51});
    }
    std::cout << "PASS: FP32 and BF16 QKV slices merge three FP32 gradients into the original shape" << std::endl;

    const std::vector<int64_t> mask_shape{1, 1, 4, 5};
    const std::vector<int64_t> cropped_shape{1, 1, 2, 3};
    std::array<float, 20> mask_values{};
    for (size_t i = 0; i < mask_values.size(); ++i) { mask_values[i] = i + 1; }
    for (auto dtype : {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
        auto mask = make_tensor(mask_values, mask_shape, dtype)->RequiresGrad();
        auto crop = mask->Slice({0, 0, 1, 0}, {1, 1, 4, 5}, {1, 1, 2, 2});
        CHECK(crop->Dims() == cropped_shape && crop->Dtype() == dtype);
        check_values(*crop, std::array<float, 6>{6, 8, 10, 16, 18, 20});
        constexpr std::array<float, 6> cropped_seed{2, 3, 5, 7, 11, 13};
        crop->Backward(make_tensor(cropped_seed, cropped_shape, dtype));
        CHECK(mask->grad() && mask->grad()->Dims() == mask_shape && mask->grad()->Dtype() == dtype);
        check_values(*mask->grad(),
                     std::array<float, 20>{0, 0, 0, 0, 0, 2, 0, 3, 0, 5, 0, 0, 0, 0, 0, 7, 0, 11, 0, 13});
    }
    std::cout << "PASS: FP32, FP16 and BF16 stepped mask slices scatter gradients and zero untouched entries"
              << std::endl;

    auto mask = make_tensor(mask_values, mask_shape, DataType::kFLOAT32)->RequiresGrad();
    auto empty = mask->Slice(2, 4, 4);
    const std::vector<int64_t> empty_shape{1, 1, 0, 5};
    CHECK(empty->Dims() == empty_shape && empty->NumElements() == 0);
    empty->Backward(std::make_shared<Tensor>(empty_shape, DataType::kFLOAT32, device));
    CHECK(mask->grad() && mask->grad()->Dims() == mask_shape);
    check_values(*mask->grad(), std::array<float, 20>{});
    auto empty_input = std::make_shared<Tensor>(empty_shape, DataType::kFLOAT32, device)->RequiresGrad();
    auto empty_output = empty_input->Slice(3, 1, 5, 2);
    const std::vector<int64_t> stepped_empty_shape{1, 1, 0, 2};
    CHECK(empty_output->Dims() == stepped_empty_shape && empty_output->NumElements() == 0);
    empty_output->Backward(std::make_shared<Tensor>(stepped_empty_shape, DataType::kFLOAT32, device));
    CHECK(empty_input->grad() && empty_input->grad()->Dims() == empty_shape);
    std::cout << "PASS: empty slices return the right shape and zero input gradients" << std::endl;
}

void CheckTranspose(infini_train::Device device) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;

    const auto make_tensor = [device](std::span<const float> values, const std::vector<int64_t> &shape, DataType dtype) {
        auto fp32 = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32, device);
        return dtype == DataType::kFLOAT32 ? fp32 : std::make_shared<Tensor>(fp32->To(dtype));
    };
    const auto check_values = [device](Tensor &tensor, const std::vector<int64_t> &shape, DataType dtype,
                                       std::span<const float> expected) {
        CHECK(tensor.Dims() == shape && tensor.Dtype() == dtype && tensor.GetDevice() == device);
        CHECK_EQ(tensor.NumElements(), expected.size());
        const auto host = tensor.To(DataType::kFLOAT32).To(Device());
        const auto *actual = static_cast<const float *>(host.DataPtr());
        for (size_t i = 0; i < expected.size(); ++i) {
            CHECK_EQ(actual[i], expected[i]) << "Transpose value at flat index " << i;
        }
    };

    const std::vector<int64_t> input_shape{2, 3, 2, 2};
    const std::vector<int64_t> head_shape{2, 2, 3, 2};
    const std::vector<int64_t> key_shape{2, 2, 2, 3};
    const std::vector<int64_t> merged_shape{2, 3, 4};
    const std::array<float, 24> values{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                       13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
    const std::array<float, 24> expected_heads{1, 2, 5, 6, 9, 10, 3, 4, 7, 8, 11, 12,
                                               13, 14, 17, 18, 21, 22, 15, 16, 19, 20, 23, 24};
    const std::array<float, 24> expected_keys{1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12,
                                              13, 17, 21, 14, 18, 22, 15, 19, 23, 16, 20, 24};
    const std::array<float, 24> expected_grad{1, 4, 7, 10, 2, 5, 8, 11, 3, 6, 9, 12,
                                              13, 16, 19, 22, 14, 17, 20, 23, 15, 18, 21, 24};
    for (const auto dtype : {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
        auto input = make_tensor(values, input_shape, dtype)->RequiresGrad();
        auto heads = input->Transpose(1, 2);
        check_values(*heads, head_shape, dtype, expected_heads);
        auto keys = heads->Transpose(-2, -1);
        check_values(*keys, key_shape, dtype, expected_keys);
        keys->Backward(make_tensor(values, key_shape, dtype));
        CHECK(input->grad() != nullptr);
        check_values(*input->grad(), input_shape, dtype, expected_grad);

        auto head_input = heads->Detach()->RequiresGrad();
        auto merged = head_input->Transpose(1, 2)->Contiguous()->View(merged_shape);
        check_values(*merged, merged_shape, dtype, values);
        merged->Backward(make_tensor(values, merged_shape, dtype));
        CHECK(head_input->grad() != nullptr);
        check_values(*head_input->grad(), head_shape, dtype, expected_heads);
    }
    std::cout << "PASS: FP32, FP16 and BF16 attention transposes and contiguous head merge preserve values and gradients"
              << std::endl;

    {
        constexpr float a = 1.0f + 1.0f / 128.0f;
        const std::vector<int64_t> matrix_shape{2, 3};
        const std::vector<int64_t> transposed_shape{3, 2};
        auto input = make_tensor(std::array<float, 6>{1, 2, 3, 4, 5, 6}, matrix_shape, DataType::kFLOAT32)
                         ->RequiresGrad();
        auto identity = make_tensor(std::array<float, 9>{1, 0, 0, 0, 1, 0, 0, 0, 1}, {3, 3}, DataType::kFLOAT32);
        auto scale = make_tensor(std::array<float, 4>{a, 0, 0, a}, {2, 2}, DataType::kFLOAT32);
        infini_train::AutocastGuard autocast(device.type(), DataType::kBFLOAT16);
        auto transposed = input->Matmul(identity)->Transpose(-2, -1);
        CHECK(transposed->Dtype() == DataType::kBFLOAT16);
        auto output = transposed->Matmul(scale);
        autocast.Disable();

        std::shared_ptr<Tensor> transpose_grad;
        auto hook = transposed->grad_fn()->RegisterBackwardPostHook(
            [&](auto *, const auto &grad_inputs, const auto &) { transpose_grad = grad_inputs.at(0); });
        // Inspect before the upstream Matmul casts the gradient for its own computation.
        const std::array<float, 6> seed{a, 2, 3, 4, 5, 6};
        output->Backward(make_tensor(seed, transposed_shape, DataType::kBFLOAT16));
        CHECK(transpose_grad && input->grad());
        check_values(*transpose_grad, matrix_shape, DataType::kFLOAT32,
                     std::array<float, 6>{a * a, 3 * a, 5 * a, 2 * a, 4 * a, 6 * a});
        hook->Remove();
    }
    std::cout << "PASS: BF16 Transpose preserves an unrounded FP32 Matmul gradient" << std::endl;

    auto identity_input = make_tensor(values, input_shape, DataType::kFLOAT32)->RequiresGrad();
    auto identity = identity_input->Transpose(1, -3);
    CHECK_NE(identity->DataPtr(), identity_input->DataPtr());
    check_values(*identity, input_shape, DataType::kFLOAT32, values);
    identity->Backward(make_tensor(values, input_shape, DataType::kFLOAT32));
    CHECK(identity_input->grad() != nullptr);
    check_values(*identity_input->grad(), input_shape, DataType::kFLOAT32, values);

    const std::vector<int64_t> empty_shape{2, 0, 3, 2};
    const std::vector<int64_t> empty_output_shape{2, 3, 0, 2};
    auto empty = std::make_shared<Tensor>(empty_shape, DataType::kFLOAT32, device)->RequiresGrad();
    auto empty_output = empty->Transpose(1, 2);
    check_values(*empty_output, empty_output_shape, DataType::kFLOAT32, {});
    empty_output->Backward(std::make_shared<Tensor>(empty_output_shape, DataType::kFLOAT32, device));
    CHECK(empty->grad() != nullptr);
    check_values(*empty->grad(), empty_shape, DataType::kFLOAT32, {});
    std::cout << "PASS: Transpose handles equal axes and empty tensors in forward and backward" << std::endl;
}

void CheckCausalMask(infini_train::Device device) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;
    using infini_train::nn::function::Ones;
    using infini_train::nn::function::Softmax;
    using infini_train::nn::function::Tril;

    const auto make_tensor = [device](std::span<const float> values, const std::vector<int64_t> &shape, DataType dtype) {
        auto fp32 = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32, device);
        return dtype == DataType::kFLOAT32 ? fp32 : std::make_shared<Tensor>(fp32->To(dtype));
    };
    const auto check_values = [device](Tensor &tensor, const std::vector<int64_t> &shape, DataType dtype,
                                       std::span<const float> expected) {
        CHECK(tensor.Dims() == shape && tensor.Dtype() == dtype && tensor.GetDevice() == device);
        CHECK_EQ(tensor.NumElements(), expected.size());
        const auto host = tensor.To(DataType::kFLOAT32).To(Device());
        const auto *actual = static_cast<const float *>(host.DataPtr());
        for (size_t i = 0; i < expected.size(); ++i) {
            CHECK_EQ(actual[i], expected[i]) << "Mask element " << i;
        }
    };

    // Follow GPT-2's CPU buffer construction and device-side crop and compare.
    auto host_triangular = Tril(Ones({4, 4}))->View({1, 1, 4, 4});
    auto triangular = std::make_shared<Tensor>(host_triangular->To(device));
    auto causal_mask = triangular->Slice({0, 0, 0, 0}, {1, 1, 3, 3}, {1, 1, 1, 1}) == 0.0f;
    check_values(*causal_mask, {1, 1, 3, 3}, DataType::kFLOAT32, std::array<float, 9>{0, 1, 1, 0, 0, 1, 0, 0, 0});
    const std::vector<int64_t> score_shape{2, 2, 3, 3};
    std::array<float, 36> scores{}, seed{};
    for (size_t i = 0; i < scores.size(); ++i) {
        scores[i] = static_cast<float>(i % 13) * 0.25f - 1.0f;
        seed[i] = static_cast<float>(i % 7) - 3.0f;
    }
    constexpr float neg_inf = -std::numeric_limits<float>::infinity();
    auto masked_scores = scores;
    for (size_t i = 0; i < scores.size(); ++i) {
        if (i % 3 > (i / 3) % 3) {
            masked_scores[i] = neg_inf;
        }
    }
    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        const bool bf16 = dtype == DataType::kBFLOAT16;
        auto input = make_tensor(scores, score_shape, dtype)->RequiresGrad();
        auto masked = input->MaskedFill(causal_mask, neg_inf);
        CHECK_NE(masked->DataPtr(), input->DataPtr());
        check_values(*masked, score_shape, dtype, masked_scores);
        check_values(*input, score_shape, dtype, scores);
        auto probabilities = Softmax(masked, -1);
        auto host_probs = probabilities->To(DataType::kFLOAT32).To(Device());
        const auto *p = static_cast<const float *>(host_probs.DataPtr());
        probabilities->Backward(make_tensor(seed, score_shape, dtype));
        CHECK(input->grad() && input->grad()->Dims() == score_shape && input->grad()->Dtype() == dtype);
        auto host_grad = input->grad()->To(DataType::kFLOAT32).To(Device());
        const auto *dx = static_cast<const float *>(host_grad.DataPtr());
        for (size_t row = 0; row < scores.size() / 3; ++row) {
            const size_t query = row % 3;
            const size_t start = row * 3;
            double sum = 0.0, dot = 0.0, exp_sum = 0.0;
            for (size_t col = 0; col <= query; ++col) {
                exp_sum += std::exp(static_cast<double>(scores[start + col]));
            }
            for (size_t col = 0; col < 3; ++col) {
                const size_t i = start + col;
                sum += p[i];
                dot += static_cast<double>(p[i]) * seed[i];
                if (col > query) {
                    CHECK_EQ(p[i], 0.0f);
                    CHECK_EQ(dx[i], 0.0f);
                } else {
                    const auto want = std::exp(static_cast<double>(scores[i])) / exp_sum;
                    CHECK_LE(std::abs(p[i] - want), bf16 ? 2e-3 : 1e-6);
                }
            }
            CHECK_LE(std::abs(sum - 1.0), bf16 ? 4e-3 : 1e-6);
            for (size_t col = 0; col <= query; ++col) {
                const size_t i = start + col;
                CHECK_LE(std::abs(dx[i] - p[i] * (seed[i] - dot)), bf16 ? 8e-3 : 1e-6);
            }
        }
    }
    std::cout << "PASS: FP32 and BF16 causal masks broadcast across batches and heads before Softmax" << std::endl;

    const std::vector<int64_t> broadcast_shape{2, 3, 2};
    const std::array<float, 12> values{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    auto leading = make_tensor(std::array<float, 2>{1, 2}, {2, 1}, DataType::kFLOAT32);
    Tensor host_bool({1, 3, 1}, DataType::kBOOL, Device());
    const std::array<bool, 3> boolean_values{true, false, true};
    std::copy(boolean_values.begin(), boolean_values.end(), static_cast<bool *>(host_bool.DataPtr()));
    auto trailing = std::make_shared<Tensor>(host_bool.To(device));
    for (const auto &mask : {leading, trailing}) {
        const bool lead = mask.get() == leading.get();
        // Use nonzero upstream gradients at masked positions to exercise MaskBackward itself.
        auto input = make_tensor(values, broadcast_shape, DataType::kFLOAT16)->RequiresGrad();
        auto filled = input->MaskedFill(mask, -17.0f);
        auto expected_output = values;
        auto expected_grad = values;
        for (size_t i = 0; i < values.size(); ++i) {
            if (lead ? i < 6 : (i / 2) % 3 != 1) {
                expected_output[i] = -17.0f;
                expected_grad[i] = 0.0f;
            }
        }
        check_values(*filled, broadcast_shape, DataType::kFLOAT16, expected_output);
        filled->Backward(make_tensor(values, broadcast_shape, DataType::kFLOAT16));
        CHECK(input->grad() != nullptr);
        check_values(*input->grad(), broadcast_shape, DataType::kFLOAT16, expected_grad);
    }
    std::cout << "PASS: numeric leading masks and boolean singleton masks zero only selected FP16 gradients"
              << std::endl;

    const std::vector<int64_t> empty_shape{0, 3, 2};
    auto empty = std::make_shared<Tensor>(empty_shape, DataType::kFLOAT32, device)->RequiresGrad();
    auto empty_mask = std::make_shared<Tensor>(std::vector<int64_t>{0, 3, 1}, DataType::kFLOAT32, device) == 0.0f;
    auto empty_output = empty->MaskedFill(empty_mask, neg_inf);
    check_values(*empty_output, empty_shape, DataType::kFLOAT32, {});
    empty_output->Backward(std::make_shared<Tensor>(empty_shape, DataType::kFLOAT32, device));
    CHECK(empty->grad() != nullptr);
    check_values(*empty->grad(), empty_shape, DataType::kFLOAT32, {});
    std::cout << "PASS: scalar comparison and MaskedFill preserve empty shapes" << std::endl;
}

void CheckCausalSelfAttention(infini_train::Device device) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;
    using infini_train::nn::CausalSelfAttention;

    const infini_train::nn::TransformerConfig config{
        .block_size = 5,
        .n_head = 2,
        .n_kv_head = 2,
        .n_embd = 4,
        .position_embedding_type = infini_train::nn::PositionEmbeddingType::kLearnedAbsolute,
        .add_bias_linear = true,
    };
    const std::vector<int64_t> shape{2, 3, 4};
    const std::vector<int64_t> projection_shape{2, 3, 12};
    const std::array<float, 24> values{-0.5f, 0.25f, 0.75f, -0.125f, 0.5f, -0.75f, 0.125f, -0.25f,
                                       0.25f, 0.5f, -0.375f, 0.875f, 0.75f, -0.25f, -0.5f, 0.375f,
                                       -0.125f, 0.625f, -0.875f, 0.25f, 0.875f, -0.5f, 0.25f, 0.5f};
    const std::array<float, 24> seed{0.5f, 1.0f, -0.25f, 0.125f, -0.75f, 0.375f, 0.625f, -1.0f,
                                     0.25f, -0.5f, 0.75f, -0.125f, 0.75f, -0.875f, 0.25f, 0.5f,
                                     -0.125f, 0.5f, 0.875f, -0.375f, 0.125f, 0.625f, -0.25f, 0.875f};
    const auto make_tensor = [&](const auto &data, Device target) {
        return std::make_shared<Tensor>(data.data(), shape, DataType::kFLOAT32, target);
    };

    auto reference = std::make_shared<CausalSelfAttention>(config);
    const auto ref_params = reference->NamedParameters();
    CHECK_EQ(ref_params.size(), 4u);
    for (size_t p = 0; p < ref_params.size(); ++p) {
        const auto &param = ref_params[p].second;
        std::vector<float> fixed(param->NumElements());
        for (size_t i = 0; i < fixed.size(); ++i) {
            fixed[i] = (static_cast<int>((i * 5 + p * 3) % 17) - 8) / 16.0f;
        }
        param->CopyFrom(Tensor(fixed.data(), param->Dims(), DataType::kFLOAT32, Device()));
    }
    auto ref_input = make_tensor(values, Device())->RequiresGrad();
    auto ref_output = (*reference)({ref_input}).at(0);
    ref_output->Backward(make_tensor(seed, Device()));
    const auto state = reference->StateDict();

    const auto check_close = [device](Tensor &actual, const Tensor &expected, float tolerance,
                                      const std::string &name) {
        CHECK(actual.Dims() == expected.Dims() && actual.Dtype() == DataType::kFLOAT32 && actual.GetDevice() == device)
            << name;
        const auto host = actual.Detach()->To(Device());
        const auto *data = static_cast<const float *>(host.DataPtr());
        const auto *want = static_cast<const float *>(expected.DataPtr());
        float max_error = 0.0f;
        for (size_t i = 0; i < actual.NumElements(); ++i) {
            const float error = std::abs(data[i] - want[i]);
            CHECK_LE(error, tolerance) << name << " element " << i << " actual " << data[i] << " expected " << want[i];
            max_error = std::max(max_error, error);
        }
        return max_error;
    };

    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        const bool bf16 = dtype == DataType::kBFLOAT16;
        const float tolerance = bf16 ? 6e-3f : 2e-6f;
        auto attention = std::make_shared<CausalSelfAttention>(config);
        attention->To(device);
        attention->LoadStateDict(state);
        auto input = make_tensor(values, device)->RequiresGrad();
        bool saw_qkv = false;
        auto hook = attention->mutable_module(CausalSelfAttention::kCAttnLayerName)->RegisterForwardPostHook(
            [&](auto *, const auto &, const auto &outputs) {
                CHECK_EQ(outputs.size(), 1u);
                CHECK(outputs[0]->Dims() == projection_shape && outputs[0]->Dtype() == dtype);
                saw_qkv = true;
            });

        infini_train::AutocastGuard autocast({.enabled = bf16, .device_type = device.type(), .autocast_dtype = dtype});
        auto output = (*attention)({input}).at(0);
        autocast.Disable();
        CHECK(saw_qkv);
        hook->Remove();
        // RowParallelLinear adds its FP32 bias after the projected activation.
        const float output_error = check_close(*output, *ref_output, tolerance, "CausalSelfAttention output");
        output->Backward(make_tensor(seed, device));
        CHECK(input->grad() && ref_input->grad());
        const float input_grad_error = check_close(*input->grad(), *ref_input->grad(), tolerance, "attention input grad");

        const auto params = attention->NamedParameters();
        CHECK_EQ(params.size(), ref_params.size());
        float param_grad_error = 0.0f;
        for (size_t p = 0; p < params.size(); ++p) {
            const auto &[name, param] = params[p];
            CHECK_EQ(name, ref_params[p].first);
            const auto ref_grad = ref_params[p].second->grad();
            CHECK(param->grad() && ref_grad) << name;
            param_grad_error = std::max(param_grad_error, check_close(*param->grad(), *ref_grad, tolerance, name));
        }
        std::cout << "PASS: " << (bf16 ? "BF16 autocast" : "FP32")
                  << " CausalSelfAttention matches CPU (max abs output " << output_error << ", input grad "
                  << input_grad_error << ", parameter grads " << param_grad_error << ")" << std::endl;
    }
}

void CheckDifferentiableBroadcast(Device::DeviceType type, const infini_train::nn::parallel::ProcessGroup *group) {
    const std::vector<Device> devices{Device(type, 0), Device(type, 1)};
    const std::array<std::vector<float>, 2> values{{{1, 3, -5, 7}, {2, -4, 6, -8, 10}}};
    for (const auto dtype : {kFp32, kBf16}) {
        for (size_t root = 0; root < devices.size(); ++root) {
            const auto source = devices[root];
            infini_train::core::DeviceGuard guard(source);
            std::vector<ElementwiseTensor> inputs;
            for (const auto &data : values) {
                const std::vector<int64_t> shape{static_cast<int64_t>(data.size())};
                inputs.push_back(MakeElementwiseTensor(source, dtype, shape, data)->RequiresGrad());
            }
            std::cout << "CHECK: differentiable Broadcast root " << root << " "
                      << infini_train::kDataTypeToDesc.at(dtype) << std::endl;
            const auto replicas = std::make_shared<infini_train::autograd::comm::Broadcast>(devices, group)->Apply(inputs);
            CHECK_EQ(replicas.size(), devices.size() * inputs.size());
            for (size_t rank = 0; rank < devices.size(); ++rank) {
                for (size_t i = 0; i < inputs.size(); ++i) {
                    const auto &replica = replicas[rank * inputs.size() + i];
                    CheckElementwiseValues("differentiable Broadcast forward", replica, devices[rank], dtype,
                                           inputs[i]->Dims(), values[i], true);
                    CHECK(replica->grad_fn());
                    const std::vector<float> ones(values[i].size(), 1.0f);
                    replica->Backward(MakeElementwiseTensor(devices[rank], dtype, inputs[i]->Dims(), ones));
                }
            }
            for (const auto &input : inputs) {
                const std::vector<float> twos(input->NumElements(), 2.0f);
                CheckElementwiseValues("Broadcast::Backward ReduceAddCoalesced", input->grad(), source, dtype,
                                       input->Dims(), twos, true);
            }
        }
    }
}

void CheckHcclCollectives(infini_train::Device::DeviceType type) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;
    using infini_train::core::DeviceGuard;
    using infini_train::nn::parallel::ProcessGroupFactory;
    using infini_train::nn::parallel::comm::ReduceOpType;

    auto *runtime = infini_train::core::GetDeviceGuardImpl(type);
    CHECK_EQ(runtime->DeviceCount(), 2) << "Set ASCEND_RT_VISIBLE_DEVICES to two idle physical NPUs";
    {
        const Device caller(type, 0);
        DeviceGuard guard(caller);
        auto output = std::make_shared<Tensor>(std::vector<int64_t>{4}, DataType::kFLOAT32, Device(type, 1));
        CHECK(runtime->GetDevice() == caller);
        // Dispatch directly because Tensor::Fill installs its own device guard.
        infini_train::Dispatcher::Instance().Call<void>({type, "Fill"}, output, infini_train::Scalar(3.5f));
        CHECK(runtime->GetDevice() == caller);
        const auto host = output->To(Device());
        const auto *data = static_cast<const float *>(host.DataPtr());
        for (size_t i = 0; i < output->NumElements(); ++i) { CHECK_EQ(data[i], 3.5f); }
        std::cout << "PASS: ACLNN Fill on device 1 restores the caller's device 0" << std::endl;
    }

    infini_train::nn::parallel::global::InitAllEnv(
        /*nthread_per_process=*/2, /*tensor_parallel_size=*/1, /*sequence_parallel_enabled=*/false,
        /*pipeline_parallel_size=*/1, /*virtual_pipeline_parallel=*/1, /*expert_parallel_size=*/1,
        /*expert_tensor_parallel_size=*/1);
    CHECK_EQ(infini_train::nn::parallel::global::GetWorldSize(), 2);
    const auto *group = ProcessGroupFactory::Instance(type)->GetDefaultProcessGroup();
    CHECK_EQ(group->GetGroupSize(), 2);
    std::cout << "PASS: HCCL initializes a two-device ProcessGroup in one process" << std::endl;

    const std::vector<int64_t> shape{4};
    const std::array<std::array<float, 4>, 2> values{{{1.0f, 2.0f, -3.0f, 4.0f}, {5.0f, -1.0f, 7.0f, -2.0f}}};
    const std::array<float, 8> gathered{1.0f, 2.0f, -3.0f, 4.0f, 5.0f, -1.0f, 7.0f, -2.0f};
    struct ReductionCase {
        ReduceOpType op;
        const char *name;
        std::array<float, 4> expected;
    };
    const std::array<ReductionCase, 3> reductions{{
        {ReduceOpType::kSum, "SUM", {6.0f, 1.0f, 4.0f, 2.0f}},
        {ReduceOpType::kMax, "MAX", {5.0f, 2.0f, 7.0f, 4.0f}},
        {ReduceOpType::kAvg, "AVG", {3.0f, 0.5f, 2.0f, 1.0f}},
    }};
    const ReductionCase minimum{ReduceOpType::kMin, "MIN", {1.0f, -1.0f, -3.0f, -2.0f}};
    // ProcessGroup::Broadcast is in-place. Use the CCL interface to pass distinct send and receive views.
    auto *ccl = infini_train::core::GetCclImpl(type);
    const int devices[]{0, 1};
    infini_train::core::CclComm *comms[2]{};
    ccl->CommInitAll(comms, 2, devices);
    using CommPtr = std::unique_ptr<infini_train::core::CclComm>;
    const CommPtr broadcast_comms[]{CommPtr(comms[0]), CommPtr(comms[1])};
    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        std::array<std::thread, 2> workers;
        for (size_t rank = 0; rank < workers.size(); ++rank) {
            workers[rank] = std::thread([&, rank]() {
                const Device device(type, rank);
                DeviceGuard guard(device);
                CHECK_EQ(group->GetGroupRank(device.Rank().GlobalRank()), rank);
                const auto make = [&](std::span<const float> data) {
                    auto tensor = std::make_shared<Tensor>(
                        data.data(), std::vector<int64_t>{static_cast<int64_t>(data.size())}, DataType::kFLOAT32, device);
                    return dtype == DataType::kFLOAT32 ? tensor : std::make_shared<Tensor>(tensor->To(dtype));
                };
                const auto check = [&](const std::shared_ptr<Tensor> &tensor, std::span<const float> expected,
                                       const char *operation) {
                    CHECK(tensor->Dtype() == dtype && tensor->NumElements() == expected.size());
                    const auto host = tensor->To(DataType::kFLOAT32).To(Device());
                    const auto *actual = static_cast<const float *>(host.DataPtr());
                    for (size_t i = 0; i < expected.size(); ++i) {
                        CHECK_EQ(actual[i], expected[i]) << "HCCL " << operation << " rank " << rank << " element " << i;
                    }
                };
                const auto wait = [](const std::shared_ptr<infini_train::nn::parallel::Work> &work) {
                    CHECK(work && work->WaitNonBlocking());
                };
                const auto finish = [](const std::shared_ptr<infini_train::nn::parallel::Work> &work) {
                    CHECK(work->WaitBlocking(std::chrono::seconds(10)) && work->IsSuccess());
                };
                const auto source = make(values[rank]);
                const auto tensor = std::make_shared<Tensor>(shape, dtype, device);
                for (const auto &[op, name, expected] : reductions) {
                    // The compute stream queues the copy before the communication stream consumes it.
                    tensor->CopyFrom(*source);
                    const auto work = group->AllReduce(tensor, op, /*async_op=*/true);
                    wait(work);
                    check(tensor, expected, name);
                    finish(work);
                }

                const auto *comm = broadcast_comms[rank].get();
                auto *stream = runtime->GetStream(device);
                ccl->Reduce(nullptr, nullptr, 0, dtype, ReduceOpType::kSum, 0, comm, stream);
                const std::array<float, 4> sentinel{-99, -99, -99, -99};
                const auto check_reduce = [&](int root, const ReductionCase &reduction, bool grouped) {
                    const auto output = make(sentinel);
                    if (grouped) {
                        infini_train::core::CclGroupGuard group_guard(type);
                        ccl->Reduce(source->DataPtr(), output->DataPtr(), source->NumElements(), dtype, reduction.op,
                                    root, comm, stream);
                    } else {
                        ccl->Reduce(source->DataPtr(), output->DataPtr(), source->NumElements(), dtype, reduction.op,
                                    root, comm, stream);
                    }
                    runtime->SynchronizeStream(stream);
                    check(output, static_cast<int>(rank) == root ? reduction.expected : sentinel, reduction.name);
                };
                for (const int root : {0, 1}) {
                    for (const auto &reduction : reductions) {
                        check_reduce(root, reduction, false);
                    }
                    check_reduce(root, minimum, false);
                }
                check_reduce(0, reductions[0], true);

                tensor->CopyFrom(*source);
                const auto broadcast = group->Broadcast({tensor}, /*root_rank_in_group=*/1, /*async_op=*/true);
                wait(broadcast);
                check(tensor, values[1], "Broadcast");
                finish(broadcast);

                const std::array<float, 6> padded{91, 1, 2, -3, 4, -92};
                const std::array<float, 6> empty{81, 0, 0, 0, 0, -82};
                const auto send = make(padded);
                const auto recv = make(empty);
                const auto offset = infini_train::kDataTypeToSize.at(dtype);
                Tensor input(*send, offset, shape);
                Tensor result(*recv, offset, shape);
                CHECK_NE(reinterpret_cast<uintptr_t>(input.DataPtr()) % 64, 0u);
                ccl->Broadcast(rank == 0 ? input.DataPtr() : nullptr, result.DataPtr(), input.NumElements(), dtype,
                               /*root=*/0, broadcast_comms[rank].get(), runtime->GetStream(device));
                check(recv, std::array<float, 6>{81, 1, 2, -3, 4, -82}, "unaligned Broadcast output");
                check(send, padded, "unaligned Broadcast source");

                const auto output = std::make_shared<Tensor>(std::vector<int64_t>{8}, dtype, device);
                const auto gather = group->AllGather(output, source, /*async_op=*/true);
                wait(gather);
                check(output, gathered, "AllGather");
                finish(gather);

                const auto shard = std::make_shared<Tensor>(std::vector<int64_t>{2}, dtype, device);
                const auto scatter = group->ReduceScatter(shard, source, ReduceOpType::kSum, /*async_op=*/true);
                wait(scatter);
                check(shard, std::span(reductions[0].expected).subspan(rank * 2, 2), "ReduceScatter SUM");
                finish(scatter);

                // ZeRO uses a rank-local view of the full buffer for both collectives.
                constexpr int64_t shard_count = 32;
                std::array<float, 2 * shard_count> full_values;
                std::fill_n(full_values.begin(), shard_count, values[rank][0]);
                std::fill_n(full_values.begin() + shard_count, shard_count, values[rank][1]);
                const auto full = make(full_values);
                const auto local = std::make_shared<Tensor>(
                    *full, rank * shard_count * infini_train::kDataTypeToSize.at(dtype),
                    std::vector<int64_t>{shard_count});
                const auto mean = group->ReduceScatter(local, full, ReduceOpType::kAvg, /*async_op=*/true);
                wait(mean);
                std::array<float, shard_count> expected_shard;
                expected_shard.fill(reductions[2].expected[rank]);
                check(local, expected_shard, "in-place ReduceScatter AVG");
                finish(mean);

                CHECK(!group->AllGather(full, local, /*async_op=*/false));
                std::array<float, 2 * shard_count> expected_full;
                std::fill_n(expected_full.begin(), shard_count, reductions[2].expected[0]);
                std::fill_n(expected_full.begin() + shard_count, shard_count, reductions[2].expected[1]);
                check(full, expected_full, "in-place AllGather");
            });
        }
        for (auto &worker : workers) {
            worker.join();
        }
        const auto *precision = dtype == DataType::kFLOAT32 ? "FP32" : "BF16";
        for (const auto &reduction : reductions) {
            std::cout << "PASS: " << precision << " HCCL AllReduce " << reduction.name << std::endl;
        }
        std::cout << "PASS: " << precision << " HCCL Reduce SUM/MAX/MIN/AVG with roots 0 and 1 and grouped SUM"
                  << std::endl;
        for (const auto *operation : {"Broadcast from rank 1", "unaligned non-in-place Broadcast with sentinels",
                                      "AllGather in rank order", "ReduceScatter SUM", "in-place ReduceScatter AVG",
                                      "in-place AllGather"}) {
            std::cout << "PASS: " << precision << " HCCL " << operation << std::endl;
        }
    }

    // Exercise the Mixtral expert-parallel routing-map path: BOOL -> UINT8 -> AllGather -> Slice -> BOOL.
    const std::array<std::array<uint8_t, 8>, 2> routing_bits{{{
        1, 0, 1, 0, 0, 1, 0, 1,
    }, {
        0, 1, 0, 1, 1, 0, 1, 0,
    }}};
    std::array<std::thread, 2> routing_workers;
    for (size_t rank = 0; rank < routing_workers.size(); ++rank) {
        routing_workers[rank] = std::thread([&, rank]() {
            const Device device(type, rank);
            DeviceGuard guard(device);
            Tensor host_bool(std::vector<int64_t>{2, 4}, DataType::kBOOL, Device());
            auto *dst = static_cast<bool *>(host_bool.DataPtr());
            for (size_t i = 0; i < 8; ++i) { dst[i] = routing_bits[rank][i] != 0; }
            auto local_bool = std::make_shared<Tensor>(host_bool.To(device));
            auto local_u8 = std::make_shared<Tensor>(local_bool->To(DataType::kUINT8));
            auto gathered = std::make_shared<Tensor>(std::vector<int64_t>{4, 4}, DataType::kUINT8, device);
            CHECK(!group->AllGather(gathered, local_u8, /*async_op=*/false));
            auto sliced = gathered->Slice(1, static_cast<int64_t>(rank * 2), static_cast<int64_t>(rank * 2 + 2));
            auto round_trip = sliced->To(DataType::kBOOL).To(Device());
            CHECK(round_trip.Dims() == (std::vector<int64_t>{4, 2}));
            const auto *actual = static_cast<const bool *>(round_trip.DataPtr());
            for (size_t row = 0; row < 4; ++row) {
                const auto &src_bits = routing_bits[row / 2];
                const size_t local_row = row % 2;
                for (size_t col = 0; col < 2; ++col) {
                    const bool expected = src_bits[local_row * 4 + rank * 2 + col] != 0;
                    CHECK_EQ(actual[row * 2 + col], expected)
                        << "UINT8 AllGather routing mismatch on rank " << rank << " (" << row << ", " << col << ")";
                }
            }
        });
    }
    for (auto &worker : routing_workers) { worker.join(); }
    std::cout << "PASS: UINT8 HCCL AllGather with BOOL Cast and Slice round trip" << std::endl;
    CheckDifferentiableBroadcast(type, group);
}

void CheckHcclPointToPoint(infini_train::Device::DeviceType type) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;
    using infini_train::core::DeviceGuard;
    using infini_train::nn::parallel::P2POpType;
    using infini_train::nn::parallel::ProcessGroupFactory;
    using infini_train::nn::parallel::Work;
    namespace global = infini_train::nn::parallel::global;

    CHECK_EQ(infini_train::core::GetDeviceGuardImpl(type)->DeviceCount(), 2);
    global::InitAllEnv(2, 1, false, 1, 1, 1, 1);
    CHECK_EQ(global::GetWorldSize(), 2);
    const auto *group = ProcessGroupFactory::Instance(type)->GetDefaultProcessGroup();
    const std::vector<int64_t> shape{4};
    const std::array<std::array<float, 4>, 2> values{{{1, -2, 3, -4}, {-5, 6, -7, 8}}};
    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        std::array<std::thread, 2> workers;
        for (int rank = 0; rank < 2; ++rank) {
            workers[rank] = std::thread([&, rank]() {
                const Device device(type, rank);
                DeviceGuard guard(device);
                const int peer = 1 - group->GetGroupRank(device.Rank().GlobalRank());
                auto source = std::make_shared<Tensor>(values[rank].data(), shape, DataType::kFLOAT32, device);
                if (dtype == DataType::kBFLOAT16) {
                    source = std::make_shared<Tensor>(source->To(dtype));
                }
                auto send = std::make_shared<Tensor>(shape, dtype, device);
                send->CopyFrom(*source);
                auto recv = std::make_shared<Tensor>(shape, dtype, device);
                const auto wait = [](const std::shared_ptr<Work> &work) {
                    CHECK(work && work->WaitNonBlocking());
                    CHECK(work->WaitBlocking(std::chrono::seconds(10)) && work->IsSuccess());
                };
                const auto check = [&](const char *operation) {
                    const auto host = recv->To(DataType::kFLOAT32).To(Device());
                    const auto *actual = static_cast<const float *>(host.DataPtr());
                    for (size_t i = 0; i < values[peer].size(); ++i) {
                        CHECK_EQ(actual[i], values[peer][i]) << operation << " rank " << rank << " element " << i;
                    }
                };

                // Both ranks queue their send before their receive. GroupEnd must submit the pair together.
                wait(group->BatchSendRecv({{P2POpType::kSend, send, peer}, {P2POpType::kRecv, recv, peer}}, true));
                check("BatchSendRecv");

                recv->Fill(0.0f);
                // The ungrouped operations use matching send/receive order across the two ranks.
                if (rank == 0) {
                    wait(group->Send({send}, peer, true));
                    wait(group->Recv({recv}, peer, true));
                } else {
                    wait(group->Recv({recv}, peer, true));
                    wait(group->Send({send}, peer, true));
                }
                check("Send/Recv");

                recv->Fill(0.0f);
                CHECK(!group->Send({send}, peer, /*async_op=*/false));
                CHECK(!group->Recv({recv}, peer, /*async_op=*/false));
                check("standalone Send before Recv");

                recv->Fill(0.0f);
                // Both ranks queue their receive before their send. GroupEnd drains local receives after sends.
                wait(group->BatchSendRecv({{P2POpType::kRecv, recv, peer}, {P2POpType::kSend, send, peer}}, true));
                check("BatchSendRecv Recv before Send");

                recv->Fill(0.0f);
                // Mixed grouped and standalone calls must share the same single-process transport.
                if (rank == 0) {
                    wait(group->Send({send}, peer, true));
                    wait(group->Recv({recv}, peer, true));
                } else {
                    wait(group->BatchSendRecv({{P2POpType::kRecv, recv, peer}, {P2POpType::kSend, send, peer}}, true));
                }
                check("mixed standalone Send/Recv and BatchSendRecv");

                recv->Fill(0.0f);
                if (rank == 0) {
                    wait(group->BatchSendRecv({{P2POpType::kRecv, recv, peer}, {P2POpType::kSend, send, peer}}, true));
                } else {
                    wait(group->Recv({recv}, peer, true));
                    wait(group->Send({send}, peer, true));
                }
                check("mixed BatchSendRecv and standalone Recv/Send");

                if (dtype == DataType::kFLOAT32) {
                    constexpr int messages = 4;
                    std::array<std::shared_ptr<Tensor>, messages> sends;
                    std::array<std::shared_ptr<Tensor>, messages> recvs;
                    for (int i = 0; i < messages; ++i) {
                        auto payload = values[rank];
                        for (auto &value : payload) {
                            value += 16 * i;
                        }
                        sends[i] = std::make_shared<Tensor>(payload.data(), shape, dtype, device);
                        recvs[i] = std::make_shared<Tensor>(shape, dtype, device);
                        CHECK(!group->Send({sends[i]}, peer, /*async_op=*/false));
                    }
                    for (const auto &output : recvs) {
                        CHECK(!group->Recv({output}, peer, /*async_op=*/false));
                    }
                    for (int i = 0; i < messages; ++i) {
                        const auto host = recvs[i]->To(Device());
                        const auto *actual = static_cast<const float *>(host.DataPtr());
                        for (size_t j = 0; j < values[peer].size(); ++j) {
                            CHECK_EQ(actual[j], values[peer][j] + 16 * i) << "FIFO rank " << rank << " message " << i;
                        }
                    }

                    constexpr int64_t elements = 4 * 1024 * 1024;
                    const std::vector<int64_t> large_shape{elements};
                    std::vector<float> expected(elements);
                    for (int64_t i = 0; i < elements; ++i) {
                        expected[i] = static_cast<float>(i + 1);
                    }
                    auto payload = std::make_shared<Tensor>(large_shape, dtype, device);
                    if (rank == 0) {
                        Tensor input(expected.data(), large_shape, dtype, device);
                        Tensor intermediate(large_shape, dtype, device);
                        payload->Fill(0.0f);
                        for (const auto *tensor : {&input, &intermediate, payload.get()}) {
                            CHECK_EQ(reinterpret_cast<uintptr_t>(tensor->DataPtr()) % 64, 0);
                        }
                        // CopyFrom enqueues same-device copies on the compute stream.
                        intermediate.CopyFrom(input);
                        payload->CopyFrom(intermediate);
                        CHECK(!group->Send({payload}, peer, /*async_op=*/false));
                    } else {
                        CHECK(!group->Recv({payload}, peer, /*async_op=*/false));
                        const auto host = payload->To(Device());
                        const auto *actual = static_cast<const float *>(host.DataPtr());
                        CHECK(std::equal(expected.begin(), expected.end(), actual)) << "16 MiB P2P payload mismatch";
                    }

                    const std::vector<int64_t> backing_shape{6};
                    const std::array<float, 6> padded{0, values[rank][0], values[rank][1], values[rank][2],
                                                      values[rank][3], 0};
                    const std::array<float, 6> sentinels{100, 0, 0, 0, 0, 200};
                    Tensor send_backing(padded.data(), backing_shape, dtype, device);
                    Tensor recv_backing(sentinels.data(), backing_shape, dtype, device);
                    auto send_view = std::make_shared<Tensor>(send_backing, sizeof(float), shape);
                    auto recv_view = std::make_shared<Tensor>(recv_backing, sizeof(float), shape);
                    CHECK_NE(reinterpret_cast<uintptr_t>(send_view->DataPtr()) % 64, 0);
                    CHECK_NE(reinterpret_cast<uintptr_t>(recv_view->DataPtr()) % 64, 0);
                    CHECK(!group->Send({send_view}, peer, /*async_op=*/false));
                    CHECK(!group->Recv({recv_view}, peer, /*async_op=*/false));
                    const auto host = recv_backing.To(Device());
                    const auto *actual = static_cast<const float *>(host.DataPtr());
                    CHECK_EQ(actual[0], sentinels.front());
                    CHECK_EQ(actual[5], sentinels.back());
                    CHECK(std::equal(values[peer].begin(), values[peer].end(), actual + 1))
                        << "Unaligned P2P payload mismatch on rank " << rank;
                }
            });
        }
        for (auto &worker : workers) {
            worker.join();
        }
        const auto *precision = dtype == DataType::kFLOAT32 ? "FP32" : "BF16";
        std::cout << "PASS: " << precision << " bidirectional BatchSendRecv" << std::endl;
        std::cout << "PASS: " << precision << " bidirectional Send/Recv" << std::endl;
        std::cout << "PASS: " << precision << " simultaneous standalone Send before Recv" << std::endl;
        std::cout << "PASS: " << precision << " bidirectional BatchSendRecv with Recv before Send" << std::endl;
        std::cout << "PASS: " << precision << " mixed grouped and standalone P2P" << std::endl;
    }
    std::cout << "PASS: four standalone messages received in FIFO order" << std::endl;
    std::cout << "PASS: asynchronous 16 MiB standalone P2P producer-to-consumer copy" << std::endl;
    std::cout << "PASS: unaligned standalone P2P slices preserve payload and adjacent elements" << std::endl;
}

void CheckHcclMultiProcess(infini_train::Device::DeviceType type) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;
    using infini_train::core::DeviceGuard;
    using infini_train::nn::parallel::ProcessGroupFactory;
    using infini_train::nn::parallel::Work;
    using infini_train::nn::parallel::comm::ReduceOpType;
    namespace global = infini_train::nn::parallel::global;

    global::InitAllEnv(1, 1, false, 1, 1, 1, 1);
    CHECK_EQ(global::GetNnodes(), 1);
    CHECK_EQ(global::GetNprocPerNode(), 2) << "Launch with infini_run --nproc_per_node=2";
    CHECK_EQ(global::GetWorldSize(), 2);
    const int rank = global::GetGlobalProcRank();
    global::thread_global_rank = rank;
    const Device device(type, global::GetDeviceIndex(0));
    auto *runtime = infini_train::core::GetDeviceGuardImpl(type);
    CHECK_EQ(runtime->DeviceCount(), 2) << "Give both ranks the same two visible NPUs";
    CHECK_EQ(device.index(), rank);

    // Construct the group before the guard to exercise the unbound-device rendezvous path.
    const auto *group = ProcessGroupFactory::Instance(type)->GetDefaultProcessGroup();
    CHECK_EQ(group->GetGroupSize(), 2);
    CHECK_EQ(group->GetGroupRank(device.Rank().GlobalRank()), rank);
    DeviceGuard guard(device);
    CHECK_EQ(runtime->GetDevice(), device);
    std::cout << "PASS: rank " << rank << " initialized ProcessGroup on logical NPU "
              << static_cast<int>(device.index()) << std::endl;

    const std::vector<int64_t> shape{4};
    const std::array<std::array<float, 4>, 2> values{{{1, 2, -3, 4}, {5, -1, 7, -2}}};
    const std::array<float, 4> reduced{6, 1, 4, 2};
    for (const auto dtype : {DataType::kFLOAT32, DataType::kBFLOAT16}) {
        auto input = std::make_shared<Tensor>(values[rank].data(), shape, DataType::kFLOAT32, device);
        if (dtype == DataType::kBFLOAT16) {
            input = std::make_shared<Tensor>(input->To(dtype));
        }
        auto tensor = std::make_shared<Tensor>(shape, dtype, device);
        const auto check = [&](const std::shared_ptr<Work> &work, const std::array<float, 4> &expected,
                               const char *operation) {
            CHECK(work && work->WaitNonBlocking());
            CHECK(work->WaitBlocking(std::chrono::seconds(10)) && work->IsSuccess());
            auto host = tensor->To(DataType::kFLOAT32).To(Device());
            const auto *result = static_cast<const float *>(host.DataPtr());
            for (size_t i = 0; i < expected.size(); ++i) {
                CHECK_EQ(result[i], expected[i]) << operation << " on rank " << rank << ", element " << i;
            }
            std::cout << "PASS: rank " << rank << " " << (dtype == DataType::kFLOAT32 ? "FP32" : "BF16")
                      << " " << operation << std::endl;
        };

        tensor->CopyFrom(*input);
        check(group->AllReduce(tensor, ReduceOpType::kSum, /*async_op=*/true), reduced, "AllReduce SUM");
        tensor->CopyFrom(*input);
        check(group->Broadcast({tensor}, /*root_rank_in_group=*/1, /*async_op=*/true), values[1],
              "Broadcast from rank 1");
    }
}

void CheckTensorAndSequenceParallel(infini_train::Device::DeviceType type) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;
    using infini_train::core::DeviceGuard;
    using infini_train::nn::LayerNorm;
    using infini_train::nn::parallel::FinalizeModelGrads;
    using infini_train::nn::parallel::GatherFromSPRegionFunc;
    using infini_train::nn::parallel::GatherFromTPRegionFunc;
    using infini_train::nn::parallel::ProcessGroupFactory;
    using infini_train::nn::parallel::ReduceScatterToSPRegionFunc;
    using infini_train::nn::parallel::VocabParallelCrossEntropyLoss;
    namespace global = infini_train::nn::parallel::global;

    CHECK_EQ(infini_train::core::GetDeviceGuardImpl(type)->DeviceCount(), 2);
    global::InitAllEnv(2, 2, true, 1, 1, 1, 1);
    std::array<std::thread, 2> workers;
    for (size_t rank = 0; rank < workers.size(); ++rank) {
        workers[rank] = std::thread([=]() {
            const Device device(type, rank);
            DeviceGuard guard(device);
            global::thread_global_rank = static_cast<int>(rank);
            ProcessGroupFactory::Instance(type)->GetOrCreate(
                infini_train::nn::parallel::GetTensorParallelProcessGroupName(rank),
                infini_train::nn::parallel::GetTensorParallelGroupRanks(rank));
            const auto make = [](std::span<const float> values, const std::vector<int64_t> &dims, Device target) {
                return std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, target);
            };
            const auto check = [rank](Tensor &value, std::span<const float> expected, float tolerance,
                                       const char *name) {
                auto host = value.To(Device());
                CHECK(host.Dtype() == DataType::kFLOAT32);
                CHECK_EQ(host.NumElements(), expected.size());
                const auto *data = static_cast<const float *>(host.DataPtr());
                for (size_t i = 0; i < expected.size(); ++i) {
                    CHECK_LE(std::abs(data[i] - expected[i]), tolerance)
                        << name << " rank " << rank << " element " << i;
                }
            };

            // The final column is padding. The other columns contain targets owned by both ranks.
            constexpr size_t local_vocab = 4, padded_vocab = 2 * local_vocab, original_vocab = 7;
            constexpr size_t rows = 4;
            const std::array<float, rows * padded_vocab> logits{
                2, -1, 0, 1, 0, 1, -1, 80, 0, 1, -1, 2, 3, 0, 1, 90,
                -1, 1, 0, 0, 0, 2, 3, 70, 0, 1, 3, 0, -1, 2, 1, 60};
            const std::array<int64_t, rows> targets{0, 4, 6, 2};
            std::array<float, rows * local_vocab> shard{};
            std::array<float, rows * local_vocab> expected_grad{};
            double reference_loss = 0.0;
            for (size_t row = 0; row < rows; ++row) {
                const float *row_logits = logits.data() + row * padded_vocab;
                double normalizer = 0.0;
                for (size_t col = 0; col < original_vocab; ++col) {
                    normalizer += std::exp(row_logits[col]);
                }
                reference_loss += (std::log(normalizer) - row_logits[targets[row]]) / rows;
                for (size_t col = 0; col < local_vocab; ++col) {
                    const size_t global_col = rank * local_vocab + col;
                    shard[row * local_vocab + col] = row_logits[global_col];
                    if (global_col < original_vocab) {
                        expected_grad[row * local_vocab + col] =
                            (std::exp(row_logits[global_col]) / normalizer - (global_col == targets[row])) / rows;
                    }
                }
            }
            const auto local_logits = make(shard, {2, 2, local_vocab}, device)->RequiresGrad();
            const auto merged = GatherFromTPRegionFunc(local_logits)[0];
            CHECK(merged->Dims() == (std::vector<int64_t>{2, 2, padded_vocab}));
            check(*merged, logits, 0.0f, "TP logits");
            merged->Backward(make(logits, merged->Dims(), device));
            check(*local_logits->grad(), shard, 0.0f, "TP gathered gradient shard");
            local_logits->set_grad(nullptr);
            auto round_trip = infini_train::nn::function::Concat(local_logits->Split(3, -1), -1);
            check(*round_trip, shard, 0.0f, "TP split and concat");
            round_trip->Backward(make(shard, local_logits->Dims(), device));
            check(*local_logits->grad(), shard, 0.0f, "TP split and concat gradient");
            local_logits->set_grad(nullptr);

            auto host_labels = std::make_shared<Tensor>(std::vector<int64_t>{2, 2}, DataType::kINT64, Device());
            std::copy(targets.begin(), targets.end(), static_cast<int64_t *>(host_labels->DataPtr()));
            auto labels = std::make_shared<Tensor>(host_labels->To(device));
            VocabParallelCrossEntropyLoss loss_fn(original_vocab);
            auto loss = loss_fn({local_logits, labels})[0];
            const std::array<float, 1> expected_loss{static_cast<float>(reference_loss)};
            check(*loss, expected_loss, 2e-6f, "vocabulary-parallel loss");
            loss->Backward();
            check(*local_logits->grad(), expected_grad, 2e-6f, "vocabulary-parallel gradient");

            // Use two batches to distinguish the sequence axis from rank-major flattening.
            const std::vector<int64_t> full_shape{2, 4, 4};
            std::array<float, 32> local_values, sum, upstream;
            std::array<float, 32> sum_grad;
            std::array<float, 16> sequence_shard, full_dy_shard;
            for (size_t i = 0; i < sum.size(); ++i) {
                local_values[i] = static_cast<float>(i + rank * 10);
                sum[i] = static_cast<float>(2 * i + 10);
                upstream[i] = static_cast<float>(i + 1);
                sum_grad[i] = 2.0f * upstream[i];
            }
            for (size_t batch = 0; batch < 2; ++batch) {
                const size_t offset = batch * 16 + rank * 8;
                std::copy_n(sum.begin() + offset, 8, sequence_shard.begin() + batch * 8);
                std::copy_n(upstream.begin() + offset, 8, full_dy_shard.begin() + batch * 8);
            }
            auto input = make(local_values, full_shape, device)->RequiresGrad();
            auto scattered = ReduceScatterToSPRegionFunc(input)[0];
            CHECK(scattered->Dims() == (std::vector<int64_t>{2, 2, 4}));
            check(*scattered, sequence_shard, 0.0f, "SP sequence shard");
            auto gathered = GatherFromSPRegionFunc(scattered)[0];
            check(*gathered, sum, 0.0f, "SP gather");
            gathered->Backward(make(upstream, full_shape, device));
            check(*input->grad(), sum_grad, 0.0f, "SP backward");

            auto norm = std::make_shared<LayerNorm>(std::vector<int64_t>{4}, 1e-5f, device);
            auto norm_ref = std::make_shared<LayerNorm>(std::vector<int64_t>{4});
            auto y = (*norm)({make(sequence_shard, scattered->Dims(), device)})[0];
            auto reference = (*norm_ref)({make(sum, full_shape, Device())})[0];
            y->Backward(make(full_dy_shard, scattered->Dims(), device));
            reference->Backward(make(upstream, full_shape, Device()));
            FinalizeModelGrads({norm});
            const auto reference_state = norm_ref->StateDict();
            for (const auto &[name, param] : norm->NamedParameters()) {
                const auto cpu_grad = reference_state.at(name)->grad();
                check(*param->grad(), std::span(static_cast<const float *>(cpu_grad->DataPtr()), 4), 1e-4f,
                      "SP LayerNorm gradient");
            }
        });
    }
    for (auto &worker : workers) {
        worker.join();
    }
    std::cout << "PASS: TP reconstructs logits and splits their gradient by vocabulary rank" << std::endl;
    std::cout << "PASS: TP vocabulary loss and per-rank gradient exclude padding" << std::endl;
    std::cout << "PASS: SP splits the sequence axis and restores it in forward and backward" << std::endl;
    std::cout << "PASS: SP replicated LayerNorm weight and bias gradients match the full-sequence CPU reference"
              << std::endl;
}

} // namespace

void RunTransformerSmoke(infini_train::Device device, std::string_view mode);

int main(int argc, char **argv) {
    using infini_train::DataType;
    using infini_train::Device;
    using infini_train::Tensor;
    using infini_train::core::Event;
    using infini_train::core::EventFlag;
    using infini_train::core::MemcpyKind;
    using infini_train::core::RuntimeStatus;
    using infini_train::core::Stream;
    using infini_train::nn::Embedding;
    using infini_train::nn::LayerNorm;
    using infini_train::nn::Linear;

    infini_train::ascend::RegisterBackend();
    auto type = Device::ParseType("ascend");
    CHECK(type == Device::DeviceType::kPrivateUse1);
    std::cout << "PASS: ascend registered as PrivateUse1" << std::endl;

    if (argc >= 3 && std::string_view(argv[1]) == "--comparison-coverage") {
        const std::string_view mode(argv[2]);
        if (mode == "registry" && argc == 4) {
            std::ifstream keys(argv[3]);
            CHECK(keys) << argv[3];
            for (std::string key; keys >> key;) {
                std::cout << "REGISTERED " << key << " " << infini_train::Dispatcher::Instance().HasKernel({*type, key})
                          << '\n';
            }
            return 0;
        }
        auto *runtime = infini_train::core::GetDeviceGuardImpl(*type);
        CHECK_EQ(runtime->DeviceCount(), 1) << "Set ASCEND_RT_VISIBLE_DEVICES to one idle physical NPU";
        const Device device(*type, 0);
        infini_train::core::DeviceGuard guard(device);
        if (mode == "check" && argc == 3) {
            CheckComparisons(device);
            CheckOrBroadcast(device);
        } else if (mode == "reject" && argc == 4) {
            RejectComparison(device, argv[3]);
        } else {
            CHECK(mode == "bench" && argc == 6)
                << "Usage: ascend_smoke --comparison-coverage bench operator dtype {same|broadcast|scalar}";
            const std::string_view dtype(argv[4]);
            if (dtype == "int64") {
                MeasureComparisonTyped<int64_t>(device, argv[3], kInt64, kInt64, argv[5]);
            } else {
                CHECK(dtype == "fp32" || dtype == "bf16" || dtype == "mixed") << dtype;
                const auto lhs_dtype = dtype == "bf16" ? kBf16 : kFp32;
                const auto rhs_dtype = dtype == "fp32" ? kFp32 : kBf16;
                MeasureComparisonTyped<float>(device, argv[3], lhs_dtype, rhs_dtype, argv[5]);
            }
        }
        return 0;
    }
    if (argc >= 3 && std::string_view(argv[1]) == "--operator-coverage") {
        auto *runtime = infini_train::core::GetDeviceGuardImpl(*type);
        CHECK_EQ(runtime->DeviceCount(), 1) << "Set ASCEND_RT_VISIBLE_DEVICES to one idle physical NPU";
        const Device device(*type, 0);
        infini_train::core::DeviceGuard guard(device);
        const std::string_view mode(argv[2]);
        if (mode == "unary" && argc == 3) {
            CheckCoverageUnary(device);
        } else if (mode == "outer" && argc == 3) {
            CheckCoverageOuter(device);
        } else if (mode == "reject" && argc == 4) {
            RejectOperatorCoverage(device, argv[3]);
        } else {
            CHECK_EQ(argc, 5) << "Usage: ascend_smoke --operator-coverage {bench|triangle} operator {fp32|bf16}";
            const std::string_view precision(argv[4]);
            CHECK(precision == "fp32" || precision == "bf16") << precision;
            const auto dtype = precision == "fp32" ? kFp32 : kBf16;
            if (mode == "bench") {
                MeasureOperatorCoverage(device, argv[3], dtype);
            } else {
                CHECK(mode == "triangle") << mode;
                CHECK(std::ranges::find(kCoverageTriangleOps, std::string_view(argv[3])) != kCoverageTriangleOps.end());
                CheckCoverageTriangle(device, argv[3], dtype);
            }
        }
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]).starts_with("--transformer-")) {
        auto *runtime = infini_train::core::GetDeviceGuardImpl(*type);
        CHECK_EQ(runtime->DeviceCount(), 1) << "Set ASCEND_RT_VISIBLE_DEVICES to one idle physical NPU";
        const Device device(*type, 0);
        infini_train::core::DeviceGuard guard(device);
        RunTransformerSmoke(device, argv[1]);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--ccl") {
        CheckHcclCollectives(*type);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--ccl-multiprocess") {
        CheckHcclMultiProcess(*type);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--p2p") {
        CheckHcclPointToPoint(*type);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--tp") {
        CheckTensorAndSequenceParallel(*type);
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]).starts_with("--gather-")) {
        const std::string_view mode(argv[1]);
        auto *runtime = infini_train::core::GetDeviceGuardImpl(*type);
        CHECK_EQ(runtime->DeviceCount(), 1) << "Set ASCEND_RT_VISIBLE_DEVICES to one idle physical NPU";
        const Device device(*type, 0);
        infini_train::core::DeviceGuard guard(device);
        if (mode == "--gather-backward") {
            CheckGatherBackward(device);
        } else if (mode == "--gather-backward-bench") {
            MeasureGatherBackward(device);
        } else {
            RejectInvalidGather(device, mode);
        }
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]).starts_with("--extrema")) {
        const std::string_view mode(argv[1]);
        auto *runtime = infini_train::core::GetDeviceGuardImpl(*type);
        CHECK_EQ(runtime->DeviceCount(), 1) << "Set ASCEND_RT_VISIBLE_DEVICES to one idle physical NPU";
        const Device device(*type, 0);
        infini_train::core::DeviceGuard guard(device);
        if (mode == "--extrema") {
            CheckExtremaBackward(device);
        } else if (mode == "--extrema-bench") {
            MeasureExtrema(device);
        } else {
            RejectInvalidExtrema(device, mode);
        }
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]).starts_with("--elementwise-backward")) {
        const std::string_view mode(argv[1]);
        auto *runtime = infini_train::core::GetDeviceGuardImpl(*type);
        CHECK_EQ(runtime->DeviceCount(), 1) << "Set ASCEND_RT_VISIBLE_DEVICES to one idle physical NPU";
        const Device device(*type, 0);
        infini_train::core::DeviceGuard guard(device);
        if (mode == "--elementwise-backward") {
            CheckElementwiseBackward(device);
        } else if (mode == "--elementwise-backward-bench") {
            MeasureElementwiseBackward(device);
        } else if (mode == "--elementwise-backward-bad-broadcast") {
            const auto a = std::make_shared<Tensor>(std::vector<int64_t>{2, 3}, DataType::kFLOAT32, device);
            const auto b = std::make_shared<Tensor>(std::vector<int64_t>{2}, DataType::kFLOAT32, device);
            DispatchDivBackward(device, a, a, b);
            LOG(FATAL) << "Invalid DivBackward broadcast was accepted";
        } else if (mode == "--elementwise-backward-mixed-leaf") {
            const std::vector<int64_t> shape{2};
            const auto x = MakeElementwiseTensor(device, DataType::kBFLOAT16, shape, std::array<float, 2>{1, -1});
            const auto ones = MakeElementwiseTensor(device, DataType::kFLOAT32, shape, std::array<float, 2>{1, 1});
            const auto seed = MakeElementwiseTensor(device, DataType::kFLOAT32, shape, std::array<float, 2>{2, -3});
            // The FP32 downstream op supplies FP32 dy to Exp; the upstream leaf enforces a BF16 first grad.
            x->RequiresGrad()->Exp()->Mul(ones)->Backward(seed);
            LOG(FATAL) << "Mixed dtype on first BF16 leaf accumulation was accepted";
        } else if (mode == "--elementwise-backward-bad-dtype") {
            const auto x = std::make_shared<Tensor>(std::vector<int64_t>{1}, DataType::kFLOAT16, device);
            DispatchUnaryBackward(device, "LogBackward", x, x);
            LOG(FATAL) << "Invalid LogBackward dtype was accepted";
        } else {
            LOG(FATAL) << "Unknown elementwise backward smoke mode " << mode;
        }
        return 0;
    }
    CHECK_EQ(argc, 1)
        << "Usage: ascend_smoke [--comparison-coverage <mode>|--operator-coverage "
           "<mode>|--transformer-<mode>|--ccl|--ccl-multiprocess|--p2p|--tp|"
           "--elementwise-backward[-bench|-bad-broadcast|-bad-dtype|-mixed-leaf]|"
           "--extrema[-bench|-bad-axis|-rank-zero|-empty-axis|-bad-dtype|-bad-gradient]|"
           "--gather-backward[-bench]|--gather-{bad-axis,bad-shape,bad-non-gather,bad-index,bad-dtype,empty-axis}]";

    auto *impl = infini_train::core::GetDeviceGuardImpl(*type);
    CHECK_EQ(impl->DeviceCount(), 1) << "Set ASCEND_RT_VISIBLE_DEVICES to one idle physical NPU";
    const Device device(*type, 0);
    const std::vector<int64_t> dims{2, 2};
    const std::array<float, 4> values{-3.0f, 1.5f, 4.0f, -2.0f};
    const std::array<float, 4> zeros{};
    auto tensor = std::make_shared<Tensor>(values.data(), dims, DataType::kFLOAT32, device);
    CHECK(tensor->GetDevice() == device);
    CHECK(impl->GetDevice() == device);
    CHECK(tensor->DataPtr() != nullptr);

    auto host = tensor->To(Device());
    for (size_t i = 0; i < values.size(); ++i) { CHECK_EQ(static_cast<const float *>(host.DataPtr())[i], values[i]); }
    std::cout << "PASS: FP32 Tensor allocation and H2D/D2H round trip" << std::endl;

    const auto check_copy = [](Tensor &dst, const auto &expected) {
        CHECK_EQ(dst.NumElements(), expected.size());
        const auto readback = dst.To(Device());
        const auto *data = static_cast<const float *>(readback.DataPtr());
        for (size_t i = 0; i < expected.size(); ++i) { CHECK_EQ(data[i], expected[i]); }
    };
    const auto check_gradient = [&](const Tensor &operand, const auto &expected_values) {
        auto grad = operand.grad();
        CHECK(grad != nullptr);
        CHECK(grad->Dims() == operand.Dims());
        CHECK(grad->Dtype() == operand.Dtype());
        CHECK(grad->GetDevice() == operand.GetDevice());
        check_copy(*grad, expected_values);
    };
    const auto submit_copy = [&](Tensor &dst, const Tensor &src, Stream *stream) {
        // Require the alignment needed for ACL to enqueue this D2D copy.
        CHECK_EQ(reinterpret_cast<uintptr_t>(src.DataPtr()) % 64, 0);
        CHECK_EQ(reinterpret_cast<uintptr_t>(dst.DataPtr()) % 64, 0);
        impl->MemcpyAsync(dst.DataPtr(), src.DataPtr(), dst.SizeInBytes(), MemcpyKind::kD2D, stream);
    };

    {
        // Seed a separate device buffer with different data before the D2D copy.
        Tensor copied(zeros.data(), dims, DataType::kFLOAT32, device);
        CHECK_NE(copied.DataPtr(), tensor->DataPtr());
        copied.CopyFrom(*tensor);
        check_copy(copied, values);
    }
    std::cout << "PASS: same-device D2D Tensor::CopyFrom and destination buffer release" << std::endl;

    {
        Tensor empty({0, 2}, DataType::kFLOAT32, device);
        CHECK_EQ(empty.SizeInBytes(), 0u);
        CHECK_EQ(empty.DataPtr(), nullptr);
    }
    std::cout << "PASS: zero-byte Tensor allocation and release" << std::endl;

    {
        Tensor copied(zeros.data(), dims, DataType::kFLOAT32, device);
        std::unique_ptr<Stream> stream(impl->CreateStream(device));
        const size_t size = copied.SizeInBytes();
        void *workspace = nullptr;
        impl->MallocAsync(&workspace, size, stream.get());
        CHECK_NE(workspace, nullptr);

        // Aligned copies use the queued D2D path.
        CHECK_EQ(reinterpret_cast<uintptr_t>(tensor->DataPtr()) % 64, 0);
        CHECK_EQ(reinterpret_cast<uintptr_t>(workspace) % 64, 0);
        CHECK_EQ(reinterpret_cast<uintptr_t>(copied.DataPtr()) % 64, 0);
        impl->MemcpyAsync(workspace, tensor->DataPtr(), size, MemcpyKind::kD2D, stream.get());
        impl->MemcpyAsync(copied.DataPtr(), workspace, size, MemcpyKind::kD2D, stream.get());
        Event *done = nullptr;
        impl->EventCreateWithFlags(&done, EventFlag::kDisableTiming);
        std::unique_ptr<Event> done_owner(done);
        impl->EventRecord(done, stream.get());
        // FreeAsync records completion on the explicit Stream and returns the
        // block to the memory pool without blocking the host.
        impl->FreeAsync(workspace, stream.get());
        const auto free_status = impl->EventQuery(done);
        CHECK(free_status == RuntimeStatus::kSuccess || free_status == RuntimeStatus::kNotReady);
        impl->SynchronizeStream(stream.get());
        CHECK(impl->EventQuery(done) == RuntimeStatus::kSuccess);
        check_copy(copied, values);
    }
    std::cout << "PASS: device allocation and release after queued D2D on an explicit Stream" << std::endl;

    {
        constexpr size_t kBytesPerMB = 1024 * 1024;
        constexpr int64_t kFloatsPerMB = kBytesPerMB / sizeof(float);
        const auto check_peak = [&](size_t expected_used_mb) {
            const auto [used_mb, reserved_mb] = impl->GetMemPoolPeakMB(device);
            CHECK_EQ(used_mb, expected_used_mb);
            CHECK_GE(reserved_mb, expected_used_mb);
        };

        {
            Tensor resident({2 * kFloatsPerMB}, DataType::kFLOAT32, device);
            impl->ResetMemPoolHighWatermarks(device);
            check_peak(2);

            // Direct allocation follows the same entry point used by ACLNN workspaces.
            void *workspace = nullptr;
            impl->Malloc(&workspace, 3 * kBytesPerMB);
            check_peak(5);
            impl->Free(workspace);
            check_peak(5);

            // Reset keeps the resident Tensor in the new interval's baseline.
            impl->ResetMemPoolHighWatermarks(device);
            check_peak(2);
        }
        impl->ResetMemPoolHighWatermarks(device);
        check_peak(0);
        std::cout << "PASS: per-device used peak grows from 2 to 5 MiB, survives pooled free, and resets"
                  << std::endl;

        // Hold the exact 3 MiB match from the peak test so the next 3 MiB request tests bounded reuse.
        void *previous = nullptr;
        impl->Malloc(&previous, 3 * kBytesPerMB);
        void *large = nullptr;
        impl->Malloc(&large, 4 * kBytesPerMB);
        impl->Free(large);
        impl->ResetMemPoolHighWatermarks(device);

        void *small = nullptr;
        impl->Malloc(&small, 4096);
        CHECK_NE(small, large);
        CHECK_LT(impl->GetMemPoolPeakMB(device).first, 4u);
        void *medium = nullptr;
        impl->Malloc(&medium, 3 * kBytesPerMB);
        CHECK_EQ(medium, large);
        impl->Free(small);
        impl->Free(medium);
        impl->Free(previous);
        impl->ResetMemPoolHighWatermarks(device);
        check_peak(0);
        std::cout << "PASS: a cached 4 MiB block skips 4 KiB and serves 3 MiB" << std::endl;
    }

    {
        Tensor copied(zeros.data(), dims, DataType::kFLOAT32, device);
        auto *stream = impl->CreateStream(device);
        CHECK_NE(stream, impl->GetStream(device));
        submit_copy(copied, *tensor, stream);
        impl->SynchronizeStream(stream);
        check_copy(copied, values);
        impl->DestroyStream(stream);
        std::cout << "PASS: explicit Stream creation, queued D2D, synchronization, and destruction" << std::endl;

        int least_priority;
        int greatest_priority;
        impl->GetStreamPriorityRange(&least_priority, &greatest_priority);
        for (int priority : {least_priority, greatest_priority}) {
            Tensor priority_copy(zeros.data(), dims, DataType::kFLOAT32, device);
            // ProcessGroup owns its communication streams through Stream's virtual destructor.
            std::unique_ptr<Stream> priority_stream(impl->CreateStreamWithPriority(device, priority));
            CHECK_NE(priority_stream.get(), impl->GetStream(device));
            submit_copy(priority_copy, *tensor, priority_stream.get());
            std::thread owner([stream = std::move(priority_stream)]() mutable { stream.reset(); });
            owner.join();
            check_copy(priority_copy, values);
        }
        std::cout << "PASS: priority Streams and cross-thread destruction (least=" << least_priority
                  << ", greatest=" << greatest_priority << ")" << std::endl;
    }

    {
        Tensor zero_tensor(zeros.data(), dims, DataType::kFLOAT32, device);
        Tensor intermediate(zeros.data(), dims, DataType::kFLOAT32, device);
        Tensor output(zeros.data(), dims, DataType::kFLOAT32, device);
        std::unique_ptr<Stream> producer(impl->CreateStream(device));
        std::unique_ptr<Stream> consumer(impl->CreateStream(device));

        Event *ready = nullptr;
        impl->EventCreateWithFlags(&ready, EventFlag::kDisableTiming);
        CHECK(impl->EventQuery(ready) == RuntimeStatus::kSuccess);
        const auto submit_handoff = [&](const Tensor &input) {
            submit_copy(intermediate, input, producer.get());
            impl->EventRecord(ready, producer.get());
            impl->StreamWaitEvent(consumer.get(), ready, 0);
            submit_copy(output, intermediate, consumer.get());
        };

        submit_handoff(*tensor);
        const auto status = impl->EventQuery(ready);
        CHECK(status == RuntimeStatus::kSuccess || status == RuntimeStatus::kNotReady);
        // The Event orders the producer copy before the consumer copy.
        impl->SynchronizeStream(consumer.get());
        CHECK(impl->EventQuery(ready) == RuntimeStatus::kSuccess);
        check_copy(output, values);

        // Re-record the same Event with different data and release it after enqueueing the wait.
        submit_handoff(zero_tensor);
        impl->EventDestroy(ready);
        impl->SynchronizeStream(consumer.get());
        check_copy(output, zeros);
        std::cout << "PASS: Event query, re-record, queued D2D handoff, and destruction after enqueue" << std::endl;

        Event *start = nullptr;
        Event *stop = nullptr;
        impl->EventCreate(&start);
        impl->EventCreateWithFlags(&stop, EventFlag::kBlockingSync);
        std::unique_ptr<Event> start_owner(start);
        std::unique_ptr<Event> stop_owner(stop);
        impl->EventRecord(start, producer.get());
        submit_copy(intermediate, *tensor, producer.get());
        impl->EventRecord(stop, producer.get());
        CHECK(impl->EventSynchronize(stop) == RuntimeStatus::kSuccess);
        const float elapsed_ms = impl->EventElapsedTime(start, stop);
        CHECK(std::isfinite(elapsed_ms));
        CHECK_GE(elapsed_ms, 0.0f);
        check_copy(intermediate, values);
        std::cout << "PASS: Event host synchronization and timing (" << elapsed_ms << " ms)" << std::endl;

        Event *ipc = nullptr;
        impl->EventCreateWithFlags(&ipc, EventFlag::kInterprocess);
        impl->EventRecord(ipc, producer.get());
        CHECK(impl->EventSynchronize(ipc) == RuntimeStatus::kSuccess);
        impl->EventDestroy(ipc);
        std::cout << "PASS: IPC Event creation, record, host synchronization, and destruction" << std::endl;
    }

    {
        // An offset view exercises the synchronous fallback for unaligned D2D.
        Tensor view(*tensor, sizeof(float), {3});
        Tensor copied({3}, DataType::kFLOAT32, device);
        copied.CopyFrom(view);
        const auto readback = copied.To(Device());
        const auto *data = static_cast<const float *>(readback.DataPtr());
        for (size_t i = 0; i < 3; ++i) { CHECK_EQ(data[i], values[i + 1]); }
    }
    std::cout << "PASS: D2D copy from an unaligned Tensor view" << std::endl;

    {
        const std::vector<int64_t> lhs_dims{2, 3};
        const std::vector<int64_t> rhs_dims{3, 4};
        const std::vector<int64_t> output_dims{2, 4};
        const std::array<float, 6> lhs_values{1, 2, 3, -1, 0, 2};
        const std::array<float, 12> rhs_values{1, 2, 0, -1, 0, -1, 2, 1, 3, 1, 1, 0};
        const std::array<float, 8> expected{10, 3, 7, 1, 5, 0, 2, 1};
        auto lhs = std::make_shared<Tensor>(lhs_values.data(), lhs_dims, DataType::kFLOAT32, device);
        auto rhs = std::make_shared<Tensor>(rhs_values.data(), rhs_dims, DataType::kFLOAT32, device);

        auto output = lhs->Matmul(rhs);
        CHECK(output->Dims() == output_dims);
        CHECK(output->Dtype() == DataType::kFLOAT32);
        CHECK(output->GetDevice() == device);
        check_copy(*output, expected);
        std::cout << "PASS: FP32 Tensor::Matmul [2,3] x [3,4] via ACLNN" << std::endl;

        // This increment is exactly representable in FP32 and rounds away in FP16 or HF32.
        constexpr float increment = 1.0f / 32768.0f;
        const std::array<float, 7> padded_values{-99, 1 + increment, 2, 3, -1, 0, 2};
        const std::array<float, 8> view_expected{10 + increment, 3 + 2 * increment, 7, 1 - increment, 5, 0, 2, 1};
        Tensor padded(padded_values.data(), {7}, DataType::kFLOAT32, device);
        auto offset_lhs = std::make_shared<Tensor>(padded, sizeof(float), lhs_dims);
        check_copy(*offset_lhs->Matmul(rhs), view_expected);
        std::cout << "PASS: FP32 Matmul from an offset Tensor view preserves low input bits" << std::endl;

        auto no_rows = std::make_shared<Tensor>(std::vector<int64_t>{0, 3}, DataType::kFLOAT32, device);
        auto empty_output = no_rows->Matmul(rhs);
        CHECK(empty_output->Dims() == std::vector<int64_t>({0, 4}));
        CHECK_EQ(empty_output->NumElements(), 0u);
        auto no_cols_lhs = std::make_shared<Tensor>(std::vector<int64_t>{2, 0}, DataType::kFLOAT32, device);
        auto no_rows_rhs = std::make_shared<Tensor>(std::vector<int64_t>{0, 4}, DataType::kFLOAT32, device);
        auto zero_output = no_cols_lhs->Matmul(no_rows_rhs);
        CHECK(zero_output->Dims() == output_dims);
        check_copy(*zero_output, std::array<float, 8>{});
        std::cout << "PASS: FP32 Matmul with empty output and zero contraction dimension" << std::endl;

        const std::array<float, 8> grad_values{1, -2, 0, 3, -1, 4, 2, -2};
        const std::array<float, 6> expected_lhs_grad{-6, 5, 1, 9, -2, 3};
        const std::array<float, 12> expected_rhs_grad{2, -6, -2, 5, 2, -4, 0, 6, 1, 2, 4, 5};
        auto grad_output = std::make_shared<Tensor>(grad_values.data(), output_dims, DataType::kFLOAT32, device);
        for (const auto &[need_lhs, need_rhs] :
             {std::pair{true, true}, std::pair{true, false}, std::pair{false, true}}) {
            auto a = std::make_shared<Tensor>(lhs_values.data(), lhs_dims, DataType::kFLOAT32, device);
            auto b = std::make_shared<Tensor>(rhs_values.data(), rhs_dims, DataType::kFLOAT32, device);
            a->set_requires_grad(need_lhs);
            b->set_requires_grad(need_rhs);
            a->Matmul(b)->Backward(grad_output);
            CHECK_EQ(a->grad() != nullptr, need_lhs);
            CHECK_EQ(b->grad() != nullptr, need_rhs);
            if (need_lhs) {
                check_gradient(*a, expected_lhs_grad);
            }
            if (need_rhs) {
                check_gradient(*b, expected_rhs_grad);
            }
        }
        std::cout << "PASS: FP32 Matmul backward computes both and individual input gradients" << std::endl;

        no_rows->RequiresGrad();
        rhs->RequiresGrad();
        auto empty_grad_output = std::make_shared<Tensor>(empty_output->Dims(), DataType::kFLOAT32, device);
        no_rows->Matmul(rhs)->Backward(empty_grad_output);
        check_gradient(*no_rows, std::array<float, 0>{});
        check_gradient(*rhs, std::array<float, 12>{});
        std::cout << "PASS: FP32 Matmul backward with empty and zero gradients" << std::endl;

        const auto append_scaled = [](std::vector<float> &batch, const auto &matrix, float scale) {
            for (float value : matrix) { batch.push_back(value * scale); }
        };
        const auto check_batched_matmul = [&](const std::vector<int64_t> &batch_dims, int batch_count) {
            const auto with_batch_dims = [&](const std::vector<int64_t> &matrix_dims) {
                auto dims = batch_dims;
                dims.insert(dims.end(), matrix_dims.begin(), matrix_dims.end());
                return dims;
            };
            std::vector<float> batch_lhs, batch_rhs, batch_grad_output;
            std::vector<float> expected_output, expected_grad_lhs, expected_grad_rhs;
            for (int batch = 0; batch < batch_count; ++batch) {
                // Independent scales make mixing up batch offsets visible in all three results.
                const float lhs_scale = static_cast<float>(batch + 1) + increment;
                const float rhs_scale = static_cast<float>(batch + 2);
                const float grad_scale = static_cast<float>(batch + 3);
                append_scaled(batch_lhs, lhs_values, lhs_scale);
                append_scaled(batch_rhs, rhs_values, rhs_scale);
                append_scaled(batch_grad_output, grad_values, grad_scale);
                append_scaled(expected_output, expected, lhs_scale * rhs_scale);
                append_scaled(expected_grad_lhs, expected_lhs_grad, grad_scale * rhs_scale);
                append_scaled(expected_grad_rhs, expected_rhs_grad, lhs_scale * grad_scale);
            }
            const auto batched_output_dims = with_batch_dims(output_dims);
            auto a = std::make_shared<Tensor>(batch_lhs.data(), with_batch_dims(lhs_dims), DataType::kFLOAT32, device);
            auto b = std::make_shared<Tensor>(batch_rhs.data(), with_batch_dims(rhs_dims), DataType::kFLOAT32, device);
            auto dy
                = std::make_shared<Tensor>(batch_grad_output.data(), batched_output_dims, DataType::kFLOAT32, device);
            a->RequiresGrad();
            b->RequiresGrad();
            auto y = a->Matmul(b);
            CHECK(y->Dims() == batched_output_dims);
            CHECK(y->Dtype() == DataType::kFLOAT32);
            CHECK(y->GetDevice() == device);
            check_copy(*y, expected_output);
            y->Backward(dy);
            check_gradient(*a, expected_grad_lhs);
            check_gradient(*b, expected_grad_rhs);
        };
        check_batched_matmul({2}, 2);
        check_batched_matmul({2, 2}, 4);
        std::cout << "PASS: 3D and 4D FP32 Matmul forward and backward across distinct batches" << std::endl;
        check_batched_matmul({1}, 1);
        check_batched_matmul({0}, 0);
        std::cout << "PASS: FP32 Matmul forward and backward with singleton and empty batch dimensions" << std::endl;
    }

    {
        const std::vector<int64_t> input_dims{2, 2, 3};
        const std::vector<int64_t> output_dims{2, 2, 2};
        const std::array<float, 12> input_values{1, 2, -1, -1, 0, 3, 2, 1, 0, 0, -2, 1};
        const std::array<float, 6> weight_values{2, -1, 1, -1, 3, 2};
        const std::array<float, 2> bias_values{3, -2};
        const std::array<float, 8> expected_no_bias{-1, 3, 1, 7, 3, 1, 3, -4};
        const std::array<float, 8> expected_with_bias{2, 1, 4, 5, 6, -1, 6, -6};
        auto input_no_bias
            = std::make_shared<Tensor>(input_values.data(), input_dims, DataType::kFLOAT32, device)->RequiresGrad();
        auto input_with_bias
            = std::make_shared<Tensor>(input_values.data(), input_dims, DataType::kFLOAT32, device)->RequiresGrad();
        const Tensor weight(weight_values.data(), {2, 3}, DataType::kFLOAT32, Device());
        const Tensor bias(bias_values.data(), {2}, DataType::kFLOAT32, Device());
        const auto check_forward = [&](Linear &layer, const std::shared_ptr<Tensor> &input, const auto &expected) {
            layer.parameter(Linear::kParamWeightName)->CopyFrom(weight);
            auto output = layer({input}).at(0);
            CHECK(output->Dims() == output_dims);
            CHECK(output->Dtype() == DataType::kFLOAT32);
            CHECK(output->GetDevice() == device);
            check_copy(*output, expected);
            return output;
        };
        Linear no_bias(3, 2, false, device);
        auto no_bias_output = check_forward(no_bias, input_no_bias, expected_no_bias);
        std::cout << "PASS: FP32 Linear forward without bias preserves leading dimensions" << std::endl;
        Linear with_bias(3, 2, true, device);
        with_bias.parameter(Linear::kParamBiasName)->CopyFrom(bias);
        auto with_bias_output = check_forward(with_bias, input_with_bias, expected_with_bias);
        std::cout << "PASS: FP32 Linear forward broadcasts bias over all rows" << std::endl;

        const std::array<float, 8> grad_values{1, 2, -2, 1, 3, -1, 1, -3};
        const std::array<float, 12> expected_input_grad{0, 5, 5, -5, 5, 0, 7, -6, 1, 5, -10, -5};
        const std::array<float, 6> expected_weight_grad{9, 3, -6, -1, 9, -2};
        const std::array<float, 2> expected_bias_grad{3, -1};
        auto grad_output = std::make_shared<Tensor>(grad_values.data(), output_dims, DataType::kFLOAT32, device);
        no_bias_output->Backward(grad_output);
        check_gradient(*input_no_bias, expected_input_grad);
        check_gradient(*no_bias.parameter(Linear::kParamWeightName), expected_weight_grad);
        with_bias_output->Backward(grad_output);
        check_gradient(*input_with_bias, expected_input_grad);
        check_gradient(*with_bias.parameter(Linear::kParamWeightName), expected_weight_grad);
        check_gradient(*with_bias.parameter(Linear::kParamBiasName), expected_bias_grad);
        std::cout << "PASS: FP32 Linear backward computes input, weight and bias gradients" << std::endl;

        Linear empty_batch(3, 2, true, device);
        auto empty_input
            = std::make_shared<Tensor>(std::vector<int64_t>{0, 3}, DataType::kFLOAT32, device)->RequiresGrad();
        auto empty_output = empty_batch({empty_input}).at(0);
        CHECK(empty_output->Dims() == std::vector<int64_t>({0, 2}));
        auto empty_grad = std::make_shared<Tensor>(empty_output->Dims(), DataType::kFLOAT32, device);
        empty_output->Backward(empty_grad);
        check_gradient(*empty_input, std::array<float, 0>{});
        check_gradient(*empty_batch.parameter(Linear::kParamWeightName), std::array<float, 6>{});
        check_gradient(*empty_batch.parameter(Linear::kParamBiasName), std::array<float, 2>{});
        std::cout << "PASS: FP32 Linear backward with empty input rows produces empty and zero gradients" << std::endl;
    }

    {
        constexpr float a = 1.0f + 1.0f / 128.0f;
        constexpr float unrounded_a = a + 1.0f / 1024.0f;
        constexpr float product = a * a;
        const auto round_bf16 = [](float value) { return static_cast<float>(infini_train::BF16(value)); };
        const auto check_bf16_output = [&](Tensor &output, const std::vector<int64_t> &dims, const auto &expected) {
            CHECK(output.Dims() == dims);
            CHECK(output.Dtype() == DataType::kBFLOAT16);
            CHECK(output.GetDevice() == device);
            auto fp32_output = output.To(DataType::kFLOAT32);
            check_copy(fp32_output, expected);
        };
        const auto make_bf16 = [&](const float *values, const std::vector<int64_t> &dims) {
            auto fp32 = std::make_shared<Tensor>(values, dims, DataType::kFLOAT32, device);
            return std::make_shared<Tensor>(fp32->To(DataType::kBFLOAT16));
        };

        const auto check_bf16_matmul = [&](const std::vector<int64_t> &dims, size_t count) {
            const auto scale = [](std::array<float, 8> values, float factor) {
                for (float &value : values) { value *= factor; }
                return values;
            };
            // Two non-symmetric batches expose swapped transposes and incorrect batch strides.
            const auto lhs_values = scale({1, -2, 0.5f, 2, 2, 0.5f, -1, 1}, unrounded_a);
            const auto rhs_values = scale({1, -1, -0.5f, 2, -1, 2, 1, -0.5f}, unrounded_a);
            const auto dy_values = scale({1, 2, -1, 0.5f, 2, 1, -1, 0.5f}, a);
            auto expected_output = scale({2, -5, -0.5f, 3.5f, -1.5f, 3.75f, 2, -2.5f}, product);
            for (float &value : expected_output) { value = round_bf16(value); }
            const auto expected_lhs_grad = scale({-1, 3.5f, -1.5f, 1.5f, 0, 1.5f, 2, -1.25f}, product);
            const auto expected_rhs_grad = scale({0.5f, 2.25f, -4, -3, 5, 1.5f, 0, 1}, product);
            auto lhs = std::make_shared<Tensor>(lhs_values.data(), dims, DataType::kFLOAT32, device)->RequiresGrad();
            auto rhs = std::make_shared<Tensor>(rhs_values.data(), dims, DataType::kFLOAT32, device)->RequiresGrad();
            auto dy = make_bf16(dy_values.data(), dims);
            std::shared_ptr<Tensor> output;
            {
                infini_train::AutocastGuard autocast(device.type());
                output = lhs->Matmul(rhs);
            }
            check_bf16_output(*output, dims, std::span(expected_output).first(count));
            output->Backward(dy);
            check_gradient(*lhs, std::span(expected_lhs_grad).first(count));
            check_gradient(*rhs, std::span(expected_rhs_grad).first(count));
        };
        check_bf16_matmul({2, 2}, 4);
        check_bf16_matmul({2, 2, 2}, 8);
        std::cout << "PASS: BF16 autocast Matmul uses BF16 outputs and exact FP32 input gradients" << std::endl;

        const std::vector<int64_t> linear_dims{1, 2, 1};
        const std::array<float, 2> input_values{unrounded_a, 2 * unrounded_a};
        const float bias_value = -round_bf16(product);
        const Tensor weight(&unrounded_a, {1, 1}, DataType::kFLOAT32, Device());
        const Tensor bias(&bias_value, {1}, DataType::kFLOAT32, Device());
        const std::array<float, 2> dy_values{a, 2 * a};
        auto dy = make_bf16(dy_values.data(), linear_dims);
        for (bool with_bias : {false, true}) {
            Linear layer(1, 1, with_bias, device);
            layer.parameter(Linear::kParamWeightName)->CopyFrom(weight);
            if (with_bias) {
                layer.parameter(Linear::kParamBiasName)->CopyFrom(bias);
            }
            auto input = std::make_shared<Tensor>(input_values.data(), linear_dims, DataType::kFLOAT32, device)
                             ->RequiresGrad();
            std::shared_ptr<Tensor> output;
            {
                infini_train::AutocastGuard autocast(device.type());
                output = layer({input}).at(0);
            }
            // In the biased case, prematurely rounding the first product would give zero.
            const float offset = with_bias ? bias_value : 0.0f;
            check_bf16_output(*output, linear_dims,
                              std::array{round_bf16(product + offset), round_bf16(2 * product + offset)});
            output->Backward(dy);
            check_gradient(*input, std::array{product, 2 * product});
            check_gradient(*layer.parameter(Linear::kParamWeightName), std::array{5 * product});
            if (with_bias) {
                check_gradient(*layer.parameter(Linear::kParamBiasName), std::array{3 * a});
            }
        }
        std::cout << "PASS: BF16 autocast Linear rounds after bias and preserves three FP32 gradients" << std::endl;

        const std::vector<int64_t> scalar_matrix_dims{1, 1};
        auto left = std::make_shared<Tensor>(&a, scalar_matrix_dims, DataType::kFLOAT32, device)->RequiresGrad();
        auto right = std::make_shared<Tensor>(&a, scalar_matrix_dims, DataType::kFLOAT32, device)->RequiresGrad();
        auto last_weight = std::make_shared<Tensor>(&a, scalar_matrix_dims, DataType::kFLOAT32, device);
        Linear layer(1, 1, true, device);
        layer.parameter(Linear::kParamWeightName)->CopyFrom(weight);
        layer.parameter(Linear::kParamBiasName)->CopyFrom(bias);
        std::shared_ptr<Tensor> output;
        {
            infini_train::AutocastGuard autocast(device.type());
            auto first = left->Matmul(right);
            auto middle = layer({first}).at(0);
            output = middle->Matmul(last_weight);
        }
        CHECK(output->Dtype() == DataType::kBFLOAT16);
        output->Backward(make_bf16(&a, scalar_matrix_dims));
        // Each GEMM uses the saved BF16 operand and a matching gradient input.
        const float dy_for_linear = round_bf16(product);
        const float dy_for_first_matmul = round_bf16(dy_for_linear * a);
        check_gradient(*left, std::array{dy_for_first_matmul * a});
        check_gradient(*right, std::array{dy_for_first_matmul * a});
        check_gradient(*layer.parameter(Linear::kParamWeightName), std::array{dy_for_linear * round_bf16(product)});
        check_gradient(*layer.parameter(Linear::kParamBiasName), std::array{product});
        std::cout << "PASS: BF16 Matmul-Linear-Matmul propagates FP32 intermediate gradients" << std::endl;
    }

    {
        const std::array<float, 12> weight_values{1, -2, 3, 5, 7, -11, 13, -17, 19, 23, 29, 31};
        const Tensor weight(weight_values.data(), {4, 3}, DataType::kFLOAT32, Device());
        const auto check_lookup = [&](Embedding &layer, const std::shared_ptr<Tensor> &ids, const auto &expected) {
            layer.parameter(Embedding::kParamWeightName)->CopyFrom(weight);
            auto output = layer({ids}).at(0);
            auto expected_dims = ids->Dims();
            expected_dims.push_back(3);
            CHECK(output->Dims() == expected_dims);
            CHECK(output->Dtype() == DataType::kFLOAT32);
            CHECK(output->GetDevice() == device);
            check_copy(*output, expected);
            return output;
        };

        Embedding token_embedding(4, 3, device);
        const std::array<int64_t, 3> tokens{2, 1, 2};
        Tensor host_ids({1, 3}, DataType::kINT64, Device());
        std::copy(tokens.begin(), tokens.end(), static_cast<int64_t *>(host_ids.DataPtr()));
        auto token_ids = std::make_shared<Tensor>(host_ids.To(device));
        const std::array<float, 9> expected_tokens{13, -17, 19, 5, 7, -11, 13, -17, 19};
        auto token_output = check_lookup(token_embedding, token_ids, expected_tokens);
        std::cout << "PASS: FP32 Embedding looks up INT64 tokens and preserves their 2D shape" << std::endl;

        const std::array<float, 9> token_dy{1, 2, -3, 4, -5, 6, -7, 8, 9};
        auto token_grad = std::make_shared<Tensor>(token_dy.data(), token_output->Dims(), DataType::kFLOAT32, device);
        token_output->Backward(token_grad);
        const std::array<float, 12> expected_token_dw{0, 0, 0, 4, -5, 6, -6, 10, 6, 0, 0, 0};
        check_gradient(*token_embedding.parameter(Embedding::kParamWeightName), expected_token_dw);
        std::cout << "PASS: FP32 Embedding backward sums repeated token gradients and zeroes unused rows" << std::endl;

        for (auto dtype : {DataType::kINT64, DataType::kINT32}) {
            Embedding position_embedding(4, 3, device);
            auto positions = infini_train::nn::init::Arange(0, 4, dtype, device);
            auto output = check_lookup(position_embedding, positions, weight_values);
            // Every row is used once, including the first and last rows.
            auto dy = std::make_shared<Tensor>(weight_values.data(), output->Dims(), DataType::kFLOAT32, device);
            output->Backward(dy);
            check_gradient(*position_embedding.parameter(Embedding::kParamWeightName), weight_values);
        }
        std::cout << "PASS: FP32 Embedding handles 1D INT64 and INT32 position indices" << std::endl;

        Embedding empty_embedding(4, 3, device);
        auto empty_ids = infini_train::nn::init::Arange(0, 0, DataType::kINT64, device);
        auto empty_output = check_lookup(empty_embedding, empty_ids, std::array<float, 0>{});
        auto empty_dy = std::make_shared<Tensor>(empty_output->Dims(), DataType::kFLOAT32, device);
        empty_output->Backward(empty_dy);
        check_gradient(*empty_embedding.parameter(Embedding::kParamWeightName), std::array<float, 12>{});
        std::cout << "PASS: FP32 Embedding returns empty output and zero weight gradient for empty indices"
                  << std::endl;
    }

    {
        const std::array<float, 4> a_values{1, -2, 3, 4};
        const std::array<float, 4> b_values{3, 2, -5, 1};
        const std::array<float, 4> dy_values{2, -4, 5, 7};
        auto a = std::make_shared<Tensor>(a_values.data(), dims, DataType::kFLOAT32, device)->RequiresGrad();
        auto b = std::make_shared<Tensor>(b_values.data(), dims, DataType::kFLOAT32, device)->RequiresGrad();
        auto dy = std::make_shared<Tensor>(dy_values.data(), dims, DataType::kFLOAT32, device);
        auto y = a + b;
        CHECK(y->Dims() == dims);
        CHECK(y->Dtype() == DataType::kFLOAT32);
        CHECK(y->GetDevice() == device);
        check_copy(*y, std::array<float, 4>{4, 0, -2, 5});
        y->Backward(dy);
        check_gradient(*a, dy_values);
        check_gradient(*b, dy_values);
        CHECK_NE(a->grad()->DataPtr(), b->grad()->DataPtr());
        CHECK_NE(a->grad()->DataPtr(), dy->DataPtr());
        CHECK_NE(b->grad()->DataPtr(), dy->DataPtr());
        std::cout << "PASS: FP32 same-shape Add forward and independent gradients" << std::endl;
    }

    {
        const std::array<float, 8> token_weights{1, 2, 3, 4, 5, 6, 7, 8};
        const std::array<float, 6> position_weights{10, -10, 20, -20, 30, -30};
        const std::array<int64_t, 6> tokens{2, 1, 2, 0, 2, 1};
        const std::vector<int64_t> output_dims{2, 3, 2};
        Embedding token_embedding(4, 2, device);
        Embedding position_embedding(3, 2, device);
        token_embedding.parameter(Embedding::kParamWeightName)
            ->CopyFrom(Tensor(token_weights.data(), {4, 2}, DataType::kFLOAT32, Device()));
        position_embedding.parameter(Embedding::kParamWeightName)
            ->CopyFrom(Tensor(position_weights.data(), {3, 2}, DataType::kFLOAT32, Device()));
        Tensor host_tokens({2, 3}, DataType::kINT64, Device());
        std::copy(tokens.begin(), tokens.end(), static_cast<int64_t *>(host_tokens.DataPtr()));
        auto token_ids = std::make_shared<Tensor>(host_tokens.To(device));
        auto positions = infini_train::nn::init::Arange(0, 3, DataType::kINT64, device);
        auto y = token_embedding({token_ids}).at(0) + position_embedding({positions}).at(0);
        CHECK(y->Dims() == output_dims);
        CHECK(y->Dtype() == DataType::kFLOAT32);
        CHECK(y->GetDevice() == device);
        check_copy(*y, std::array<float, 12>{15, -4, 23, -16, 35, -24, 11, -8, 25, -14, 33, -26});
        const std::array<float, 12> dy_values{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        auto dy = std::make_shared<Tensor>(dy_values.data(), output_dims, DataType::kFLOAT32, device);
        y->Backward(dy);
        check_gradient(*token_embedding.parameter(Embedding::kParamWeightName),
                       std::array<float, 8>{7, 8, 14, 16, 15, 18, 0, 0});
        check_gradient(*position_embedding.parameter(Embedding::kParamWeightName),
                       std::array<float, 6>{8, 10, 12, 14, 16, 18});
        std::cout << "PASS: token plus position Embedding reduces position gradients across the batch" << std::endl;
    }

    {
        const std::vector<int64_t> a_dims{2, 2, 2};
        const std::vector<int64_t> b_dims{2, 1};
        const std::array<float, 8> a_values{1, 2, 3, 4, 5, 6, 7, 8};
        const std::array<float, 2> b_values{10, -5};
        const std::array<float, 8> expected{11, 12, -2, -1, 15, 16, 2, 3};
        auto a_float = std::make_shared<Tensor>(a_values.data(), a_dims, DataType::kFLOAT32, device);
        auto b_float = std::make_shared<Tensor>(b_values.data(), b_dims, DataType::kFLOAT32, device);
        auto b = std::make_shared<Tensor>(b_float->To(DataType::kBFLOAT16));

        auto mixed_output = a_float + b;
        CHECK(mixed_output->Dtype() == DataType::kFLOAT32);
        CHECK(mixed_output->Dims() == a_dims);
        check_copy(*mixed_output, expected);

        auto a = std::make_shared<Tensor>(a_float->To(DataType::kBFLOAT16))->RequiresGrad();
        b->RequiresGrad();
        auto y = a + b;
        CHECK(y->Dims() == a_dims);
        CHECK(y->Dtype() == DataType::kBFLOAT16);
        auto y_float = y->To(DataType::kFLOAT32);
        check_copy(y_float, expected);
        y->Backward(std::make_shared<Tensor>(a_float->To(DataType::kBFLOAT16)));
        CHECK(a->grad() && a->grad()->Dims() == a_dims && a->grad()->Dtype() == DataType::kBFLOAT16);
        CHECK(b->grad() && b->grad()->Dims() == b_dims && b->grad()->Dtype() == DataType::kBFLOAT16);
        auto da_float = a->grad()->To(DataType::kFLOAT32);
        auto db_float = b->grad()->To(DataType::kFLOAT32);
        check_copy(da_float, a_values);
        check_copy(db_float, std::array<float, 2>{14, 22});
        std::cout << "PASS: BF16 Add reduces two broadcast axes and mixed FP32/BF16 forward promotes to FP32"
                  << std::endl;
    }

    {
        const std::vector<int64_t> empty_dims{0, 2};
        auto a = std::make_shared<Tensor>(empty_dims, DataType::kFLOAT32, device)->RequiresGrad();
        auto b = std::make_shared<Tensor>(zeros.data(), std::vector<int64_t>{2}, DataType::kFLOAT32, device)
                     ->RequiresGrad();
        auto y = a + b;
        CHECK(y->Dims() == empty_dims);
        CHECK_EQ(y->NumElements(), 0u);
        y->Backward(std::make_shared<Tensor>(empty_dims, DataType::kFLOAT32, device));
        check_gradient(*a, std::array<float, 0>{});
        check_gradient(*b, std::array<float, 2>{});
        std::cout << "PASS: FP32 Add returns a zero reduction for an empty broadcast axis" << std::endl;
    }

    {
        // The LayerNorm module reads the sequence-parallel setting during construction.
        infini_train::nn::parallel::global::InitAllEnv(
            /*nthread_per_process=*/1, /*tensor_parallel_size=*/1, /*sequence_parallel_enabled=*/false,
            /*pipeline_parallel_size=*/1, /*virtual_pipeline_parallel=*/1, /*expert_parallel_size=*/1,
            /*expert_tensor_parallel_size=*/1);
        constexpr float eps = 0.25f;
        const std::vector<int64_t> input_dims{2, 2, 3};
        const std::vector<int64_t> stats_dims{2, 2};
        const std::array<float, 12> input_values{1, -2, 3, 2, 2, 2, -4, 0, -2, 1, 2, 3};
        const std::array<float, 5> weight_values{1.00390625f, -2, 0.5f, 9, 8};
        const std::array<float, 4> bias_values{0.501953125f, -0.25f, 0.125f, -9};
        constexpr float linear_scale = 1.0f + 1.0f / 128.0f;
        const std::array<float, 12> grad_values{linear_scale, -4, 2, 2, 3, -1, -2, 1, 3, 1, -1, 4};
        const auto make_tensor = [](const auto &values, const std::vector<int64_t> &shape, DataType dtype, Device dev) {
            auto fp32 = std::make_shared<Tensor>(values.data(), shape, DataType::kFLOAT32, dev);
            return dtype == DataType::kFLOAT32 ? fp32 : std::make_shared<Tensor>(fp32->To(dtype));
        };
        const auto check_against_cpu = [device](Tensor &actual, Tensor &reference, DataType dtype) {
            CHECK(actual.Dims() == reference.Dims());
            CHECK(actual.GetDevice() == device);
            CHECK(actual.Dtype() == dtype);
            auto actual_fp32 = actual.To(DataType::kFLOAT32).To(Device());
            auto rounded_reference = std::make_shared<Tensor>(reference.To(dtype));
            auto reference_fp32 = rounded_reference->To(DataType::kFLOAT32);
            const auto *data = static_cast<const float *>(actual_fp32.DataPtr());
            const auto *want = static_cast<const float *>(reference_fp32.DataPtr());
            for (size_t i = 0; i < actual.NumElements(); ++i) {
                CHECK_LE(std::abs(data[i] - want[i]), 1e-5f) << "LayerNorm element " << i << " expected " << want[i];
            }
        };

        for (const auto dtype : {DataType::kFLOAT32, DataType::kFLOAT16, DataType::kBFLOAT16}) {
            const bool mixed = dtype == DataType::kBFLOAT16;
            const auto affine_dtype = mixed ? DataType::kFLOAT32 : dtype;
            // Oversized affine tensors exercise the MACA prefix and zero-tail behavior.
            const std::vector<int64_t> weight_dims{mixed ? 3 : 5};
            const std::vector<int64_t> bias_dims{mixed ? 3 : 4};
            auto cpu_input = make_tensor(input_values, input_dims, DataType::kFLOAT32, Device())->RequiresGrad();
            auto cpu_weight = make_tensor(weight_values, weight_dims, DataType::kFLOAT32, Device())->RequiresGrad();
            auto cpu_bias = make_tensor(bias_values, bias_dims, DataType::kFLOAT32, Device())->RequiresGrad();
            auto reference
                = std::make_shared<infini_train::autograd::LayerNorm>(eps)->Apply({cpu_input, cpu_weight, cpu_bias});

            auto input = make_tensor(input_values, input_dims, dtype, device)->RequiresGrad();
            auto seed = make_tensor(grad_values, input_dims, dtype, device);
            auto ref_grad_values = grad_values;
            std::shared_ptr<Tensor> weight, bias;
            if (mixed) {
                LayerNorm layer({3}, eps, device);
                weight = layer.parameter(LayerNorm::kParamWeightName);
                bias = layer.parameter(LayerNorm::kParamBiasName);
                weight->CopyFrom(*cpu_weight);
                bias->CopyFrom(*cpu_bias);
                Linear downstream(3, 3, false, device);
                const std::array<float, 9> diagonal{linear_scale, 0, 0, 0, linear_scale, 0, 0, 0, linear_scale};
                downstream.parameter(Linear::kParamWeightName)
                    ->CopyFrom(Tensor(diagonal.data(), {3, 3}, DataType::kFLOAT32, Device()));
                infini_train::AutocastGuard autocast(device.type(), dtype);
                auto output = layer({input}).at(0);
                check_against_cpu(*output, *reference[0], dtype);
                // Autocast Linear sends an FP32 product back to the BF16 LayerNorm output.
                downstream({output}).at(0)->Backward(seed);
                for (auto &value : ref_grad_values) {
                    value *= linear_scale;
                }
            } else {
                weight = make_tensor(weight_values, weight_dims, dtype, device)->RequiresGrad();
                bias = make_tensor(bias_values, bias_dims, dtype, device)->RequiresGrad();
                auto outputs = std::make_shared<infini_train::autograd::LayerNorm>(eps)->Apply({input, weight, bias});
                check_against_cpu(*outputs[0], *reference[0], dtype);
                for (size_t i : {1u, 2u}) {
                    CHECK(outputs[i]->Dims() == stats_dims);
                    CHECK(!outputs[i]->requires_grad());
                    check_against_cpu(*outputs[i], *reference[i], DataType::kFLOAT32);
                }
                if (dtype == DataType::kFLOAT32) {
                    std::cout << "PASS: FP32 LayerNorm output and per-token FP32 mean and rstd" << std::endl;
                }
                outputs[0]->Backward(seed);
            }
            reference[0]->Backward(make_tensor(ref_grad_values, input_dims, DataType::kFLOAT32, Device()));
            CHECK(input->grad() && weight->grad() && bias->grad());
            check_against_cpu(*input->grad(), *cpu_input->grad(), dtype);
            check_against_cpu(*weight->grad(), *cpu_weight->grad(), affine_dtype);
            check_against_cpu(*bias->grad(), *cpu_bias->grad(), affine_dtype);
            if (dtype == DataType::kFLOAT32) {
                std::cout << "PASS: FP32 LayerNorm backward computes three gradients and zeroes affine tails"
                          << std::endl;
            } else if (mixed) {
                std::cout << "PASS: BF16 LayerNorm with FP32 affine parameters consumes FP32 Linear gradients"
                          << std::endl;
            } else {
                std::cout << "PASS: FP16 LayerNorm output, FP32 statistics and three gradients" << std::endl;
            }
        }

        LayerNorm empty_layer({3}, eps, device);
        const std::vector<int64_t> empty_dims{2, 0, 3};
        auto empty_input = std::make_shared<Tensor>(empty_dims, DataType::kFLOAT32, device)->RequiresGrad();
        auto empty_output = empty_layer({empty_input}).at(0);
        CHECK(empty_output->Dims() == empty_dims);
        CHECK_EQ(empty_output->NumElements(), 0u);
        empty_output->Backward(std::make_shared<Tensor>(empty_dims, DataType::kFLOAT32, device));
        check_gradient(*empty_input, std::array<float, 0>{});
        check_gradient(*empty_layer.parameter(LayerNorm::kParamWeightName), std::array<float, 3>{});
        check_gradient(*empty_layer.parameter(LayerNorm::kParamBiasName), std::array<float, 3>{});
        std::cout << "PASS: LayerNorm returns empty output and zero affine gradients for an empty sequence"
                  << std::endl;
    }

    CheckAttentionSoftmax(device);
    CheckSlice(device);
    CheckTranspose(device);
    CheckCausalMask(device);
    CheckSplitMixedGradients(device);
    CheckOrBroadcast(device);
    CheckNumberScalars(device);
    CheckClippedGather(device);
    CheckPoolReclaim(device);
    CheckCausalSelfAttention(device);
    CheckNewGelu(device);
    CheckCrossEntropy(device);
    CheckGradientAccumulationAndSgd(device);
    CheckAdamUpdate(device);

    tensor->Fill(2.5f);
    host = tensor->To(Device());
    for (size_t i = 0; i < values.size(); ++i) { CHECK_EQ(static_cast<const float *>(host.DataPtr())[i], 2.5f); }
    std::cout << "PASS: FP32 Tensor::Fill via ACLNN, all four elements equal 2.5" << std::endl;

    for (auto dtype : {DataType::kFLOAT16, DataType::kBFLOAT16}) {
        auto low_precision = std::make_shared<Tensor>(tensor->To(dtype));
        CHECK(low_precision->Dtype() == dtype);
        auto fp32 = low_precision->To(DataType::kFLOAT32);
        host = fp32.To(Device());
        for (size_t i = 0; i < values.size(); ++i) { CHECK_EQ(static_cast<const float *>(host.DataPtr())[i], 2.5f); }
        low_precision->Fill(-1.25f);
        fp32 = low_precision->To(DataType::kFLOAT32);
        host = fp32.To(Device());
        for (size_t i = 0; i < values.size(); ++i) { CHECK_EQ(static_cast<const float *>(host.DataPtr())[i], -1.25f); }
    }
    auto view = tensor->View({4});
    CHECK(view->Dims() == std::vector<int64_t>{4});
    CHECK_EQ(view->DataPtr(), tensor->DataPtr());
    std::cout << "PASS: FP16/BF16 Fill, Cast round trips, and zero-copy View" << std::endl;

    auto u8 = std::make_shared<Tensor>(std::vector<int64_t>{2, 4}, DataType::kUINT8, device);
    u8->Fill(uint8_t{1});
    auto u8_bool = std::make_shared<Tensor>(u8->To(DataType::kBOOL));
    auto u8_back = std::make_shared<Tensor>(u8_bool->To(DataType::kUINT8));
    auto u8_slice = u8_back->Slice(1, 1, 3)->To(Device());
    CHECK(u8_slice.Dims() == (std::vector<int64_t>{2, 2}));
    for (size_t i = 0; i < 4; ++i) {
        CHECK_EQ(static_cast<const uint8_t *>(u8_slice.DataPtr())[i], uint8_t{1});
    }
    std::cout << "PASS: UINT8 Fill, BOOL Cast round trip, and Slice" << std::endl;
}
