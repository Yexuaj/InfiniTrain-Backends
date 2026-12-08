#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "example/llama3/config.h"
#include "example/qwen3/config.h"
#include "infini_train/include/autocast.h"
#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/common/hook.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/functional.h"
#include "infini_train/include/nn/init.h"
#include "infini_train/include/nn/modules/activations.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/nn/modules/normalization.h"
#include "infini_train/include/nn/modules/transformer/mlp.h"
#include "infini_train/include/nn/modules/transformer/transformer.h"
#include "infini_train/include/nn/modules/transformer/utils.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/utils.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

namespace {
using namespace infini_train;
using Shape = std::vector<int64_t>;
using TensorPtr = std::shared_ptr<Tensor>;
using Tensors = std::vector<TensorPtr>;
namespace F = infini_train::nn::function;

constexpr std::array kFloatDtypes{DataType::kFLOAT32, DataType::kBFLOAT16};

float Quantize(float value, DataType dtype) {
    return dtype == DataType::kBFLOAT16 ? static_cast<float>(BF16(value)) : value;
}

TensorPtr MakeTensor(Device device, DataType dtype, const Shape &shape, std::span<const float> values) {
    Tensor cpu(shape, dtype);
    CHECK_EQ(cpu.NumElements(), values.size());
    if (dtype == DataType::kFLOAT32) {
        std::copy(values.begin(), values.end(), static_cast<float *>(cpu.DataPtr()));
    } else {
        CHECK(dtype == DataType::kBFLOAT16);
        std::transform(values.begin(), values.end(), static_cast<BF16 *>(cpu.DataPtr()),
                       [](float value) { return BF16(value); });
    }
    return std::make_shared<Tensor>(cpu.To(device));
}

std::vector<float> Values(Tensor &tensor) {
    auto cpu = tensor.To(Device());
    std::vector<float> result(cpu.NumElements());
    if (cpu.Dtype() == DataType::kFLOAT32) {
        std::copy_n(static_cast<const float *>(cpu.DataPtr()), result.size(), result.begin());
    } else {
        CHECK(cpu.Dtype() == DataType::kBFLOAT16);
        std::transform(static_cast<const BF16 *>(cpu.DataPtr()),
                       static_cast<const BF16 *>(cpu.DataPtr()) + result.size(), result.begin(),
                       [](BF16 value) { return static_cast<float>(value); });
    }
    return result;
}

void Check(std::string_view name, const TensorPtr &tensor, Device device, DataType dtype, const Shape &shape,
           std::span<const float> expected, bool exact = false, bool exact_zeros = true, bool bf16_tolerance = false) {
    CHECK(tensor && tensor->GetDevice() == device && tensor->Dtype() == dtype && tensor->Dims() == shape)
        << name << " metadata mismatch";
    CHECK_EQ(tensor->NumElements(), expected.size()) << name;
    const auto actual = Values(*tensor);
    const bool low_precision = dtype == DataType::kBFLOAT16 || bf16_tolerance;
    const auto atol = low_precision ? 2e-2f : 1e-5f;
    const auto rtol = low_precision ? 2e-2f : 1e-4f;
    float max_abs = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const auto ref = expected[i];
        if (std::isnan(ref)) {
            CHECK(std::isnan(actual[i])) << name << " index " << i << " value " << actual[i];
        } else if (exact || !std::isfinite(ref) || (exact_zeros && ref == 0.0f)) {
            CHECK_EQ(actual[i], ref) << name << " index " << i;
        } else {
            const auto error = std::abs(actual[i] - ref);
            CHECK_LE(error, atol + rtol * std::abs(ref))
                << name << " index " << i << " actual " << actual[i] << " ref " << ref;
            max_abs = std::max(max_abs, error);
        }
    }
    std::cout << "PASS " << name << " " << kDataTypeToDesc.at(dtype) << " n=" << actual.size() << " max_abs=" << max_abs
              << std::endl;
}

void CheckRsqrt(Device device) {
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const std::array input{0.25f, 1.25f, 4.0f, 0.0f, -0.0f, -1.0f, inf, -inf, nan};
    const std::array upstream{0.5f, -0.75f, 1.25f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f};
    const Shape dims{static_cast<int64_t>(input.size())};
    for (auto dtype : kFloatDtypes) {
        auto x = MakeTensor(device, dtype, dims, input)->RequiresGrad();
        auto dy = MakeTensor(device, dtype, dims, upstream);
        auto y = F::Rsqrt(x);
        y->Backward(dy);
        std::vector<float> forward, backward;
        for (size_t index = 0; index < input.size(); ++index) {
            const auto value = Quantize(input[index], dtype);
            const auto root = 1.0f / std::sqrt(value);
            forward.push_back(root);
            backward.push_back(upstream[index] * (-0.5f * ((1.0f / value) * root)));
        }
        Check("Rsqrt forward including non-finites", y, device, dtype, dims, forward);
        Check("Rsqrt backward including non-finites", x->grad(), device, dtype, dims, backward);
        CHECK(!std::signbit(Values(*y)[6]));
        CHECK(!std::signbit(Values(*x->grad())[6]));
        auto mixed_dy = MakeTensor(device, DataType::kFLOAT32, dims, upstream);
        auto mixed = Dispatcher::Instance().Call<TensorPtr>({device.type(), "RsqrtBackward"}, mixed_dy, x);
        Check("Rsqrt mixed backward", mixed, device, DataType::kFLOAT32, dims, backward);
    }

    const Shape dims_rms{2, 3, 8};
    std::array<float, 48> data, seed;
    std::array<float, 8> weight;
    for (size_t index = 0; index < data.size(); ++index) {
        data[index] = static_cast<float>(static_cast<int>(index * 3 % 29) - 13) / 8;
        seed[index] = static_cast<float>(static_cast<int>(index * 5 % 17) - 8) / 16;
    }
    for (size_t index = 0; index < weight.size(); ++index) { weight[index] = 0.75f + static_cast<float>(index) / 16; }
    for (float eps : {1e-5f, 1e-6f}) {
        auto run = [&](Device where) {
            auto layer = std::make_shared<nn::RMSNorm>(8, eps);
            layer->To(where);
            auto w = layer->parameter(nn::RMSNorm::kParamWeightName);
            w->CopyFrom(MakeTensor(where, DataType::kFLOAT32, {8}, weight));
            auto leaf = MakeTensor(where, DataType::kFLOAT32, dims_rms, data)->RequiresGrad();
            auto y = (*layer)({leaf})[0];
            y->Backward(MakeTensor(where, DataType::kFLOAT32, dims_rms, seed));
            return Tensors{y, leaf->grad(), w->grad()};
        };
        auto cpu = run(Device());
        auto npu = run(device);
        Check("RMSNorm forward", npu[0], device, DataType::kFLOAT32, dims_rms, Values(*cpu[0]));
        Check("RMSNorm input gradient", npu[1], device, DataType::kFLOAT32, dims_rms, Values(*cpu[1]));
        Check("RMSNorm weight gradient", npu[2], device, DataType::kFLOAT32, {8}, Values(*cpu[2]));
    }
}

void CheckSwiGLU(Device device) {
    const Shape input_dims{2, 8}, output_dims{2, 4};
    const std::array input{-2.0f, -0.25f, 0.0f,  2.0f,  0.7f,  -1.4f, 2.0f, 0.3f,
                           0.5f,  1.2f,   -3.0f, -2.0f, -0.2f, -1.1f, 0.5f, 0.8f};
    const std::array seed{0.25f, -0.5f, 0.125f, -1.0f, -0.25f, 0.5f, 0.75f, 1.5f};
    const auto inf = std::numeric_limits<float>::infinity();
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const std::array edge_input{0.0f, -0.0f, inf,  -inf, nan,  1.0f, 1.0f, -1.0f,
                                1.0f, 1.0f,  1.0f, 1.0f, 1.0f, inf,  nan,  -inf};
    auto swiglu = std::make_shared<nn::SwiGLU>();
    for (auto dtype : kFloatDtypes) {
        auto x = MakeTensor(device, dtype, input_dims, input)->RequiresGrad();
        auto output = (*swiglu)({x})[0];
        for (auto gradient_dtype : kFloatDtypes) {
            std::array<float, 8> y{};
            std::array<float, 16> dx{};
            for (size_t index = 0; index < seed.size(); ++index) {
                const auto gate_index = index / 4 * 8 + index % 4;
                const auto gate = Quantize(input[gate_index], dtype);
                const auto up = Quantize(input[gate_index + 4], dtype);
                const auto dy = Quantize(seed[index], gradient_dtype);
                const auto sigmoid = 1.0f / (1.0f + std::exp(-gate));
                y[index] = gate * sigmoid * up;
                dx[gate_index] = dy * up * sigmoid * (1 + gate * (1 - sigmoid));
                dx[gate_index + 4] = dy * gate * sigmoid;
            }

            const auto dy = MakeTensor(device, gradient_dtype, output_dims, seed);
            const auto result_dtype = PromoteDataTypes(dtype, gradient_dtype);
            if (dtype == gradient_dtype) {
                output->Backward(dy);
                Check("SwiGLU forward gate/up", output, device, dtype, output_dims, y);
                Check("SwiGLU backward gate/up", x->grad(), device, dtype, input_dims, dx);
            } else {
                auto grad = Dispatcher::Instance().Call<TensorPtr>({device.type(), "SwiGLUBackward"}, x, dy);
                Check("SwiGLU backward mixed", grad, device, result_dtype, input_dims, dx);
            }
        }
        auto edge_x = MakeTensor(device, dtype, {1, 16}, edge_input)->RequiresGrad();
        auto edge = (*swiglu)({edge_x})[0];
        edge->Backward(MakeTensor(device, dtype, {1, 8}, seed));
        auto edge_values = Values(*edge);
        CHECK_EQ(edge_values[0], 0.0f);
        CHECK_EQ(edge_values[1], 0.0f);
        CHECK(std::isnan(edge_values[4]) && std::isnan(edge_values[6]));
        std::cout << "SWIGLU_EDGE " << kDataTypeToDesc.at(dtype);
        for (auto value : edge_values) { std::cout << " " << value; }
        std::cout << " | dx";
        for (auto value : Values(*edge_x->grad())) { std::cout << " " << value; }
        std::cout << std::endl;

        auto empty = std::make_shared<Tensor>(Shape{2, 0, 8}, dtype, device)->RequiresGrad();
        auto output_empty = (*swiglu)({empty})[0];
        Check("SwiGLU empty", output_empty, device, dtype, {2, 0, 4}, {});
        output_empty->Backward(std::make_shared<Tensor>(Shape{2, 0, 4}, dtype, device));
        Check("SwiGLU empty gradient", empty->grad(), device, dtype, {2, 0, 8}, {});
    }
}

void CheckStack(Device device) {
    for (auto dtype : kFloatDtypes) {
        const std::array left{1.0f, 2.0f, -3.0f, 4.0f};
        const std::array right{-1.0f, 0.5f, 3.0f, 7.0f};
        const std::array expected{1.0f, -1.0f, 2.0f, 0.5f, -3.0f, 3.0f, 4.0f, 7.0f};
        const std::array seed{0.25f, -0.5f, 0.75f, -1.0f, 1.25f, -1.5f, 1.75f, -2.0f};
        const std::array grad_left{0.25f, 0.75f, 1.25f, 1.75f};
        const std::array grad_right{-0.5f, -1.0f, -1.5f, -2.0f};
        auto a = MakeTensor(device, dtype, {2, 2}, left)->RequiresGrad();
        auto b = MakeTensor(device, dtype, {2, 2}, right)->RequiresGrad();
        auto stacked = F::Stack({a, b}, -1);
        stacked->Backward(MakeTensor(device, dtype, {2, 2, 2}, seed));
        Check("Stack interleaved forward", stacked, device, dtype, {2, 2, 2}, expected, true);
        Check("Stack backward first input", a->grad(), device, dtype, {2, 2}, grad_left, true);
        Check("Stack backward second input", b->grad(), device, dtype, {2, 2}, grad_right, true);

        const std::array scalar_a{2.0f}, scalar_b{-4.0f};
        const std::array scalars{scalar_a[0], scalar_b[0]};
        auto u = MakeTensor(device, dtype, {}, scalar_a)->RequiresGrad();
        auto v = MakeTensor(device, dtype, {}, scalar_b)->RequiresGrad();
        auto packed = F::Stack({u, v}, 0);
        packed->Backward(MakeTensor(device, dtype, {2}, scalars));
        Check("Stack scalar forward", packed, device, dtype, {2}, scalars, true);
        Check("Stack scalar backward", u->grad(), device, dtype, {}, scalar_a, true);
        auto empty = std::make_shared<Tensor>(Shape{0, 2}, dtype, device)->RequiresGrad();
        auto stacked_empty = F::Stack({empty, empty}, 1);
        Check("Stack empty forward", stacked_empty, device, dtype, {0, 2, 2}, {});
        stacked_empty->Backward(std::make_shared<Tensor>(Shape{0, 2, 2}, dtype, device));
        Check("Stack empty backward", empty->grad(), device, dtype, {0, 2}, {});
    }
}

void CheckRope(Device device) {
    constexpr int dim = 32, positions = 64;
    for (float theta : {500000.0f, 1000000.0f}) {
        TensorPtr freq;
        {
            autograd::NoGradGuard no_grad;
            freq = PrecomputeFreqsCis(dim, positions, theta, false, device);
        }
        std::vector<float> reference;
        for (int position = 0; position < positions; ++position) {
            for (int channel = 0; channel < dim; channel += 2) {
                const float angle = static_cast<float>(position) / std::pow(theta, static_cast<float>(channel) / dim);
                reference.push_back(std::cos(angle));
                reference.push_back(std::sin(angle));
            }
        }
        Check("RoPE frequencies at actual upstream entry", freq, device, DataType::kFLOAT32, {positions, dim / 2, 2},
              reference);
    }

    const Shape q_dims{2, 3, 4, 8}, k_dims{2, 3, 1, 8};
    auto rotate = [&](Device where, bool interleaved) {
        auto freq = PrecomputeFreqsCis(8, 3, 1000000.0f, false, where);
        const auto input = [&](const Shape &shape, int modulus) {
            std::vector<float> values(
                std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>()));
            for (size_t index = 0; index < values.size(); ++index) {
                values[index] = static_cast<float>(static_cast<int>(index * 5 % modulus) - 6) / 8;
            }
            return MakeTensor(where, DataType::kFLOAT32, shape, values);
        };
        auto q = input(q_dims, 17)->RequiresGrad();
        auto k = input(k_dims, 19)->RequiresGrad();
        auto [q_rotated, k_rotated] = ApplyRotaryEmbedding(q, k, freq, interleaved);
        q_rotated->Backward(input(q_dims, 13));
        k_rotated->Backward(input(k_dims, 11));
        return Tensors{q_rotated, k_rotated, q->grad(), k->grad()};
    };

    for (bool interleaved : {true, false}) {
        auto cpu = rotate(Device(), interleaved);
        auto npu = rotate(device, interleaved);
        for (size_t index = 0; index < npu.size(); ++index) {
            Check(interleaved ? "RoPE interleaved Q/K and gradients" : "RoPE half-split Q/K and gradients", npu[index],
                  device, DataType::kFLOAT32, index % 2 == 0 ? q_dims : k_dims, Values(*cpu[index]));
        }
    }
}

void CheckMask(Device device) {
    constexpr int n = 4;
    std::array<float, n * n> exact_mask{};
    for (int row = 0; row < n; ++row) {
        for (int col = row + 1; col < n; ++col) { exact_mask[row * n + col] = 1; }
    }
    auto ones = F::Ones({n, n});
    auto expected_mask = F::Triu(ones, 1)->View({1, 1, n, n});
    auto mask = F::Triu(std::make_shared<Tensor>(ones->To(device)), 1)->View({1, 1, n, n});
    Check("Triu diagonal=1", mask, device, DataType::kFLOAT32, {1, 1, n, n}, exact_mask, true);
    const Shape scores_dims{2, 2, n, n};
    std::array<float, 64> score, seed;
    for (size_t i = 0; i < score.size(); ++i) {
        score[i] = static_cast<float>(static_cast<int>(i * 3 % 23) - 11) / 8;
        seed[i] = static_cast<float>(static_cast<int>(i * 5 % 19) - 9) / 8;
    }
    auto attention = [&](Device where, const TensorPtr &attention_mask, DataType dtype) {
        auto x = MakeTensor(where, dtype, scores_dims, score)->RequiresGrad();
        auto masked = x->MaskedFill(attention_mask, std::numeric_limits<float>::lowest());
        auto y = F::Softmax(masked, -1);
        y->Backward(MakeTensor(where, dtype, scores_dims, seed));
        return Tensors{y, x->grad(), masked};
    };
    auto cpu = attention(Device(), expected_mask, DataType::kFLOAT32);
    for (auto dtype : kFloatDtypes) {
        auto result = attention(device, mask, dtype);
        Check("Causal attention masked softmax", result[0], device, dtype, scores_dims, Values(*cpu[0]));
        Check("Causal attention masked gradient", result[1], device, dtype, scores_dims, Values(*cpu[1]), false, false);
        const auto dx = Values(*result[1]);
        for (size_t i = 0; i < dx.size(); ++i) {
            if (exact_mask[i % exact_mask.size()] == 1) {
                CHECK_EQ(dx[i], 0.0f);
            }
        }
        const auto masked = Values(*result[2]);
        for (size_t i = 0; i < masked.size(); ++i) {
            if (exact_mask[i % exact_mask.size()] == 1) {
                CHECK_EQ(masked[i], Quantize(std::numeric_limits<float>::lowest(), dtype));
            }
        }
        std::cout << "MASK " << kDataTypeToDesc.at(dtype) << " masked_value=" << masked[1] << std::endl;
    }
}

void CheckRepeat(Device device) {
    const Shape original{2, 3, 2, 1, 8}, expanded{2, 3, 2, 4, 8};
    std::vector<float> values(96), seed(384), reference(384), gradient(96);
    for (size_t index = 0; index < values.size(); ++index) {
        values[index] = static_cast<float>(static_cast<int>(index % 41) - 19) / 8;
        for (size_t copy = 0; copy < 4; ++copy) {
            const auto target = (index / 8 * 4 + copy) * 8 + index % 8;
            reference[target] = values[index];
            seed[target] = static_cast<float>(static_cast<int>((target * 5) % 31) - 15) / 16;
            gradient[index] += seed[target];
        }
    }
    for (auto dtype : kFloatDtypes) {
        auto x = MakeTensor(device, dtype, original, values)->RequiresGrad();
        auto repeated = x->RepeatInterleave(4, -2);
        repeated->Backward(MakeTensor(device, dtype, expanded, seed));
        Check("GQA RepeatKV layout", repeated, device, dtype, expanded, reference, true);
        Check("GQA four gradient contributions", x->grad(), device, dtype, original, gradient, true);
        auto identity_input = MakeTensor(device, dtype, original, values)->RequiresGrad();
        auto identity = identity_input->RepeatInterleave(1, 3);
        identity->Backward(MakeTensor(device, dtype, original, values));
        Check("RepeatInterleave repeat=1 forward", identity, device, dtype, original, values, true);
        Check("RepeatInterleave repeat=1 backward", identity_input->grad(), device, dtype, original, values, true);
        CHECK_NE(identity->DataPtr(), identity_input->DataPtr());

        auto empty = std::make_shared<Tensor>(Shape{3, 0, 2}, dtype, device)->RequiresGrad();
        auto empty_repeat = empty->RepeatInterleave(4, 1);
        empty_repeat->Backward(std::make_shared<Tensor>(Shape{3, 0, 2}, dtype, device));
        Check("RepeatInterleave empty axis", empty_repeat, device, dtype, {3, 0, 2}, {});
        Check("RepeatInterleave empty backward", empty->grad(), device, dtype, {3, 0, 2}, {});
    }

    constexpr std::array<int64_t, 4> indices{int64_t{1} << 45, -7, 123, (int64_t{1} << 47) + 3};
    Tensor cpu({4, 1}, DataType::kINT64);
    std::copy(indices.begin(), indices.end(), static_cast<int64_t *>(cpu.DataPtr()));
    auto expanded_indices = std::make_shared<Tensor>(cpu.To(device))->RepeatInterleave(8, 1);
    CHECK(expanded_indices->Dims() == Shape({4, 8}) && expanded_indices->Dtype() == DataType::kINT64
          && expanded_indices->GetDevice() == device);
    auto readback = expanded_indices->To(Device());
    const auto *actual = static_cast<int64_t *>(readback.DataPtr());
    for (size_t i = 0; i < readback.NumElements(); ++i) { CHECK_EQ(actual[i], indices[i / 8]); }
    std::cout << "PASS RepeatInterleave INT64 values and order" << std::endl;
}

class TestTransformerChunk : public nn::TransformerChunk {
public:
    using nn::TransformerChunk::TransformerChunk;

    TensorPtr Cache() const {
        const auto entry = buffers_.find(kFreqsCisName);
        return entry == buffers_.end() ? nullptr : entry->second;
    }
};

void CheckChunk(Device device) {
    const Shape shape{2, 16, 128};
    std::vector<float> input(4096), seeds(4096);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i * 7 % 29) - 14) / 32;
        seeds[i] = static_cast<float>(static_cast<int>(i * 11 % 23) - 11) / 16;
    }

    for (const bool interleaved : {true, false}) {
        nn::TransformerConfig config{.block_size = 32,
                                     .vocab_size = 256,
                                     .original_vocab_size = 256,
                                     .n_layer = 1,
                                     .n_head = 4,
                                     .n_kv_head = 1,
                                     .n_embd = 128,
                                     .position_embedding_type = nn::PositionEmbeddingType::kRoPE,
                                     .activation_type = nn::MLPType::kSwiGLU,
                                     .norm_type = nn::NormType::kRMSNorm,
                                     .add_bias_linear = false,
                                     .tie_weights = false,
                                     .ffn_hidden_size = 256,
                                     .rope_theta = interleaved ? 500000.0f : 1000000.0f,
                                     .rotary_interleaved = interleaved,
                                     .norm_eps = interleaved ? 1e-5f : 1e-6f,
                                     .qk_layernorm = !interleaved};
        auto run = [&](Device where, DataType compute_dtype) {
            const auto autocast = where.IsCPU() ? DataType::kFLOAT32 : compute_dtype;
            auto chunk = std::make_shared<TestTransformerChunk>(config, 0, 1);
            chunk->To(where);
            auto params = chunk->NamedParameters();
            std::ranges::sort(params, [](const auto &a, const auto &b) { return a.first < b.first; });
            for (size_t p = 0; p < params.size(); ++p) {
                const auto &weight = params[p].second;
                std::vector<float> values(weight->NumElements());
                for (size_t j = 0; j < values.size(); ++j) {
                    const float offset = weight->Dims().size() == 1 ? 1.0f : 0.0f;
                    values[j] = offset + static_cast<float>(static_cast<int>((17 * j + 13 * p) % 127) - 63) / 4096;
                }
                weight->CopyFrom(MakeTensor(where, DataType::kFLOAT32, weight->Dims(), values));
            }

            Tensors out;
            TensorPtr cached;
            for (int step = 0; step < 2; ++step) {
                auto leaf = MakeTensor(where, DataType::kFLOAT32, shape, input)->RequiresGrad();
                auto seed = MakeTensor(where, DataType::kFLOAT32, shape, seeds);
                for (const auto &[name, weight] : params) { weight->ZeroGrad(); }
                auto *runtime = core::GetDeviceGuardImpl(where.type());
                auto *stream = runtime->GetStream(where);
                runtime->SynchronizeStream(stream);
                AutocastGuard cast(where.type(), autocast);
                const auto variant = interleaved ? "interleaved" : "half";
                if (!where.IsCPU()) {
                    std::cout << "BEGIN ChunkForward-" << variant << " " << kDataTypeToDesc.at(autocast)
                              << (step == 0 ? " cold" : " steady") << std::endl;
                }
                const auto begin = std::chrono::steady_clock::now();
                auto y = (*chunk)({leaf})[0];
                runtime->SynchronizeStream(stream);
                if (!where.IsCPU()) {
                    std::cout << "END" << std::endl;
                    const auto us
                        = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
                    const auto [active, reserved] = runtime->GetMemPoolPeakMB(where);
                    std::cout << "CHUNK " << variant << " " << kDataTypeToDesc.at(autocast) << " step=" << step + 1
                              << " forward_us=" << us << " active_mib=" << active << " reserved_mib=" << reserved
                              << std::endl;
                }
                y->Backward(seed);
                CHECK(chunk->Cache() && chunk->Cache()->Dims() == Shape({64, 16, 2})
                      && chunk->Cache()->Dtype() == DataType::kFLOAT32 && chunk->Cache()->GetDevice() == where);
                if (step == 0) {
                    cached = chunk->Cache();
                } else {
                    CHECK_EQ(cached.get(), chunk->Cache().get()) << "RoPE cache must be reused";
                }
                out.push_back(y);
                out.push_back(leaf->grad());
                for (const auto &[name, weight] : params) {
                    CHECK(weight->grad()) << name;
                    out.push_back(weight->grad());
                }
            }
            return out;
        };

        const auto reference = run(Device(), DataType::kFLOAT32);
        for (auto dtype : kFloatDtypes) {
            const auto output = run(device, dtype);
            CHECK_EQ(output.size(), reference.size());
            for (size_t i = 0; i < output.size(); ++i) {
                Check(interleaved ? "Chunk interleaved" : "Chunk half-split Q/K RMSNorm", output[i], device,
                      DataType::kFLOAT32, reference[i]->Dims(), Values(*reference[i]), false, false,
                      dtype == DataType::kBFLOAT16);
            }
        }
    }
}

template <typename Run>
void Measure(Device device, std::string_view name, DataType dtype, std::string_view shape, size_t temporary_bytes,
             Run run) {
    auto *runtime = core::GetDeviceGuardImpl(device.type());
    auto *stream = runtime->GetStream(device);
    auto sync = [&] { runtime->SynchronizeStream(stream); };
    constexpr size_t warmups = 5, samples = 20;
    sync();
    std::cout << "BEGIN " << name << " " << kDataTypeToDesc.at(dtype) << " warmup" << std::endl;
    for (size_t i = 0; i < warmups; ++i) {
        const auto output = run();
        sync();
    }
    std::cout << "END" << std::endl;

    runtime->ResetMemPoolHighWatermarks(device);
    std::array<double, samples> times{};
    size_t output_bytes = 0;
    std::cout << "BEGIN " << name << " " << kDataTypeToDesc.at(dtype) << " steady" << std::endl;
    for (size_t i = 0; i < samples; ++i) {
        const auto begin = std::chrono::steady_clock::now();
        const auto output = run();
        sync();
        times[i] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
        output_bytes = 0;
        for (const auto &tensor : output) { output_bytes += tensor->SizeInBytes(); }
    }
    std::cout << "END" << std::endl;

    std::ranges::sort(times);
    const auto [active, reserved] = runtime->GetMemPoolPeakMB(device);
    std::cout << "BENCH " << name << " dtype=" << kDataTypeToDesc.at(dtype) << " shape=" << shape
              << " median_us=" << (times[9] + times[10]) / 2 << " p95_us=" << times[18]
              << " output_bytes=" << output_bytes << " temporary_bytes=" << temporary_bytes << " active_mib=" << active
              << " reserved_mib=" << reserved << " warmups=" << warmups << " samples=" << samples << std::endl;
}

void Benchmark(Device device) {
    const auto fill = [&](const Shape &shape, DataType dtype, float value) {
        auto tensor = std::make_shared<Tensor>(shape, dtype, device);
        tensor->Fill(value);
        return tensor;
    };
    const auto key = [&](const char *name) { return std::make_pair(device.type(), name); };
    auto &dispatcher = Dispatcher::Instance();
    for (auto dtype : kFloatDtypes) {
        const auto bytes = kDataTypeToSize.at(dtype);
        auto x = fill({16, 128, 512}, dtype, 1.5f);
        auto dy = fill({16, 128, 512}, dtype, 0.25f);
        Measure(device, "RsqrtForward", dtype, "16x128x512", 0, [&] { return Tensors{F::Rsqrt(x)}; });
        Measure(device, "RsqrtBackward", dtype, "16x128x512", 4 * x->SizeInBytes(),
                [&] { return Tensors{dispatcher.Call<TensorPtr>(key("RsqrtBackward"), dy, x)}; });

        auto packed = fill({8, 128, 1024}, dtype, 0.75f);
        auto seed = fill({8, 128, 512}, dtype, 0.5f);
        auto activation = std::make_shared<nn::SwiGLU>();
        Measure(device, "SwiGLUForward", dtype, "8x128x1024", 0, [&] { return (*activation)({packed}); });
        Measure(device, "SwiGLUBackward", dtype, "8x128x1024", 0,
                [&] { return Tensors{dispatcher.Call<TensorPtr>(key("SwiGLUBackward"), packed, seed)}; });

        auto other = fill({8, 128, 512}, dtype, -1.0f);
        const Shape stack_input{8, 128, 512};
        auto stack_grad = fill({8, 128, 512, 2}, dtype, 0.5f);
        Measure(device, "StackForward", dtype, "2*8x128x512", 0, [&] { return Tensors{F::Stack({seed, other}, -1)}; });
        Measure(device, "StackBackward", dtype, "8x128x512x2", 0,
                [&] { return dispatcher.Call<Tensors>(key("StackBackward"), stack_input, int64_t{-1}, stack_grad); });

        const Shape repeat_input{8, 128, 4, 1, 64};
        auto kv = fill(repeat_input, dtype, 0.5f);
        auto kv_grad = fill({8, 128, 4, 4, 64}, dtype, -0.25f);
        Measure(device, "RepeatInterleaveForward", dtype, "8x128x4x1x64,r=4", 0,
                [&] { return Tensors{kv->RepeatInterleave(4, 3)}; });
        Measure(device, "RepeatInterleaveBackward", dtype, "8x128x4x4x64", 0, [&] {
            return Tensors{
                dispatcher.Call<TensorPtr>(key("RepeatInterleaveBackward"), kv_grad, repeat_input, int64_t{3})};
        });

        auto mask = fill({1024, 1024}, dtype, 1.0f);
        Measure(device, "TriuForward", dtype, "1024x1024", 0, [&] { return Tensors{F::Triu(mask, 1)}; });
        CHECK_EQ(kv_grad->SizeInBytes(), 1048576 * bytes);
    }
    auto a = fill({2048}, DataType::kFLOAT32, 0.5f);
    auto b = fill({512}, DataType::kFLOAT32, 0.25f);
    Measure(device, "OuterForward", DataType::kFLOAT32, "2048*512", 0, [&] { return Tensors{a->Outer(b)}; });
}
nn::TransformerConfig DenseConfig(bool qwen) {
    auto config = qwen ? qwen3::Qwen3Config() : llama3::LLaMA3Config();
    config.block_size = 32;
    config.vocab_size = 256;
    config.original_vocab_size = 256;
    config.n_layer = 1;
    config.n_head = 4;
    config.n_kv_head = 1;
    config.n_embd = 128;
    config.ffn_hidden_size = 256;
    if (qwen) {
        qwen3::SanitizeQwen3Config(config);
    } else {
        llama3::SanitizeLLaMA3Config(config);
    }
    return config;
}

using DenseReference = std::map<std::string, std::vector<float>>;

void CheckDenseTraining(Device device, bool qwen, DataType compute_dtype) {
    const auto config = DenseConfig(qwen);
    const auto bf16 = compute_dtype == DataType::kBFLOAT16;
    const Shape token_shape{2, 16}, hidden_shape{2, 16, 128};
    Tensor tokens(token_shape, DataType::kINT64), labels(token_shape, DataType::kINT64);
    for (size_t i = 0; i < tokens.NumElements(); ++i) {
        static_cast<int64_t *>(tokens.DataPtr())[i] = (19 * i + 7) % 256;
        static_cast<int64_t *>(labels.DataPtr())[i] = (19 * (i + 1) + 7) % 256;
    }

    DenseReference reference;
    auto train = [&](Device where, size_t warmups, size_t samples) {
        const auto cpu = where.IsCPU();
        const auto low_dtype = cpu ? DataType::kFLOAT32 : compute_dtype;
        auto model = std::make_shared<nn::TransformerModel>(config);
        auto parameters = model->NamedParameters();
        for (size_t p = 0; p < parameters.size(); ++p) {
            auto &weight = parameters[p].second;
            auto *data = static_cast<float *>(weight->DataPtr());
            for (size_t j = 0; j < weight->NumElements(); ++j) {
                const float offset = weight->Dims().size() == 1 ? 1.0f : 0.0f;
                data[j] = offset + static_cast<float>(static_cast<int>((17 * j + 13 * p) % 127) - 63) / 4096;
            }
            if (cpu && bf16 && weight->Dims().size() == 2) {
                // Linear operands and the source of the input activations use the existing CPU cast.
                // The dyadic fixture makes this round trip exact, including for the master parameters.
                auto rounded = std::make_shared<Tensor>(weight->To(DataType::kBFLOAT16));
                auto quantized = rounded->To(DataType::kFLOAT32);
                CHECK_EQ(std::memcmp(weight->DataPtr(), quantized.DataPtr(), weight->SizeInBytes()), 0);
                weight->CopyFrom(quantized);
            }
        }
        model->To(where);
        parameters = model->NamedParameters();
        optimizers::Adam optimizer(parameters, 1e-4f);
        auto loss_fn = std::make_shared<nn::CrossEntropyLoss>();
        auto x = std::make_shared<Tensor>(tokens.To(where));
        auto y = std::make_shared<Tensor>(labels.To(where));
        CHECK(x->Dtype() == DataType::kINT64 && y->Dtype() == DataType::kINT64);

        auto &body = model->mutable_module("transformer");
        auto &layer = body->mutable_module("h")->mutable_module("0");
        auto &attention = layer->mutable_module("attn");
        auto &mlp = layer->mutable_module("mlp");
        const auto &embed = body->module("wte").parameter("weight");
        const auto &head = model->module("lm_head").parameter("weight");
        CHECK_NE(embed->DataPtr(), head->DataPtr());

        std::map<std::string, TensorPtr> forward;
        std::vector<std::shared_ptr<HookHandle>> hooks;
        hooks.push_back(attention->RegisterForwardPreHook([&](auto *, const auto &input) {
            forward["rope"] = input.at(1);
            forward["mask"] = input.at(3);
        }));
        const auto watch = [&](const std::string &name, const std::shared_ptr<nn::Module> &module) {
            hooks.push_back(module->RegisterForwardPostHook([&, name](auto *, const auto &input, const auto &output) {
                if (name == "q_norm" || name == "k_norm") {
                    CHECK(input.at(0)->Dtype() == low_dtype);
                }
                forward[name] = output.at(0);
            }));
        };
        watch("embedding", body->mutable_module("wte"));
        watch("attention", attention);
        watch("qkv", attention->mutable_module("c_attn"));
        watch("mlp", mlp);
        watch("swiglu", mlp->mutable_module("swiglu"));
        if (qwen) {
            watch("q_norm", attention->mutable_module("q_norm"));
            watch("k_norm", attention->mutable_module("k_norm"));
        }

        auto *runtime = core::GetDeviceGuardImpl(where.type());
        auto *stream = runtime->GetStream(where);
        const auto check = [&](const std::string &name, const TensorPtr &tensor, DataType dtype, const Shape &shape) {
            CHECK(tensor && tensor->Dtype() == dtype && tensor->GetDevice() == where && tensor->Dims() == shape)
                << name;
            if (cpu) {
                reference.emplace(name, Values(*tensor));
            } else {
                ::Check(name, tensor, where, dtype, shape, reference.at(name), false, false, bf16);
            }
        };

        std::map<std::string, std::vector<float>> initial;
        for (const auto &[name, weight] : parameters) { initial.emplace(name, Values(*weight)); }

        std::vector<double> timings;
        runtime->SynchronizeStream(stream);
        for (size_t step = 0; step <= warmups + samples; ++step) {
            const bool measure_trace = !cpu && step <= 1;
            if (measure_trace) {
                std::cout << "BEGIN DenseStep " << (step == 0 ? "cold" : "hot") << std::endl;
            }
            const auto begin = std::chrono::steady_clock::now();
            optimizer.ZeroGrad();
            TensorPtr logits;
            TensorPtr loss;
            {
                AutocastGuard autocast(where.type(), low_dtype);
                logits = (*model)({x})[0];
                loss = (*loss_fn)({logits, y})[0];
                loss->Backward();
            }
            nn::parallel::FinalizeModelGrads({model});
            optimizer.Step();
            runtime->SynchronizeStream(stream);
            const auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
            if (measure_trace) {
                std::cout << "END" << std::endl;
            }

            const auto loss_value = Values(*loss).at(0);
            CHECK(std::isfinite(loss_value));
            if (!cpu) {
                const auto [active, reserved] = runtime->GetMemPoolPeakMB(where);
                std::cout << "TRAIN step=" << step + 1 << " loss=" << loss_value << " complete_us=" << us
                          << " active_mib=" << active << " reserved_mib=" << reserved << std::endl;
            } else {
                std::cout << "CPU_REFERENCE loss=" << loss_value << std::endl;
            }
            if (step > warmups) {
                timings.push_back(us);
            }
            if (step != 0) {
                continue;
            }

            check("rope", forward.at("rope"), DataType::kFLOAT32, {16, 16, 2});
            const auto &mask = forward.at("mask");
            CHECK(mask->Dims() == Shape({1, 1, 16, 16}) && mask->GetDevice() == where
                  && mask->Dtype() == DataType::kFLOAT32);
            const auto mask_values = Values(*mask);
            for (size_t i = 0; i < mask_values.size(); ++i) { CHECK_EQ(mask_values[i], i % 16 > i / 16 ? 1.0f : 0.0f); }
            check("embedding", forward.at("embedding"), DataType::kFLOAT32, hidden_shape);
            check("attention", forward.at("attention"), low_dtype, hidden_shape);
            check("qkv", forward.at("qkv"), low_dtype, {2, 16, 192});
            check("mlp", forward.at("mlp"), low_dtype, hidden_shape);
            check("swiglu", forward.at("swiglu"), low_dtype, {2, 16, 256});
            if (qwen) {
                check("q_norm", forward.at("q_norm"), DataType::kFLOAT32, {128, 32});
                check("k_norm", forward.at("k_norm"), DataType::kFLOAT32, {32, 32});
            }
            check("logits", logits, low_dtype, {2, 16, 256});
            check("loss", loss, DataType::kFLOAT32, {});

            bool found_qkv = false;
            for (const auto &[name, weight] : parameters) {
                CHECK(weight->grad()) << name;
                check("grad:" + name, weight->grad(), DataType::kFLOAT32, weight->Dims());
                check("updated:" + name, weight, DataType::kFLOAT32, weight->Dims());
                const auto after = Values(*weight);
                const auto &before = initial.at(name);
                double delta_sq = 0, dot = 0, ref_sq = 0;
                float max_delta = 0;
                for (size_t j = 0; j < after.size(); ++j) {
                    const auto delta = after[j] - before[j];
                    delta_sq += delta * delta;
                    max_delta = std::max(max_delta, std::abs(delta));
                    if (!cpu) {
                        const auto ref_delta = reference.at("updated:" + name)[j] - before[j];
                        dot += delta * ref_delta;
                        ref_sq += ref_delta * ref_delta;
                    }
                }
                CHECK_GT(max_delta, 0.0f) << name;
                if (!cpu) {
                    const auto cosine = dot / std::sqrt(delta_sq * ref_sq);
                    CHECK_GT(cosine, 0.9) << name;
                    std::cout << "UPDATE " << name << " max_delta=" << max_delta << " l2=" << std::sqrt(delta_sq)
                              << " reference_cosine=" << cosine << std::endl;
                }
                if (name.ends_with(".wte.weight")) {
                    const auto grad = Values(*weight->grad());
                    const auto *ids = static_cast<const int64_t *>(tokens.DataPtr());
                    for (int64_t id = 0; id < config.vocab_size; ++id) {
                        if (std::find(ids, ids + tokens.NumElements(), id) == ids + tokens.NumElements()) {
                            const auto row = grad.begin() + id * config.n_embd;
                            CHECK(std::all_of(row, row + config.n_embd, [](float value) { return value == 0.0f; }));
                        }
                    }
                }
                if (name.ends_with(".attn.c_attn.weight")) {
                    found_qkv = true;
                    constexpr std::array names{"Q", "K", "V"};
                    constexpr std::array<int64_t, 4> ranges{0, 128, 160, 192};
                    for (size_t part = 0; part < names.size(); ++part) {
                        const Shape shape{ranges[part + 1] - ranges[part], 128};
                        const auto bytes = ranges[part] * 128 * sizeof(float);
                        check(std::string("grad:qkv.") + names[part],
                              std::make_shared<Tensor>(*weight->grad(), bytes, shape), DataType::kFLOAT32, shape);
                        if (!cpu) {
                            const auto grad = Values(*std::make_shared<Tensor>(*weight->grad(), bytes, shape));
                            std::cout << "QKV " << names[part] << " grad_l2="
                                      << std::sqrt(std::inner_product(grad.begin(), grad.end(), grad.begin(), 0.0))
                                      << std::endl;
                        }
                    }
                }
            }
            CHECK(found_qkv);
            for (const auto &hook : hooks) { hook->Remove(); }
            forward.clear();
        }

        const auto state = optimizer.StateDict();
        CHECK_EQ(state.size(), parameters.size() * 2 + 1);
        CHECK_EQ(*static_cast<const int64_t *>(state.at("adam.t")->DataPtr()), 1 + warmups + samples);
        for (const auto &[name, weight] : parameters) {
            for (const auto *prefix : {"adam.m.", "adam.v."}) {
                const auto &moment = state.at(prefix + name);
                CHECK(moment->Dtype() == DataType::kFLOAT32 && moment->Dims() == weight->Dims()
                      && moment->GetDevice() == where);
            }
        }
        if (!cpu) {
            std::ranges::sort(timings);
            std::cout << "TRAIN_BENCH median_us=" << (timings[9] + timings[10]) / 2 << " p95_us=" << timings[18]
                      << " warmups=" << warmups << " samples=" << samples << std::endl;
            std::cout << "PASS FP32 master weights and Adam moments" << std::endl;
        }
    };

    std::cout << "DENSE model=" << (qwen ? "qwen3" : "llama3") << " dtype=" << kDataTypeToDesc.at(compute_dtype)
              << " B=2 T=16 C=128 H=4 Hkv=1 F=256 theta=" << config.rope_theta << " eps=" << config.norm_eps
              << " interleaved=" << config.rotary_interleaved << " qk_norm=" << config.qk_layernorm << std::endl;
    train(Device(), 0, 0);
    train(device, 5, 20);
}

void BenchmarkDenseMlp(Device device) {
    const auto config = llama3::LLaMA3Config();
    auto mlp = std::make_shared<nn::MLP>(config, /*is_expert=*/false);
    mlp->To(device);
    auto input = std::make_shared<Tensor>(Shape{4, 128, config.n_embd}, DataType::kFLOAT32, device);
    input->Fill(0.125f);
    const auto elements = int64_t{4} * 128 * config.ffn_hidden_size.value();
    autograd::NoGradGuard no_grad;
    for (auto dtype : kFloatDtypes) {
        AutocastGuard autocast(device.type(), dtype);
        const auto bytes = kDataTypeToSize.at(dtype);
        const auto activation_bytes = 3 * elements * bytes;
        size_t cast_bytes = 0;
        if (dtype == DataType::kBFLOAT16) {
            for (const auto &weight : mlp->Parameters()) { cast_bytes += weight->NumElements() * bytes; }
            cast_bytes += input->NumElements() * bytes;
        }
        std::cout << "MLP packed_bytes=" << 2 * elements * bytes << " swiglu_bytes=" << elements * bytes
                  << " cast_bytes=" << cast_bytes << std::endl;
        Measure(device, "LLaMA3MLPForward", dtype, "4x128x2048,ffn=8192", activation_bytes + cast_bytes,
                [&] { return (*mlp)({input}); });
    }
}

} // namespace

void RunTransformerSmoke(infini_train::Device device, std::string_view mode) {
    if (mode == "--transformer-llama3-fp32" || mode == "--transformer-llama3-bf16" || mode == "--transformer-qwen3-fp32"
        || mode == "--transformer-qwen3-bf16") {
        nn::parallel::global::InitAllEnv(1, 1, false, 1, 1, 1, 1);
        CheckDenseTraining(device, mode.starts_with("--transformer-qwen3"),
                           mode.ends_with("-bf16") ? DataType::kBFLOAT16 : DataType::kFLOAT32);
        return;
    }
    if (mode == "--transformer-dense-scale") {
        nn::parallel::global::InitAllEnv(1, 1, false, 1, 1, 1, 1);
        BenchmarkDenseMlp(device);
        return;
    }
    if (mode == "--transformer-rsqrt" || mode == "--transformer-chunk") {
        nn::parallel::global::InitAllEnv(1, 1, false, 1, 1, 1, 1);
    }
    if (mode == "--transformer-rsqrt") {
        CheckRsqrt(device);
    } else if (mode == "--transformer-swiglu") {
        CheckSwiGLU(device);
    } else if (mode == "--transformer-rope") {
        CheckRope(device);
    } else if (mode == "--transformer-stack") {
        CheckStack(device);
    } else if (mode == "--transformer-mask") {
        CheckMask(device);
    } else if (mode == "--transformer-repeat") {
        CheckRepeat(device);
    } else if (mode == "--transformer-chunk") {
        CheckChunk(device);
    } else if (mode == "--transformer-bench") {
        Benchmark(device);
    } else if (mode == "--transformer-bad-swiglu-shape") {
        auto x = std::make_shared<Tensor>(Shape{2, 7}, DataType::kFLOAT32, device);
        (*std::make_shared<nn::SwiGLU>())({x});
        LOG(FATAL) << "Odd packed SwiGLU shape was accepted";
    } else if (mode == "--transformer-bad-swiglu-dtype") {
        auto x = std::make_shared<Tensor>(Shape{2, 8}, DataType::kFLOAT16, device);
        (*std::make_shared<nn::SwiGLU>())({x});
        LOG(FATAL) << "Unsupported SwiGLU dtype was accepted";
    } else if (mode == "--transformer-bad-repeat") {
        auto x = std::make_shared<Tensor>(Shape{2, 8}, DataType::kFLOAT32, device);
        x->RepeatInterleave(0, 0);
        LOG(FATAL) << "Zero repeat was accepted";
    } else if (mode == "--transformer-bad-repeat-axis") {
        auto x = std::make_shared<Tensor>(Shape{2, 8}, DataType::kFLOAT32, device);
        x->RepeatInterleave(4, -3);
        LOG(FATAL) << "Out-of-bounds repeat axis was accepted";
    } else {
        LOG(FATAL) << "Unknown transformer smoke mode " << mode;
    }
}
