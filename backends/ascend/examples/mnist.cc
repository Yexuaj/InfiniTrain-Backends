#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "example/mnist/net.h"
#include "glog/logging.h"

#include "infini_train/include/autograd/grad_mode.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/nn/modules/loss.h"
#include "infini_train/include/optimizer.h"
#include "infini_train/include/tensor.h"

#include "infini_train_ascend/backend.h"

namespace {
using namespace infini_train;
using TensorPtr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
using ValuesByName = std::map<std::string, std::vector<float>>;

constexpr int64_t kBatch = 64;
constexpr int64_t kPixels = 784;
constexpr int64_t kClasses = 10;
constexpr float kLearningRate = 0.01f;

struct Batch {
    Tensor images{{kBatch, kPixels}, DataType::kFLOAT32};
    Tensor labels{{kBatch, 1}, DataType::kUINT8};

    Batch() {
        auto *pixels = static_cast<float *>(images.DataPtr());
        auto *target = static_cast<uint8_t *>(labels.DataPtr());
        for (int64_t image = 0; image < kBatch; ++image) {
            for (int64_t pixel = 0; pixel < kPixels; ++pixel) {
                const auto byte = (37 * image + 11 * pixel + 3 * (image * pixel % 17)) % 256;
                pixels[image * kPixels + pixel] = static_cast<float>(byte) / 255.0f;
            }
            target[image] = static_cast<uint8_t>((3 * image + 1) % kClasses);
        }
    }
};

std::vector<float> ReadFloat32(const TensorPtr &tensor, Device device, const Shape &shape) {
    CHECK(tensor && tensor->GetDevice() == device && tensor->Dims() == shape && tensor->Dtype() == DataType::kFLOAT32);
    auto cpu = tensor->To(Device());
    const auto *data = static_cast<const float *>(cpu.DataPtr());
    return {data, data + cpu.NumElements()};
}

void Compare(std::string_view name, std::span<const float> actual, std::span<const float> ref) {
    CHECK_EQ(actual.size(), ref.size());
    float maximum = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        CHECK(std::isfinite(actual[i]) && std::isfinite(ref[i])) << name << " index " << i;
        const auto error = std::abs(actual[i] - ref[i]);
        CHECK_LE(error, 1e-5f + 1e-4f * std::abs(ref[i])) << name << " index " << i;
        maximum = std::max(maximum, error);
    }
    std::cout << "PASS " << name << " n=" << actual.size() << " max_abs=" << maximum << std::endl;
}

std::vector<int64_t> Predictions(const std::vector<float> &logits) {
    std::vector<int64_t> top1;
    for (int64_t row = 0; row < kBatch; ++row) {
        const auto begin = logits.begin() + row * kClasses;
        top1.push_back(std::max_element(begin, begin + kClasses) - begin);
    }
    return top1;
}

void RunMnist(Device device, Batch &batch, bool benchmark, ValuesByName &reference) {
    const auto cpu = device.IsCPU();
    auto network = std::make_shared<MNIST>();
    ValuesByName initial;
    auto params = network->NamedParameters();
    CHECK_EQ(params.size(), 4);
    for (size_t p = 0; p < params.size(); ++p) {
        const auto &[name, tensor] = params[p];
        auto *values = static_cast<float *>(tensor->DataPtr());
        for (size_t j = 0; j < tensor->NumElements(); ++j) {
            values[j] = static_cast<float>(static_cast<int>((17 * j + 19 * p) % 251) - 125) / 8192.0f;
        }
        initial.emplace(name, std::vector<float>(values, values + tensor->NumElements()));
    }

    network->To(device);
    auto loss_fn = nn::CrossEntropyLoss();
    loss_fn.To(device);
    optimizers::SGD optimizer(network->Parameters(), kLearningRate);
    if (!cpu) {
        std::cout << "BEGIN MnistInput" << std::endl;
    }
    auto image = std::make_shared<Tensor>(batch.images.To(device));
    auto label = std::make_shared<Tensor>(batch.labels.To(device));
    if (!cpu) {
        std::cout << "END" << std::endl;
    }
    CHECK(label->Dtype() == DataType::kUINT8 && label->Dims() == Shape({kBatch, 1}) && label->GetDevice() == device);
    CHECK(image->Dtype() == DataType::kFLOAT32 && image->Dims() == Shape({kBatch, kPixels})
          && image->GetDevice() == device);

    const auto validate = [&](const std::string &name, const std::vector<float> &values) {
        if (cpu) {
            reference.emplace(name, values);
        } else {
            Compare(name, values, reference.at(name));
        }
    };

    auto *runtime = core::GetDeviceGuardImpl(device.type());
    auto *stream = runtime->GetStream(device);
    runtime->SynchronizeStream(stream);
    runtime->ResetMemPoolHighWatermarks(device);
    constexpr size_t warmups = 5, samples = 20;
    const auto additional_steps = benchmark && !cpu ? warmups + samples : 0;
    std::vector<double> timings;
    for (size_t step = 0; step <= additional_steps; ++step) {
        const auto trace = !cpu && step <= 1;
        if (trace) {
            std::cout << "BEGIN MnistStep " << (step == 0 ? "cold" : "hot") << std::endl;
        }
        const auto start = std::chrono::steady_clock::now();
        optimizer.ZeroGrad();
        auto logits = (*network)({image})[0];
        // Match the upstream main: give the copied UINT8 labels directly to the loss.
        auto loss = loss_fn.Forward({logits, label})[0];
        loss->Backward();
        optimizer.Step();
        runtime->SynchronizeStream(stream);
        const auto elapsed_us
            = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (trace) {
            std::cout << "END" << std::endl;
        }
        const auto loss_on_host = ReadFloat32(loss, device, {});
        CHECK(std::isfinite(loss_on_host[0]));
        if (cpu) {
            std::cout << "CPU_REFERENCE loss=" << loss_on_host[0] << std::endl;
        } else {
            const auto [active, reserved] = runtime->GetMemPoolPeakMB(device);
            std::cout << "MNIST_TRAIN step=" << step + 1 << " loss=" << loss_on_host[0] << " complete_us=" << elapsed_us
                      << " active_mib=" << active << " reserved_mib=" << reserved << std::endl;
        }
        if (step > warmups) {
            timings.push_back(elapsed_us);
        }
        if (step != 0) {
            continue;
        }

        validate("loss", loss_on_host);
        const auto before_logits = ReadFloat32(logits, device, {kBatch, kClasses});
        validate("logits.before", before_logits);
        for (const auto &[name, weight] : network->NamedParameters()) {
            const auto grad = ReadFloat32(weight->grad(), device, weight->Dims());
            const auto updated = ReadFloat32(weight, device, weight->Dims());
            const auto &before = initial.at(name);
            validate("grad:" + name, grad);
            validate("updated:" + name, updated);
            float max_delta = 0;
            for (size_t i = 0; i < updated.size(); ++i) {
                const auto expected = std::fma(-kLearningRate, grad[i], before[i]);
                CHECK_LE(std::abs(updated[i] - expected), 2e-7f) << name << " SGD equation";
                max_delta = std::max(max_delta, std::abs(updated[i] - before[i]));
            }
            CHECK_GT(max_delta, 0);
            if (!cpu) {
                const auto squared = std::inner_product(grad.begin(), grad.end(), grad.begin(), 0.0);
                std::cout << "SGD_UPDATE " << name << " grad_l2=" << std::sqrt(squared) << " max_delta=" << max_delta
                          << std::endl;
            }
        }

        const autograd::NoGradGuard no_grad;
        const auto eval = (*network)({image})[0];
        const auto after_logits = ReadFloat32(eval, device, {kBatch, kClasses});
        const auto after_loss = ReadFloat32(loss_fn.Forward({eval, label})[0], device, {});
        validate("logits.after", after_logits);
        validate("loss.after", after_loss);
        for (const auto &[name, scores] :
             {std::pair{"logits.before", &before_logits}, std::pair{"logits.after", &after_logits}}) {
            if (!cpu) {
                CHECK(Predictions(*scores) == Predictions(reference.at(name)));
                std::cout << "PASS predictions " << name << " matches=64/64" << std::endl;
            }
        }
        if (!cpu) {
            std::cout << "POST_TRAIN loss=" << after_loss[0] << std::endl;
        }
    }
    if (!timings.empty()) {
        std::ranges::sort(timings);
        std::cout << "MNIST_BENCH median_us=" << (timings[9] + timings[10]) / 2 << " p95_us=" << timings[18]
                  << " warmups=" << warmups << " samples=" << samples << std::endl;
    }
}

} // namespace

int main(int argc, char **argv) {
    google::InitGoogleLogging(argv[0]);
    infini_train::ascend::RegisterBackend();
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
        std::cout << "ascend_mnist" << std::endl;
        return 0;
    }
    const bool benchmark = argc == 2 && std::string_view(argv[1]) == "--benchmark";
    CHECK(argc == 1 || benchmark) << "Usage: ascend_mnist [--benchmark|--version]";
    const auto type = Device::ParseType("ascend");
    CHECK(type == Device::DeviceType::kPrivateUse1);
    CHECK_EQ(core::GetDeviceGuardImpl(*type)->DeviceCount(), 1)
        << "Set ASCEND_RT_VISIBLE_DEVICES to one idle physical NPU";
    const Device device(*type, 0);
    const core::DeviceGuard guard(device);
    std::cout << std::setprecision(9);
    std::cout << "MNIST B=64 input=64x784 logits=64x10 labels=64x1:uint8 lr=0.01" << std::endl;

    Batch batch;
    ValuesByName reference;
    RunMnist(Device(), batch, false, reference);
    RunMnist(device, batch, benchmark, reference);
}
