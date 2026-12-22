#pragma once

#include <cstddef>
#include <memory>
#include <utility>

#include "infini_train/include/device.h"

namespace infini_train::core {
class Stream;
}

namespace infini_train::core::ascend {
namespace detail {
struct AscendMemoryPoolState;
}

// Caches device allocations and defers physical release until backend shutdown.
// A released block is safe to reuse immediately on the stream that released it;
// reuse from another stream is ordered by a recorded event.
class AscendMemoryPool final {
public:
    AscendMemoryPool();
    ~AscendMemoryPool();

    AscendMemoryPool(const AscendMemoryPool &) = delete;
    AscendMemoryPool &operator=(const AscendMemoryPool &) = delete;

    void *Allocate(Device device, Stream *stream, size_t size);
    void Release(Device device, Stream *stream, void *ptr);

    void ResetHighWatermarks(Device device) const;
    std::pair<size_t, size_t> GetPeakMB(Device device) const;

    size_t ReclaimFreeBlocks(Device device);
    void ReleaseAll();

private:
    std::unique_ptr<detail::AscendMemoryPoolState> impl_;
};

// Reclaims cached blocks from the allocator used by Ascend tensors and returns released bytes.
size_t ReclaimAscendMemoryPool(Device device);

} // namespace infini_train::core::ascend
