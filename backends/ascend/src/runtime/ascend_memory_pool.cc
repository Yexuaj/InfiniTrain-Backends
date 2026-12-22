#include "runtime/ascend_memory_pool.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#include "acl/acl.h"
#include "acl/error_codes/rt_error_codes.h"

#include "runtime/ascend_runtime.h"

namespace infini_train::core::ascend {
namespace {

constexpr size_t kBytesPerMB = 1024 * 1024;

struct MemoryBlock {
    void *ptr = nullptr;
    size_t capacity = 0;
    aclrtStream last_stream = nullptr;
    aclrtEvent reuse_event = nullptr;
    bool in_use = false;
    bool has_event = false;
};

struct DeviceMemoryPool {
    std::mutex mutex;
    std::shared_ptr<void> context;
    std::unordered_map<void *, std::unique_ptr<MemoryBlock>> blocks;
    std::multimap<size_t, void *> free_blocks;

    size_t live_bytes = 0;
    size_t live_peak_bytes = 0;
    size_t free_bytes = 0;
    size_t reserved_bytes = 0;
    size_t reserved_peak_bytes = 0;
};

} // namespace

namespace detail {

struct AscendMemoryPoolState {
    mutable std::mutex pools_mutex;
    std::map<int8_t, std::unique_ptr<DeviceMemoryPool>> pools;
};

} // namespace detail

namespace {

DeviceMemoryPool &GetDevicePool(detail::AscendMemoryPoolState &state, Device device) {
    std::lock_guard lock(state.pools_mutex);
    auto &pool = state.pools[device.index()];
    if (pool == nullptr) {
        pool = std::make_unique<DeviceMemoryPool>();
    }
    return *pool;
}

DeviceMemoryPool *FindDevicePool(detail::AscendMemoryPoolState &state, Device device) {
    std::lock_guard lock(state.pools_mutex);
    const auto it = state.pools.find(device.index());
    return it == state.pools.end() ? nullptr : it->second.get();
}

size_t TrimAllFreeBlocks(DeviceMemoryPool &pool) {
    const auto reclaimed_bytes = pool.free_bytes;
    if (reclaimed_bytes == 0) {
        return 0;
    }
    INFINI_ASCEND_CHECK(aclrtSynchronizeDevice());
    for (auto it = pool.blocks.begin(); it != pool.blocks.end();) {
        auto &block = it->second;
        if (block->in_use) {
            ++it;
            continue;
        }

        const size_t capacity = block->capacity;
        INFINI_ASCEND_CHECK(aclrtDestroyEvent(block->reuse_event));
        INFINI_ASCEND_CHECK(aclrtFree(it->first));
        CHECK_GE(pool.free_bytes, capacity);
        CHECK_GE(pool.reserved_bytes, capacity);
        pool.free_bytes -= capacity;
        pool.reserved_bytes -= capacity;
        it = pool.blocks.erase(it);
    }
    pool.free_blocks.clear();
    return reclaimed_bytes;
}

void LogOutOfMemory(const DeviceMemoryPool &pool, size_t requested_size) {
    const size_t largest_free = pool.free_blocks.empty() ? 0 : std::prev(pool.free_blocks.end())->first;
    size_t device_free = 0;
    size_t device_total = 0;
    const auto mem_info_status = aclrtGetMemInfo(ACL_HBM_MEM, &device_free, &device_total);
    LOG(ERROR) << "Ascend memory pool OOM: requested=" << requested_size << " live=" << pool.live_bytes
               << " free=" << pool.free_bytes << " reserved=" << pool.reserved_bytes
               << " live_peak=" << pool.live_peak_bytes << " reserved_peak=" << pool.reserved_peak_bytes
               << " free_blocks=" << pool.free_blocks.size() << " largest_free=" << largest_free
               << " total_blocks=" << pool.blocks.size()
               << " device_free=" << (mem_info_status == ACL_SUCCESS ? std::to_string(device_free) : "unknown")
               << " device_total=" << (mem_info_status == ACL_SUCCESS ? std::to_string(device_total) : "unknown");
}

} // namespace

AscendMemoryPool::AscendMemoryPool() : impl_(std::make_unique<detail::AscendMemoryPoolState>()) {}

AscendMemoryPool::~AscendMemoryPool() = default;

void *AscendMemoryPool::Allocate(Device device, Stream *stream, size_t size) {
    if (size == 0) {
        return nullptr;
    }

    auto &pool = GetDevicePool(*impl_, device);
    std::lock_guard lock(pool.mutex);

    if (pool.context == nullptr) {
        pool.context = RetainAclContext(stream);
    }

    // Leave oversized blocks cached for larger requests.
    constexpr size_t kMinReuseCapBytes = 4096;
    const size_t max_reuse_size = std::max(
        kMinReuseCapBytes,
        size <= std::numeric_limits<size_t>::max() / 2 ? size * 2 : std::numeric_limits<size_t>::max());
    auto free_it = pool.free_blocks.lower_bound(size);
    if (free_it != pool.free_blocks.end() && free_it->first <= max_reuse_size) {
        void *ptr = free_it->second;
        auto *block = pool.blocks.at(ptr).get();
        pool.free_blocks.erase(free_it);

        ScopedAclContext context_guard(pool.context.get());
        if (block->has_event && block->last_stream != GetAclStream(stream)) {
            INFINI_ASCEND_CHECK(aclrtStreamWaitEvent(GetAclStream(stream), block->reuse_event));
        }

        block->in_use = true;
        block->last_stream = GetAclStream(stream);
        pool.live_bytes += block->capacity;
        CHECK_GE(pool.free_bytes, block->capacity);
        pool.free_bytes -= block->capacity;
        pool.live_peak_bytes = std::max(pool.live_peak_bytes, pool.live_bytes);
        return block->ptr;
    }

    void *ptr = nullptr;
    {
        ScopedAclContext context_guard(pool.context.get());
        // Prefer huge pages and fall back to normal pages. On 910B the normal
        // page pool can be exhausted while substantial HBM remains available.
        aclError alloc_status = aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
        if (alloc_status == ACL_ERROR_RT_MEMORY_ALLOCATION) {
            LogOutOfMemory(pool, size);
            TrimAllFreeBlocks(pool);
            alloc_status = aclrtMalloc(&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
        }
        INFINI_ASCEND_CHECK(alloc_status);
    }

    auto block = std::make_unique<MemoryBlock>();
    block->ptr = ptr;
    block->capacity = size;
    block->last_stream = GetAclStream(stream);
    block->in_use = true;
    {
        ScopedAclContext context_guard(pool.context.get());
        INFINI_ASCEND_CHECK(aclrtCreateEventExWithFlag(&block->reuse_event, ACL_EVENT_SYNC));
    }

    pool.blocks.emplace(ptr, std::move(block));
    pool.live_bytes += size;
    pool.live_peak_bytes = std::max(pool.live_peak_bytes, pool.live_bytes);
    pool.reserved_bytes += size;
    pool.reserved_peak_bytes = std::max(pool.reserved_peak_bytes, pool.reserved_bytes);
    return ptr;
}

void AscendMemoryPool::Release(Device device, Stream *stream, void *ptr) {
    if (ptr == nullptr) {
        return;
    }

    auto *pool = FindDevicePool(*impl_, device);
    CHECK(pool != nullptr) << "Ascend memory pool is not initialized for the device";
    std::lock_guard lock(pool->mutex);

    const auto it = pool->blocks.find(ptr);
    CHECK(it != pool->blocks.end()) << "Attempted to free an unknown Ascend allocation";
    auto &block = it->second;
    CHECK(block->in_use) << "Attempted to free an Ascend allocation that is already free";

    {
        ScopedAclContext context_guard(pool->context.get());
        INFINI_ASCEND_CHECK(aclrtRecordEvent(block->reuse_event, GetAclStream(stream)));
    }

    block->in_use = false;
    block->last_stream = GetAclStream(stream);
    block->has_event = true;
    CHECK_GE(pool->live_bytes, block->capacity);
    pool->live_bytes -= block->capacity;
    pool->free_bytes += block->capacity;
    pool->free_blocks.emplace(block->capacity, ptr);
}

size_t AscendMemoryPool::ReclaimFreeBlocks(Device device) {
    auto *pool = FindDevicePool(*impl_, device);
    if (pool == nullptr) {
        return 0;
    }

    std::lock_guard lock(pool->mutex);
    if (pool->free_blocks.empty()) {
        return 0;
    }
    ScopedAclContext context_guard(pool->context.get());
    return TrimAllFreeBlocks(*pool);
}

void AscendMemoryPool::ResetHighWatermarks(Device device) const {
    auto *pool = FindDevicePool(*impl_, device);
    if (pool == nullptr) {
        return;
    }

    std::lock_guard lock(pool->mutex);
    pool->live_peak_bytes = pool->live_bytes;
    pool->reserved_peak_bytes = pool->reserved_bytes;
}

std::pair<size_t, size_t> AscendMemoryPool::GetPeakMB(Device device) const {
    auto *pool = FindDevicePool(*impl_, device);
    if (pool == nullptr) {
        return {0, 0};
    }

    std::lock_guard lock(pool->mutex);
    return {
        pool->live_peak_bytes / kBytesPerMB,
        pool->reserved_peak_bytes / kBytesPerMB,
    };
}

void AscendMemoryPool::ReleaseAll() {
    std::map<int8_t, std::unique_ptr<DeviceMemoryPool>> pools;
    {
        std::lock_guard lock(impl_->pools_mutex);
        pools.swap(impl_->pools);
    }

    for (auto &[device_index, pool] : pools) {
        if (pool->context == nullptr) {
            continue;
        }

        std::lock_guard lock(pool->mutex);
        ScopedAclContext context_guard(pool->context.get());
        INFINI_ASCEND_CHECK(aclrtSynchronizeDevice());
        for (auto &[ptr, block] : pool->blocks) {
            INFINI_ASCEND_CHECK(aclrtDestroyEvent(block->reuse_event));
            INFINI_ASCEND_CHECK(aclrtFree(ptr));
        }
        pool->blocks.clear();
        pool->free_blocks.clear();
        pool->live_bytes = 0;
        pool->free_bytes = 0;
        pool->reserved_bytes = 0;
    }
}

} // namespace infini_train::core::ascend
