#include "runtime/ascend_runtime.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "acl/error_codes/rt_error_codes.h"

#include "infini_train/include/core/runtime/device_guard.h"

namespace infini_train::core::ascend {
namespace {

constexpr int8_t kUnboundDevice = -1;
constexpr uintptr_t kAsyncD2DAlignment = 64;
constexpr size_t kBytesPerMB = 1024 * 1024;
thread_local int8_t current_device = kUnboundDevice;

struct AllocationRecord {
    int8_t device_index;
    size_t size;
};

struct AllocationStats {
    size_t current_bytes = 0;
    size_t peak_bytes = 0;
};

struct AscendRuntime {
    AscendRuntime() { INFINI_ASCEND_CHECK(aclInit(nullptr)); }
    ~AscendRuntime() { INFINI_ASCEND_CHECK(aclFinalize()); }
};

struct AscendContext {
    AscendContext(std::shared_ptr<AscendRuntime> runtime, int8_t index)
        : runtime(std::move(runtime)), device_index(index) {
        INFINI_ASCEND_CHECK(aclrtCreateContext(&handle, index));
    }

    ~AscendContext() { INFINI_ASCEND_CHECK(aclrtDestroyContext(handle)); }

    const std::shared_ptr<AscendRuntime> runtime;
    const int8_t device_index;
    aclrtContext handle = nullptr;
};

struct AscendStream final : Stream {
    AscendStream(std::shared_ptr<AscendContext> context, bool is_default, std::optional<int> priority = std::nullopt)
        : context(std::move(context)), is_default(is_default) {
        if (priority) {
            INFINI_ASCEND_CHECK(aclrtCreateStreamWithConfig(&handle, static_cast<uint32_t>(*priority), 0));
        } else {
            INFINI_ASCEND_CHECK(aclrtCreateStream(&handle));
        }
    }

    AscendStream(const AscendStream &) = delete;
    AscendStream &operator=(const AscendStream &) = delete;

    ~AscendStream() override {
        // A ProcessGroup can own this Stream beyond the guard registry's lifetime.
        ScopedAclContext guard(context->handle);
        INFINI_ASCEND_CHECK(aclrtSynchronizeStream(handle));
        INFINI_ASCEND_CHECK(aclrtDestroyStream(handle));
    }

    const std::shared_ptr<AscendContext> context;
    const bool is_default;
    aclrtStream handle = nullptr;
};

uint32_t ToAclEventFlags(EventFlag flags) {
    switch (flags) {
    case EventFlag::kDefault:
    case EventFlag::kBlockingSync:
        // aclrtSynchronizeEvent blocks the host without a separate creation flag.
        return ACL_EVENT_SYNC | ACL_EVENT_TIME_LINE;
    case EventFlag::kDisableTiming:
        return ACL_EVENT_SYNC;
    case EventFlag::kInterprocess:
        // CANN requires ACL_EVENT_IPC to be used on its own.
        return ACL_EVENT_IPC;
    }
    LOG(FATAL) << "Unsupported Ascend EventFlag: " << static_cast<uint32_t>(flags);
    return 0;
}

struct AscendEvent final : Event {
    AscendEvent(std::shared_ptr<AscendContext> context, EventFlag flags) : context(std::move(context)) {
        INFINI_ASCEND_CHECK(aclrtCreateEventExWithFlag(&handle, ToAclEventFlags(flags)));
    }

    AscendEvent(const AscendEvent &) = delete;
    AscendEvent &operator=(const AscendEvent &) = delete;

    ~AscendEvent() override {
        ScopedAclContext guard(context->handle);
        // CANN retains the native resources until queued Event tasks complete.
        INFINI_ASCEND_CHECK(aclrtDestroyEvent(handle));
    }

    const std::shared_ptr<AscendContext> context;
    aclrtEvent handle = nullptr;
};

AscendStream &GetAscendStream(Stream *stream) {
    auto *ascend_stream = dynamic_cast<AscendStream *>(stream);
    CHECK(ascend_stream != nullptr) << "Expected an Ascend Stream";
    return *ascend_stream;
}

const AscendEvent &GetAscendEvent(Event *event) {
    const auto *ascend_event = dynamic_cast<AscendEvent *>(event);
    CHECK(ascend_event != nullptr) << "Expected an Ascend Event";
    return *ascend_event;
}

class AscendGuardImpl final : public DeviceGuardImpl {
public:
    void Initialize() override {
        std::call_once(initialize_, [this]() {
            auto runtime = std::make_shared<AscendRuntime>();
            allocation_stats_.resize(DeviceCount());
            runtime_ = std::move(runtime);
        });
    }

    Device::DeviceType Type() const override { return Device::DeviceType::kPrivateUse1; }

    int DeviceCount() const override {
        uint32_t count = 0;
        INFINI_ASCEND_CHECK(aclrtGetDeviceCount(&count));
        return static_cast<int>(count);
    }

    Device GetDevice() const override { return Device(Type(), current_device); }

    void SetDevice(Device device) const override {
        CHECK(device.type() == Type());
        const auto index = device.index();
        // A fresh thread has no context to restore. Keep its first selected device current.
        if (index == kUnboundDevice || index == current_device) {
            return;
        }
        CHECK_GE(static_cast<int>(index), 0) << "Invalid Ascend device index";
        std::lock_guard lock(default_streams_mutex_);
        auto [it, inserted] = default_streams_.try_emplace(index);
        auto &default_stream = it->second;
        if (inserted) {
            CHECK_LT(static_cast<int>(index), DeviceCount()) << "Invalid Ascend device index";
            auto context = std::make_shared<AscendContext>(runtime_, index);
            default_stream = std::make_unique<AscendStream>(std::move(context), true);
            // Context creation initializes CANN tracing and profiling state.
            // Register cleanup afterwards so that state outlives the Contexts.
            std::call_once(register_shutdown_, []() { CHECK_EQ(std::atexit(ShutdownAtExit), 0); });
        } else {
            INFINI_ASCEND_CHECK(aclrtSetCurrentContext(default_stream->context->handle));
        }
        current_device = index;
    }

    Stream *GetStream(Device device) const override {
        CHECK_GE(static_cast<int>(device.index()), 0) << "Ascend stream requires a valid device index";
        DeviceGuard guard(device);
        return GetCachedDefaultStream(device);
    }

    Stream *CreateStream(Device device) const override { return CreateExplicitStream(device, std::nullopt); }

    Stream *CreateStreamWithPriority(Device device, int priority) const override {
        return CreateExplicitStream(device, priority);
    }

    void DestroyStream(Stream *stream) const override {
        if (stream == nullptr) {
            return;
        }
        auto &ascend_stream = GetAscendStream(stream);
        CHECK(!ascend_stream.is_default) << "The Ascend backend owns its default Stream";
        delete stream;
    }

    void GetStreamPriorityRange(int *low, int *high) const override {
        DeviceGuard guard(Device(Type(), current_device == kUnboundDevice ? 0 : current_device));
        const auto [least, greatest] = QueryCurrentStreamPriorityRange();
        *low = least;
        *high = greatest;
    }

    void SynchronizeDevice(Device device) const override {
        CHECK_GE(static_cast<int>(device.index()), 0) << "Ascend synchronization requires a valid device index";
        DeviceGuard guard(device);
        INFINI_ASCEND_CHECK(aclrtSynchronizeDevice());
    }

    void SynchronizeStream(Stream *stream) const override {
        const auto &ascend_stream = GetAscendStream(stream);
        DeviceGuard guard(Device(Type(), ascend_stream.context->device_index));
        INFINI_ASCEND_CHECK(aclrtSynchronizeStream(ascend_stream.handle));
    }

    void EventCreate(Event **event) const override { EventCreateWithFlags(event, EventFlag::kDefault); }

    void EventCreateWithFlags(Event **event, EventFlag flags) const override {
        const Device device(Type(), current_device == kUnboundDevice ? 0 : current_device);
        DeviceGuard guard(device);
        *event = new AscendEvent(GetCachedDefaultStream(device)->context, flags);
    }

    void EventDestroy(Event *event) const override { delete event; }

    void EventRecord(Event *event, Stream *stream) const override {
        const auto &ascend_event = GetAscendEvent(event);
        const auto &ascend_stream = GetAscendStream(stream);
        CHECK(ascend_event.context == ascend_stream.context)
            << "Ascend Event and recording Stream must share a Context";
        DeviceGuard guard(Device(Type(), ascend_stream.context->device_index));
        // Extended Events can be recorded again without a separate reset.
        INFINI_ASCEND_CHECK(aclrtRecordEvent(ascend_event.handle, ascend_stream.handle));
    }

    void StreamWaitEvent(Stream *stream, Event *event, uint32_t flags) const override {
        CHECK_EQ(flags, 0u) << "Ascend StreamWaitEvent supports only default wait flags";
        const auto &ascend_stream = GetAscendStream(stream);
        const auto &ascend_event = GetAscendEvent(event);
        DeviceGuard guard(Device(Type(), ascend_stream.context->device_index));
        INFINI_ASCEND_CHECK(aclrtStreamWaitEvent(ascend_stream.handle, ascend_event.handle));
    }

    RuntimeStatus EventSynchronize(Event *event) const override {
        const auto &ascend_event = GetAscendEvent(event);
        DeviceGuard guard(Device(Type(), ascend_event.context->device_index));
        const auto status = aclrtSynchronizeEvent(ascend_event.handle);
        if (status == ACL_SUCCESS) {
            return RuntimeStatus::kSuccess;
        }
        if (status == ACL_ERROR_RT_EVENT_SYNC_TIMEOUT || status == ACL_ERROR_RT_WAIT_TIMEOUT) {
            return RuntimeStatus::kTimeout;
        }
        LOG(ERROR) << "aclrtSynchronizeEvent failed (" << status << "): " << aclGetRecentErrMsg();
        return RuntimeStatus::kError;
    }

    RuntimeStatus EventQuery(Event *event) const override {
        const auto &ascend_event = GetAscendEvent(event);
        DeviceGuard guard(Device(Type(), ascend_event.context->device_index));
        aclrtEventRecordedStatus recorded = ACL_EVENT_RECORDED_STATUS_NOT_READY;
        const auto status = aclrtQueryEventStatus(ascend_event.handle, &recorded);
        if (status != ACL_SUCCESS) {
            LOG(ERROR) << "aclrtQueryEventStatus failed (" << status << "): " << aclGetRecentErrMsg();
            return RuntimeStatus::kError;
        }
        return recorded == ACL_EVENT_RECORDED_STATUS_COMPLETE ? RuntimeStatus::kSuccess : RuntimeStatus::kNotReady;
    }

    float EventElapsedTime(Event *start_event, Event *stop_event) const override {
        const auto &start = GetAscendEvent(start_event);
        const auto &stop = GetAscendEvent(stop_event);
        CHECK(start.context == stop.context) << "Ascend timing Events must share a Context";
        DeviceGuard guard(Device(Type(), start.context->device_index));
        float elapsed_ms = 0.0f;
        INFINI_ASCEND_CHECK(aclrtEventElapsedTime(&elapsed_ms, start.handle, stop.handle));
        return elapsed_ms;
    }

    void Malloc(void **ptr, size_t size) override {
        const size_t allocation_size = std::max(size, size_t{1});
        INFINI_ASCEND_CHECK(aclrtMalloc(ptr, allocation_size, ACL_MEM_MALLOC_NORMAL_ONLY));
        TrackAllocation(*ptr, allocation_size);
    }

    void MallocAsync(void **ptr, size_t size, Stream *stream) override {
        if (size == 0) {
            *ptr = nullptr;
            return;
        }
        const auto &ascend_stream = GetAscendStream(stream);
        DeviceGuard guard(Device(Type(), ascend_stream.context->device_index));
        // CANN 9.2 on 910B does not support the stream-ordered memory pool.
        Malloc(ptr, size);
    }

    void Free(void *ptr) override {
        // Remove the record before ACL can give the address to another allocation.
        UntrackAllocation(ptr);
        INFINI_ASCEND_CHECK(aclrtFree(ptr));
    }

    void FreeAsync(void *ptr, Stream *stream) override {
        if (ptr == nullptr) {
            return;
        }
        const auto &ascend_stream = GetAscendStream(stream);
        DeviceGuard guard(Device(Type(), ascend_stream.context->device_index));
        // aclrtFree releases immediately. Finish earlier work on this stream first.
        INFINI_ASCEND_CHECK(aclrtSynchronizeStream(ascend_stream.handle));
        Free(ptr);
    }

    void Memcpy(void *dst, const void *src, size_t count, MemcpyKind kind) override {
        if (count == 0) {
            return;
        }
        aclrtMemcpyKind acl_kind;
        switch (kind) {
        case MemcpyKind::kH2D:
            acl_kind = ACL_MEMCPY_HOST_TO_DEVICE;
            break;
        case MemcpyKind::kD2H:
            acl_kind = ACL_MEMCPY_DEVICE_TO_HOST;
            break;
        case MemcpyKind::kD2D:
            acl_kind = ACL_MEMCPY_DEVICE_TO_DEVICE;
            break;
        default:
            LOG(FATAL) << "Invalid Ascend memcpy kind: " << MemcpyKindToString(kind);
            return;
        }
        INFINI_ASCEND_CHECK(aclrtMemcpy(dst, count, src, count, acl_kind));
    }

    void MemcpyAsync(void *dst, const void *src, size_t count, MemcpyKind kind, Stream *stream) override {
        if (count == 0) {
            return;
        }
        const auto &ascend_stream = GetAscendStream(stream);
        DeviceGuard guard(Device(Type(), ascend_stream.context->device_index));
        if (kind == MemcpyKind::kD2D && reinterpret_cast<uintptr_t>(src) % kAsyncD2DAlignment == 0
            && reinterpret_cast<uintptr_t>(dst) % kAsyncD2DAlignment == 0) {
            INFINI_ASCEND_CHECK(
                aclrtMemcpyAsync(dst, count, src, count, ACL_MEMCPY_DEVICE_TO_DEVICE, ascend_stream.handle));
            return;
        }
        // Pageable host buffers and unaligned device views use the synchronous path.
        // Wait for earlier tasks on the supplied Stream before copying.
        INFINI_ASCEND_CHECK(aclrtSynchronizeStream(ascend_stream.handle));
        Memcpy(dst, src, count, kind);
    }

    void ResetMemPoolHighWatermarks(Device device) const override {
        std::lock_guard lock(allocations_mutex_);
        auto &stats = GetAllocationStats(device);
        stats.peak_bytes = stats.current_bytes;
    }

    std::pair<size_t, size_t> GetMemPoolPeakMB(Device device) const override {
        std::lock_guard lock(allocations_mutex_);
        const size_t peak_mb = GetAllocationStats(device).peak_bytes / kBytesPerMB;
        // The synchronous allocator holds only live allocations.
        return {peak_mb, peak_mb};
    }

private:
    static void ShutdownAtExit() {
        auto *impl
            = static_cast<AscendGuardImpl *>(DeviceGuardImplRegistry::Instance().Get(Device::DeviceType::kPrivateUse1));
        impl->default_streams_.clear();
        impl->runtime_.reset();
    }

    // The caller holds allocations_mutex_.
    AllocationStats &GetAllocationStats(Device device) const {
        CHECK(device.type() == Type());
        const int index = device.index();
        CHECK_GE(index, 0);
        CHECK_LT(static_cast<size_t>(index), allocation_stats_.size());
        return allocation_stats_[index];
    }

    void TrackAllocation(void *ptr, size_t size) {
        std::lock_guard lock(allocations_mutex_);
        const auto device = GetDevice();
        auto &stats = GetAllocationStats(device);
        const auto [it, inserted] = allocations_.emplace(ptr, AllocationRecord{device.index(), size});
        CHECK(inserted) << "Ascend allocation address is already tracked";
        stats.current_bytes += it->second.size;
        stats.peak_bytes = std::max(stats.peak_bytes, stats.current_bytes);
    }

    void UntrackAllocation(void *ptr) {
        std::lock_guard lock(allocations_mutex_);
        const auto it = allocations_.find(ptr);
        if (it == allocations_.end()) {
            return;
        }
        auto &stats = allocation_stats_[it->second.device_index];
        CHECK_GE(stats.current_bytes, it->second.size);
        stats.current_bytes -= it->second.size;
        allocations_.erase(it);
    }

    // The caller has already selected the device and initialized its resources.
    AscendStream *GetCachedDefaultStream(Device device) const {
        std::lock_guard lock(default_streams_mutex_);
        return default_streams_.at(device.index()).get();
    }

    static std::pair<int, int> QueryCurrentStreamPriorityRange() {
        int32_t least = 0;
        int32_t greatest = 0;
        INFINI_ASCEND_CHECK(aclrtDeviceGetStreamPriorityRange(&least, &greatest));
        return {least, greatest};
    }

    Stream *CreateExplicitStream(Device device, std::optional<int> priority) const {
        CHECK_GE(static_cast<int>(device.index()), 0) << "Ascend stream requires a valid device index";
        DeviceGuard guard(device);
        if (priority) {
            const auto [least, greatest] = QueryCurrentStreamPriorityRange();
            CHECK_GE(*priority, std::min(least, greatest)) << "Invalid Ascend stream priority";
            CHECK_LE(*priority, std::max(least, greatest)) << "Invalid Ascend stream priority";
        }
        return new AscendStream(GetCachedDefaultStream(device)->context, false, priority);
    }

    std::once_flag initialize_;
    mutable std::once_flag register_shutdown_;
    std::shared_ptr<AscendRuntime> runtime_;
    mutable std::mutex default_streams_mutex_;
    mutable std::map<int8_t, std::unique_ptr<AscendStream>> default_streams_;
    mutable std::mutex allocations_mutex_;
    std::unordered_map<void *, AllocationRecord> allocations_;
    mutable std::vector<AllocationStats> allocation_stats_;
};

} // namespace

ScopedAclContext::ScopedAclContext(aclrtContext context) : context_(context) {
    // Resource destructors may run on a thread without a selected Ascend device.
    const auto context_status = aclrtGetCurrentContext(&previous_);
    if (context_status != ACL_ERROR_RT_CONTEXT_NULL) {
        INFINI_ASCEND_CHECK(context_status);
    }
    if (previous_ != context_) {
        INFINI_ASCEND_CHECK(aclrtSetCurrentContext(context_));
    }
}

ScopedAclContext::~ScopedAclContext() {
    if (previous_ && previous_ != context_) {
        INFINI_ASCEND_CHECK(aclrtSetCurrentContext(previous_));
    }
}

std::shared_ptr<void> RetainAclContext(Device device) {
    auto *impl = GetDeviceGuardImpl(device.type());
    const auto &context = GetAscendStream(impl->GetStream(device)).context;
    return std::shared_ptr<void>(context, context->handle);
}

aclrtStream GetAclStream(Device device) {
    auto *impl = GetDeviceGuardImpl(device.type());
    return GetAclStream(impl->GetStream(device));
}

aclrtStream GetAclStream(Stream *stream) { return GetAscendStream(stream).handle; }

INFINI_TRAIN_REGISTER_DEVICE_GUARD_IMPL(Device::DeviceType::kPrivateUse1, AscendGuardImpl)

} // namespace infini_train::core::ascend
