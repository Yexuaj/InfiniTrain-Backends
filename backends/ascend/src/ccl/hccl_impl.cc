#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "aclnnop/aclnn_mul.h"
#include "hccl/hccl.h"

#include "infini_train/include/core/ccl/ccl.h"
#include "infini_train/include/core/ccl/ccl_common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"
#include "kernels/aclnn_utils.h"
#include "runtime/ascend_memory_pool.h"
#include "runtime/ascend_runtime.h"

namespace infini_train::core::ascend {
namespace {

using nn::parallel::comm::ReduceOpType;
using kernels::ascend::AclTensor;
using kernels::ascend::DescribeFloatingScalar;
using kernels::ascend::ToAclDtype;

std::mutex g_comm_init_mutex;

void CheckHccl(HcclResult status, const char *api) {
    CHECK_EQ(status, HCCL_SUCCESS) << api << ": " << HcclGetErrorString(status);
}

bool ShouldSerializeCommInit() {
    static const bool enabled = []() {
        const char *value = std::getenv("INFINI_ASCEND_SERIALIZE_COMM_INIT");
        return value == nullptr
               || (std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0
                   && std::strcmp(value, "FALSE") != 0);
    }();
    return enabled;
}

bool ShouldSynchronizeCollective(const char *kind) {
    static const std::string configured = []() {
        const char *value = std::getenv("INFINI_ASCEND_SYNC_COLLECTIVES");
        return std::string(value == nullptr ? "" : value);
    }();

    if (configured == "all") {
        return true;
    }

    const std::string token = "," + configured + ",";
    const std::string expected = "," + std::string(kind) + ",";
    return token.find(expected) != std::string::npos;
}

void SynchronizeCollectiveStream(aclrtStream stream, const char *kind) {
    if (ShouldSynchronizeCollective(kind)) {
        INFINI_ASCEND_CHECK(aclrtSynchronizeStream(stream));
    }
}

class HcclUniqueId final : public CclUniqueId {
public:
    explicit HcclUniqueId(Device device) : device_(device) {}

    size_t Size() const override { return sizeof(info_); }
    const void *Data() const override { return &root_info(); }

    void Load(const void *src, size_t size) override {
        CHECK_NOTNULL(src);
        CHECK_EQ(size, Size());
        std::memcpy(&info_, src, size);
        ready_ = true;
    }

    void Reset(Device device) {
        device_ = device;
        ready_ = false;
    }

    const HcclRootInfo &root_info() const {
        if (!ready_) {
            // ProcessGroup creates an ID object on every rank, but only the writer generates root info.
            DeviceGuard guard(device_);
            info_ = {};
            CheckHccl(HcclGetRootInfo(&info_), "HcclGetRootInfo");
            ready_ = true;
        }
        return info_;
    }

private:
    Device device_;
    mutable HcclRootInfo info_{};
    mutable bool ready_ = false;
};

HcclDataType ToHcclDtype(DataType dtype) {
    switch (dtype) {
    case DataType::kFLOAT32:
        return HCCL_DATA_TYPE_FP32;
    case DataType::kBFLOAT16:
        return HCCL_DATA_TYPE_BFP16;
    case DataType::kUINT8:
        return HCCL_DATA_TYPE_UINT8;
    default:
        LOG(FATAL) << "Ascend collectives support FP32, BF16, and UINT8";
        return HCCL_DATA_TYPE_RESERVED;
    }
}

HcclReduceOp ToHcclReduceOp(ReduceOpType op) {
    switch (op) {
    case ReduceOpType::kSum:
    case ReduceOpType::kAvg:
        return HCCL_REDUCE_SUM;
    case ReduceOpType::kMax:
        return HCCL_REDUCE_MAX;
    case ReduceOpType::kMin:
        return HCCL_REDUCE_MIN;
    default:
        LOG(FATAL) << "Ascend collectives support SUM, MAX, MIN, and AVG";
        return HCCL_REDUCE_RESERVED;
    }
}

thread_local int g_hccl_group_depth = 0;
std::mutex g_peer_access_mutex;
std::map<std::pair<int32_t, int32_t>, bool> g_peer_access_cache;

bool EnsurePeerAccess(int32_t dst_device, aclrtContext dst_context, int32_t src_device) {
    if (dst_device == src_device) {
        return true;
    }
    std::lock_guard lock(g_peer_access_mutex);
    const auto key = std::pair{dst_device, src_device};
    if (const auto it = g_peer_access_cache.find(key); it != g_peer_access_cache.end()) {
        return it->second;
    }

    ScopedAclContext guard(dst_context);
    int32_t can_access = 0;
    const bool enabled = aclrtDeviceCanAccessPeer(&can_access, dst_device, src_device) == ACL_SUCCESS
                         && can_access != 0 && aclrtDeviceEnablePeerAccess(src_device, 0) == ACL_SUCCESS;
    g_peer_access_cache.emplace(key, enabled);
    return enabled;
}

void CopyD2DOnStream(void *dst, const void *src, size_t bytes, aclrtStream stream) {
    constexpr size_t alignment = 64;
    if (reinterpret_cast<uintptr_t>(src) % alignment == 0 && reinterpret_cast<uintptr_t>(dst) % alignment == 0) {
        INFINI_ASCEND_CHECK(aclrtMemcpyAsync(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream));
    } else {
        INFINI_ASCEND_CHECK(aclrtSynchronizeStream(stream));
        INFINI_ASCEND_CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE));
    }
}

// Single-process P2P (both standalone and grouped) uses this mailbox so Send completes after
// staging on the source stream and grouped/standalone calls always match across ranks.
class LocalP2PMailbox {
public:
    LocalP2PMailbox(const std::vector<int32_t> &devices, std::vector<std::shared_ptr<void>> contexts)
        : devices_(devices), contexts_(std::move(contexts)), peer_access_(devices.size(), std::vector<bool>(devices.size())),
          channels_(devices.size() * devices.size()), free_slots_(devices.size()),
          free_consumed_events_(devices.size()), retired_(devices.size()) {
        for (size_t dst = 0; dst < devices.size(); ++dst) {
            for (size_t src = 0; src < devices.size(); ++src) {
                peer_access_[dst][src] = EnsurePeerAccess(devices[dst], contexts_[dst].get(), devices[src]);
            }
        }
    }

    ~LocalP2PMailbox() { Close(); }

    void Send(int src, int dst, const void *buffer, size_t count, DataType dtype, aclrtStream stream) {
        const auto bytes = TransferSize(count, dtype);
        Transfer transfer(*this);
        auto &channel = GetChannel(src, dst);
        std::lock_guard send_lock(channel.send_mutex);

        std::vector<StagingSlot> evicted;
        auto slot = AcquireSlot(src, bytes, evicted);
        {
            ScopedAclContext guard(contexts_[src].get());
            for (const auto &unused : evicted) {
                FreeSlot(unused);
            }
            if (slot.staging == nullptr) {
                auto alloc_status = aclrtMalloc(&slot.staging, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
                if (alloc_status != ACL_SUCCESS) {
                    ReclaimAscendMemoryPool(Device(Device::DeviceType::kPrivateUse1, devices_[src]));
                    ReleaseIdleSlots(src);
                    alloc_status = aclrtMalloc(&slot.staging, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
                }
                INFINI_ASCEND_CHECK(alloc_status);
                slot.capacity = bytes;
                INFINI_ASCEND_CHECK(aclrtCreateEventExWithFlag(&slot.ready_event, ACL_EVENT_SYNC));
            }
            CopyD2DOnStream(slot.staging, buffer, bytes, stream);
            INFINI_ASCEND_CHECK(aclrtRecordEvent(slot.ready_event, stream));
            SynchronizeCollectiveStream(stream, "pp");
        }
        {
            std::lock_guard lock(mutex_);
            channel.queue.push_back({slot, bytes, dtype});
        }
        cv_.notify_all();
    }

    void Recv(int dst, int src, void *buffer, size_t count, DataType dtype, aclrtStream stream) {
        const auto bytes = TransferSize(count, dtype);
        Transfer transfer(*this);
        auto &channel = GetChannel(src, dst);
        std::lock_guard recv_lock(channel.recv_mutex);

        Message msg;
        aclrtEvent consumed = nullptr;
        {
            std::unique_lock lock(mutex_);
            cv_.wait(lock, [&] { return closed_ || !channel.queue.empty(); });
            CHECK(!channel.queue.empty()) << "LocalP2PMailbox closed while waiting for Recv";
            msg = channel.queue.front();
            channel.queue.pop_front();
            auto &events = free_consumed_events_[dst];
            if (!events.empty()) {
                consumed = events.back();
                events.pop_back();
            }
        }

        CHECK_EQ(msg.bytes, bytes);
        CHECK(msg.dtype == dtype);
        {
            // CANN 9.2 can accept a cross-device StreamWaitEvent without ordering the device copy.
            ScopedAclContext guard(contexts_[src].get());
            INFINI_ASCEND_CHECK(aclrtSynchronizeEvent(msg.slot.ready_event));
        }
        {
            ScopedAclContext guard(contexts_[dst].get());
            if (peer_access_[dst][src]) {
                CopyD2DOnStream(buffer, msg.slot.staging, bytes, stream);
            } else {
                std::vector<uint8_t> host(bytes);
                {
                    ScopedAclContext src_guard(contexts_[src].get());
                    INFINI_ASCEND_CHECK(aclrtMemcpy(host.data(), bytes, msg.slot.staging, bytes,
                                                     ACL_MEMCPY_DEVICE_TO_HOST));
                }
                INFINI_ASCEND_CHECK(aclrtSynchronizeStream(stream));
                INFINI_ASCEND_CHECK(aclrtMemcpy(buffer, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
            }
            if (consumed == nullptr) {
                INFINI_ASCEND_CHECK(aclrtCreateEventExWithFlag(&consumed, ACL_EVENT_SYNC));
            }
            INFINI_ASCEND_CHECK(aclrtRecordEvent(consumed, stream));
            SynchronizeCollectiveStream(stream, "pp");
        }
        {
            std::lock_guard lock(mutex_);
            retired_[src].push_back({msg.slot, dst, consumed});
        }
    }

    void Close() {
        std::call_once(close_once_, [this] {
            decltype(retired_) retired;
            decltype(free_slots_) free_slots;
            decltype(free_consumed_events_) free_events;
            decltype(channels_) channels;
            {
                std::unique_lock lock(mutex_);
                closed_ = true;
                cv_.notify_all();
                cv_.wait(lock, [this] { return active_transfers_ == 0; });
                retired.swap(retired_);
                free_slots.swap(free_slots_);
                free_events.swap(free_consumed_events_);
                channels.swap(channels_);
            }

            const auto ranks = contexts_.size();
            for (size_t src = 0; src < ranks; ++src) {
                for (const auto &entry : retired[src]) {
                    ScopedAclContext guard(contexts_[entry.dst].get());
                    INFINI_ASCEND_CHECK(aclrtSynchronizeEvent(entry.consumed_event));
                    INFINI_ASCEND_CHECK(aclrtDestroyEvent(entry.consumed_event));
                }
                ScopedAclContext guard(contexts_[src].get());
                for (const auto &entry : retired[src]) {
                    FreeSlot(entry.slot);
                }
                for (const auto &slot : free_slots[src]) {
                    FreeSlot(slot);
                }
                for (size_t dst = 0; dst < ranks; ++dst) {
                    for (const auto &msg : channels[src * ranks + dst].queue) {
                        INFINI_ASCEND_CHECK(aclrtSynchronizeEvent(msg.slot.ready_event));
                        FreeSlot(msg.slot);
                    }
                }
                for (auto event : free_events[src]) {
                    INFINI_ASCEND_CHECK(aclrtDestroyEvent(event));
                }
            }
        });
    }

private:
    struct StagingSlot {
        void *staging = nullptr;
        size_t capacity = 0;
        aclrtEvent ready_event = nullptr;
    };

    struct Message {
        StagingSlot slot;
        size_t bytes;
        DataType dtype;
    };

    struct RetiredSlot {
        StagingSlot slot;
        int dst;
        aclrtEvent consumed_event;
    };

    struct Channel {
        std::mutex send_mutex;
        std::mutex recv_mutex;
        std::deque<Message> queue;
    };

    class Transfer {
    public:
        explicit Transfer(LocalP2PMailbox &mailbox) : mailbox_(mailbox) {
            std::lock_guard lock(mailbox_.mutex_);
            CHECK(!mailbox_.closed_);
            ++mailbox_.active_transfers_;
        }
        Transfer(const Transfer &) = delete;
        Transfer &operator=(const Transfer &) = delete;

        ~Transfer() {
            std::lock_guard lock(mailbox_.mutex_);
            if (--mailbox_.active_transfers_ == 0 && mailbox_.closed_) {
                mailbox_.cv_.notify_all();
            }
        }

    private:
        LocalP2PMailbox &mailbox_;
    };

    static size_t TransferSize(size_t count, DataType dtype) {
        const auto element_size = kDataTypeToSize.at(dtype);
        CHECK_LE(count, std::numeric_limits<size_t>::max() / element_size);
        return count * element_size;
    }

    Channel &GetChannel(int src, int dst) {
        const auto ranks = static_cast<int>(contexts_.size());
        CHECK_GE(src, 0);
        CHECK_LT(src, ranks);
        CHECK_GE(dst, 0);
        CHECK_LT(dst, ranks);
        return channels_[static_cast<size_t>(src) * ranks + dst];
    }

    static void FreeSlot(const StagingSlot &slot) {
        INFINI_ASCEND_CHECK(aclrtDestroyEvent(slot.ready_event));
        INFINI_ASCEND_CHECK(aclrtFree(slot.staging));
    }

    // Called with mutex_ held.
    void RecycleCompletedSlots(int src) {
        auto &free = free_slots_[src];
        auto &retired = retired_[src];
        // Only the destination completion event makes a staging buffer safe to reuse.
        std::erase_if(retired, [&](const RetiredSlot &entry) {
            ScopedAclContext guard(contexts_[entry.dst].get());
            aclrtEventRecordedStatus ev_status;
            INFINI_ASCEND_CHECK(aclrtQueryEventStatus(entry.consumed_event, &ev_status));
            if (ev_status != ACL_EVENT_RECORDED_STATUS_COMPLETE) {
                return false;
            }
            free_consumed_events_[entry.dst].push_back(entry.consumed_event);
            free.push_back(entry.slot);
            return true;
        });
    }

    void ReleaseIdleSlots(int src) {
        std::vector<StagingSlot> unused;
        {
            std::lock_guard lock(mutex_);
            RecycleCompletedSlots(src);
            unused.swap(free_slots_[src]);
        }
        // Send has selected the source ACL context.
        for (const auto &slot : unused) {
            FreeSlot(slot);
        }
    }

    StagingSlot AcquireSlot(int src, size_t bytes, std::vector<StagingSlot> &evicted) {
        std::lock_guard lock(mutex_);
        RecycleCompletedSlots(src);
        auto &free = free_slots_[src];

        const auto max_capacity = std::max(size_t{4096}, bytes + std::min(bytes, std::numeric_limits<size_t>::max() - bytes));
        auto best = free.end();
        for (auto it = free.begin(); it != free.end(); ++it) {
            if (it->capacity >= bytes && it->capacity <= max_capacity
                && (best == free.end() || it->capacity < best->capacity)) {
                best = it;
            }
        }
        StagingSlot result;
        if (best != free.end()) {
            result = *best;
            free.erase(best);
        }

        // Bound the idle cache per source. In-flight payloads must stay live until their receives complete.
        constexpr size_t cache_limit = 128 * 1024 * 1024;
        size_t retained_bytes = 0;
        std::erase_if(free, [&](const StagingSlot &slot) {
            if (slot.capacity > cache_limit - retained_bytes) {
                evicted.push_back(slot);
                return true;
            }
            retained_bytes += slot.capacity;
            return false;
        });
        return result;
    }

    const std::vector<int32_t> devices_;
    const std::vector<std::shared_ptr<void>> contexts_;
    std::vector<std::vector<bool>> peer_access_;
    std::deque<Channel> channels_;
    std::vector<std::vector<StagingSlot>> free_slots_;
    std::vector<std::vector<aclrtEvent>> free_consumed_events_;
    std::vector<std::vector<RetiredSlot>> retired_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::once_flag close_once_;
    size_t active_transfers_ = 0;
    bool closed_ = false;
};

struct PendingLocalRecv {
    std::shared_ptr<LocalP2PMailbox> mailbox;
    int dst = 0;
    int src = 0;
    void *buffer = nullptr;
    size_t count = 0;
    DataType dtype = DataType::kFLOAT32;
    aclrtStream stream = nullptr;
};

thread_local std::vector<PendingLocalRecv> g_pending_local_recvs;

class HcclHandle {
public:
    HcclHandle(HcclComm handle, std::shared_ptr<void> context, std::shared_ptr<LocalP2PMailbox> local_p2p, int rank)
        : handle_(CHECK_NOTNULL(handle)), context_(std::move(context)), local_p2p_(std::move(local_p2p)), rank_(rank) {}

    ~HcclHandle() { Close(); }

    HcclComm handle() const { return CHECK_NOTNULL(handle_); }
    const std::shared_ptr<LocalP2PMailbox> &local_p2p() const { return local_p2p_; }
    int rank() const { return rank_; }

    void Reduce(const void *sendbuff, void *recvbuff, size_t count, DataType dtype, ReduceOpType op,
                int root, aclrtStream stream) {
        ScopedAclContext guard(context_.get());
        CheckHccl(HcclReduce(const_cast<void *>(sendbuff), recvbuff, count, ToHcclDtype(dtype),
                             ToHcclReduceOp(op), static_cast<uint32_t>(root), handle(), stream),
                  "HcclReduce");
        if (rank_ == root && op == ReduceOpType::kAvg && IsFloatingPointDType(dtype)) {
            ScaleMean(recvbuff, count, dtype, stream);
        }
        SynchronizeCollectiveStream(stream, "reduce");
    }

    void Broadcast(const void *sendbuff, void *recvbuff, size_t count, DataType dtype, int root, aclrtStream stream) {
        ScopedAclContext guard(context_.get());
        // HCCL broadcasts in place. Stage the root input when the buffers differ.
        if (rank_ == root && sendbuff != nullptr && sendbuff != recvbuff) {
            CopyD2DOnStream(recvbuff, sendbuff, count * kDataTypeToSize.at(dtype), stream);
        }
        CheckHccl(HcclBroadcast(recvbuff, count, ToHcclDtype(dtype), static_cast<uint32_t>(root), handle(), stream),
                  "HcclBroadcast");
    }

    void ScaleMean(void *buffer, size_t count, DataType dtype, aclrtStream stream) {
        CHECK(dtype == DataType::kFLOAT32 || dtype == DataType::kBFLOAT16)
            << "Ascend AVG collectives support FP32 and BF16";
        ScopedAclContext guard(context_.get());
        uint32_t ranks = 0;
        CheckHccl(HcclGetRankSize(handle(), &ranks), "HcclGetRankSize");
        CHECK_GT(ranks, 0u);
        if (ranks == 1) {
            return;
        }

        CHECK_LE(count, static_cast<size_t>(std::numeric_limits<int64_t>::max()));
        const int64_t dims[]{static_cast<int64_t>(count)};
        const int64_t strides[]{1};
        AclTensor output(aclCreateTensor(dims, 1, ToAclDtype(dtype), strides, 0, ACL_FORMAT_ND, dims, 1, buffer),
                         aclDestroyTensor);
        CHECK(output != nullptr) << aclGetRecentErrMsg();
        auto factor = DescribeFloatingScalar(1.0f / ranks, DataType::kFLOAT32);
        uint64_t size = 0;
        aclOpExecutor *executor = nullptr;
        INFINI_ASCEND_CHECK(aclnnInplaceMulsGetWorkspaceSize(output.get(), factor.get(), &size, &executor));

        // Queue the scaling before ProcessGroup records completion on this stream.
        std::lock_guard lock(workspaces_mutex_);
        void *scratch = nullptr;
        if (size != 0) {
            auto &workspace = workspaces_[stream];
            if (size > workspace.capacity) {
                // Same-stream launches can reuse the allocation. Drain that stream before replacing it.
                if (workspace.data != nullptr) {
                    INFINI_ASCEND_CHECK(aclrtSynchronizeStream(stream));
                    INFINI_ASCEND_CHECK(aclrtFree(workspace.data));
                }
                INFINI_ASCEND_CHECK(aclrtMalloc(&workspace.data, size, ACL_MEM_MALLOC_HUGE_FIRST));
                workspace.capacity = size;
            }
            scratch = workspace.data;
        }
        INFINI_ASCEND_CHECK(aclnnInplaceMuls(scratch, size, executor, stream));
    }

    void Close(bool synchronize = false) {
        if (handle_ != nullptr) {
            if (local_p2p_) {
                local_p2p_->Close();
            }
            ScopedAclContext guard(context_.get());
            if (synchronize || !workspaces_.empty()) {
                INFINI_ASCEND_CHECK(aclrtSynchronizeDevice());
            }
            CheckHccl(HcclCommDestroy(handle_), "HcclCommDestroy");
            handle_ = nullptr;
            for (const auto &[stream, workspace] : workspaces_) {
                INFINI_ASCEND_CHECK(aclrtFree(workspace.data));
            }
            workspaces_.clear();
        }
    }

private:
    struct Workspace {
        void *data = nullptr;
        uint64_t capacity = 0;
    };

    HcclComm handle_;
    const std::shared_ptr<void> context_;
    const std::shared_ptr<LocalP2PMailbox> local_p2p_;
    const int rank_;
    std::mutex workspaces_mutex_;
    std::unordered_map<aclrtStream, Workspace> workspaces_;
};

class HcclCommunicator final : public CclComm {
public:
    explicit HcclCommunicator(std::shared_ptr<HcclHandle> handle) : handle_(std::move(handle)) {}

    HcclHandle &native() const { return *handle_; }

private:
    const std::shared_ptr<HcclHandle> handle_;
};

HcclHandle &GetHcclHandle(const CclComm *comm) {
    return CHECK_NOTNULL(dynamic_cast<const HcclCommunicator *>(comm))->native();
}

struct PendingRootedCollective {
    HcclHandle &native;
    const void *sendbuff;
    void *recvbuff;
    size_t count;
    DataType dtype;
    int root;
    aclrtStream stream;
    std::optional<ReduceOpType> reduce_op;

    void Submit() const {
        if (reduce_op) {
            native.Reduce(sendbuff, recvbuff, count, dtype, *reduce_op, root, stream);
        } else {
            native.Broadcast(sendbuff, recvbuff, count, dtype, root, stream);
        }
    }
};

thread_local std::vector<PendingRootedCollective> g_pending_rooted_collectives;

void SubmitOrEnqueue(PendingRootedCollective op) {
    // CANN 9.2.0 grouped replay can corrupt Reduce parameters or hang Broadcast.
    if (g_hccl_group_depth > 0) {
        g_pending_rooted_collectives.push_back(op);
    } else {
        op.Submit();
    }
}

void SubmitPendingRootedCollectives(const std::vector<PendingRootedCollective> &pending) {
    std::map<HcclComm, std::vector<const PendingRootedCollective *>> by_comm;
    for (const auto &op : pending) {
        by_comm[op.native.handle()].push_back(&op);
    }
    const auto submit = [](const auto &ops) {
        for (const auto *op : ops) {
            op->Submit();
        }
    };
    if (by_comm.size() == 1) {
        submit(by_comm.begin()->second);
        return;
    }

    // Standalone HCCL calls can rendezvous during submission. Start all ranks
    // together, and cancel before submission if a worker cannot be created.
    std::promise<bool> start;
    const auto ready = start.get_future().share();
    std::vector<std::exception_ptr> errors(by_comm.size());
    std::vector<std::jthread> workers;
    workers.reserve(by_comm.size());
    try {
        for (const auto &[comm, ops] : by_comm) {
            auto &error = errors[workers.size()];
            workers.emplace_back([&, ops = &ops] {
                if (ready.get()) {
                    try {
                        submit(*ops);
                    } catch (...) {
                        error = std::current_exception();
                    }
                }
            });
        }
    } catch (...) {
        start.set_value(false);
        throw;
    }
    start.set_value(true);
    for (auto &worker : workers) {
        worker.join();
    }
    for (const auto &error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
}

class HcclImpl final : public CclImpl {
public:
    Device::DeviceType Type() const override { return Device::DeviceType::kPrivateUse1; }

    // ProcessGroup records its completion event after GroupEnd submits the grouped sends and receives.
    void GroupStart() const override {
        CheckHccl(HcclGroupStart(), "HcclGroupStart");
        ++g_hccl_group_depth;
    }

    void GroupEnd() const override {
        CHECK_GT(g_hccl_group_depth, 0);
        --g_hccl_group_depth;
        CheckHccl(HcclGroupEnd(), "HcclGroupEnd");
        if (g_hccl_group_depth != 0) {
            return;
        }
        if (!g_pending_rooted_collectives.empty()) {
            auto pending = std::exchange(g_pending_rooted_collectives, {});
            try {
                SubmitPendingRootedCollectives(pending);
            } catch (const std::exception &error) {
                LOG(FATAL) << "Failed to submit grouped Ascend collectives: " << error.what();
            } catch (...) {
                LOG(FATAL) << "Failed to submit grouped Ascend collectives";
            }
        }
        if (!g_pending_local_recvs.empty()) {
            auto pending = std::move(g_pending_local_recvs);
            g_pending_local_recvs.clear();
            for (const auto &op : pending) {
                op.mailbox->Recv(op.dst, op.src, op.buffer, op.count, op.dtype, op.stream);
            }
        }
    }

    void GetUniqueId(CclUniqueId **unique_id) const override {
        CHECK_NOTNULL(unique_id);
        auto device = GetDeviceGuardImpl(Type())->GetDevice();
        if (device.index() < 0) {
            // InitMultiProcess requests the ID before its per-rank DeviceGuard.
            device = Device(Type(), nn::parallel::global::GetDeviceIndex(0));
        }
        if (*unique_id == nullptr) {
            *unique_id = new HcclUniqueId(device);
        } else {
            CHECK_NOTNULL(dynamic_cast<HcclUniqueId *>(*unique_id))->Reset(device);
        }
    }

    void CommInitRank(CclComm **comm, int nranks, const CclUniqueId &unique_id, int rank) const override {
        CHECK_NOTNULL(comm);
        CHECK(*comm == nullptr);
        CHECK_GT(nranks, 0);
        CHECK_GE(rank, 0);
        CHECK_LT(rank, nranks);
        auto device = GetDeviceGuardImpl(Type())->GetDevice();
        CHECK_GE(device.index(), 0) << "Select the rank's Ascend device before initializing HCCL";
        const auto &info = CHECK_NOTNULL(dynamic_cast<const HcclUniqueId *>(&unique_id))->root_info();
        auto context = RetainAclContext(device);
        ScopedAclContext guard(context.get());
        HcclComm handle = nullptr;
        CheckHccl(HcclCommInitRootInfo(nranks, &info, rank, &handle), "HcclCommInitRootInfo");
        // Ranks in separate processes cannot share a mailbox and use native HCCL P2P.
        *comm = RegisterCommunicator(handle, std::move(context), nullptr, rank);
    }

    void CommInitAll(CclComm **comms, int ndev, const int *devlist) const override {
        CHECK_NOTNULL(comms);
        CHECK_NOTNULL(devlist);
        CHECK_GT(ndev, 0);
        std::unique_lock<std::mutex> init_lock(g_comm_init_mutex, std::defer_lock);
        if (ShouldSerializeCommInit()) {
            init_lock.lock();
        }
        auto *runtime = GetDeviceGuardImpl(Type());
        const int count = runtime->DeviceCount();
        CHECK_LE(ndev, count);

        std::vector<int32_t> devices(devlist, devlist + ndev);
        std::vector<bool> seen(count);
        std::vector<std::shared_ptr<void>> contexts;
        contexts.reserve(ndev);
        for (int rank = 0; rank < ndev; ++rank) {
            const auto index = devices[rank];
            CHECK_GE(index, 0);
            CHECK_LT(index, count);
            CHECK(!seen[index]) << "Duplicate HCCL device index " << index;
            seen[index] = true;
            CHECK(comms[rank] == nullptr);
            contexts.push_back(RetainAclContext(Device(Type(), index)));
        }

        std::vector<HcclComm> handles(ndev);
        aclrtContext previous = nullptr;
        INFINI_ASCEND_CHECK(aclrtGetCurrentContext(&previous));
        CheckHccl(HcclCommInitAll(devices.size(), devices.data(), handles.data()), "HcclCommInitAll");
        // HCCL can select devices internally. Restore the context tracked by DeviceGuard.
        INFINI_ASCEND_CHECK(aclrtSetCurrentContext(previous));
        auto local_p2p = std::make_shared<LocalP2PMailbox>(devices, contexts);
        for (int rank = 0; rank < ndev; ++rank) {
            comms[rank] = RegisterCommunicator(handles[rank], std::move(contexts[rank]), local_p2p, rank);
        }
    }

    void CommDestroy(CclComm *comm) const override {
        if (comm != nullptr) {
            CHECK_NOTNULL(dynamic_cast<HcclCommunicator *>(comm))->native().Close();
        }
    }

    void GetAsyncError(const CclComm *comm, CclStatus *async_error) const override {
        CHECK_NOTNULL(async_error);
        HcclResult status = HCCL_SUCCESS;
        const auto query_status = HcclGetCommAsyncError(GetHcclHandle(comm).handle(), &status);
        if (query_status != HCCL_SUCCESS) {
            status = query_status;
        }
        switch (status) {
        case HCCL_SUCCESS:
            *async_error = CclStatus::kSuccess;
            break;
        case HCCL_E_TIMEOUT:
            *async_error = CclStatus::kTimeout;
            break;
        default:
            LOG(ERROR) << "HCCL asynchronous error: " << HcclGetErrorString(status);
            *async_error = CclStatus::kError;
            break;
        }
    }

    void AllReduce(const void *sendbuff, void *recvbuff, size_t count, DataType dtype,
                   ReduceOpType reduce_op, const CclComm *comm, Stream *stream) const override {
        if (count == 0) {
            return;
        }
        auto &native = GetHcclHandle(comm);
        const auto acl_stream = GetAclStream(stream);
        CheckHccl(HcclAllReduce(const_cast<void *>(sendbuff), recvbuff, count, ToHcclDtype(dtype),
                               ToHcclReduceOp(reduce_op), native.handle(), acl_stream),
                  "HcclAllReduce");
        if (reduce_op == ReduceOpType::kAvg) {
            native.ScaleMean(recvbuff, count, dtype, acl_stream);
        }
        SynchronizeCollectiveStream(acl_stream, "ar");
    }

    void Reduce(const void *sendbuff, void *recvbuff, size_t count, DataType dtype, ReduceOpType reduce_op,
                int root, const CclComm *comm, Stream *stream) const override {
        if (count == 0) {
            return;
        }
        CHECK_GE(root, 0);
        SubmitOrEnqueue({GetHcclHandle(comm), sendbuff, recvbuff, count, dtype, root, GetAclStream(stream),
                         reduce_op});
    }

    void Broadcast(const void *sendbuff, void *recvbuff, size_t count, DataType dtype, int root,
                   const CclComm *comm, Stream *stream) const override {
        if (count == 0) {
            return;
        }
        CHECK_GE(root, 0);
        SubmitOrEnqueue({GetHcclHandle(comm), sendbuff, recvbuff, count, dtype, root, GetAclStream(stream),
                         std::nullopt});
    }

    void AllGather(const void *sendbuff, void *recvbuff, size_t count, DataType dtype, const CclComm *comm,
                   Stream *stream) const override {
        if (count == 0) {
            return;
        }
        CheckHccl(HcclAllGather(const_cast<void *>(sendbuff), recvbuff, count, ToHcclDtype(dtype),
                               GetHcclHandle(comm).handle(), GetAclStream(stream)),
                  "HcclAllGather");
        SynchronizeCollectiveStream(GetAclStream(stream), "ag");
    }

    void ReduceScatter(const void *sendbuff, void *recvbuff, size_t recv_count, DataType dtype,
                       ReduceOpType reduce_op, const CclComm *comm, Stream *stream) const override {
        if (recv_count == 0) {
            return;
        }
        auto &native = GetHcclHandle(comm);
        const auto acl_stream = GetAclStream(stream);
        // HCCL takes the number of elements in one rank's output shard.
        CheckHccl(HcclReduceScatter(const_cast<void *>(sendbuff), recvbuff, recv_count, ToHcclDtype(dtype),
                                   ToHcclReduceOp(reduce_op), native.handle(), acl_stream),
                  "HcclReduceScatter");
        if (reduce_op == ReduceOpType::kAvg) {
            native.ScaleMean(recvbuff, recv_count, dtype, acl_stream);
        }
        SynchronizeCollectiveStream(acl_stream, "rs");
    }

    void Send(const void *buffer, size_t count, DataType dtype, int peer, const CclComm *comm,
              Stream *stream) const override {
        if (count == 0) {
            return;
        }
        CHECK_GE(peer, 0);
        const auto acl_stream = GetAclStream(stream);
        auto &native = GetHcclHandle(comm);
        if (native.local_p2p() != nullptr) {
            native.local_p2p()->Send(native.rank(), peer, buffer, count, dtype, acl_stream);
            return;
        }
        CheckHccl(HcclSend(const_cast<void *>(buffer), count, ToHcclDtype(dtype), peer, native.handle(), acl_stream),
                  "HcclSend");
        if (g_hccl_group_depth == 0) {
            SynchronizeCollectiveStream(acl_stream, "pp");
        }
    }

    void Recv(void *buffer, size_t count, DataType dtype, int peer, const CclComm *comm, Stream *stream) const override {
        if (count == 0) {
            return;
        }
        CHECK_GE(peer, 0);
        const auto acl_stream = GetAclStream(stream);
        auto &native = GetHcclHandle(comm);
        if (native.local_p2p() != nullptr) {
            if (g_hccl_group_depth > 0) {
                g_pending_local_recvs.push_back(
                    {native.local_p2p(), native.rank(), peer, buffer, count, dtype, acl_stream});
                return;
            }
            // ProcessGroup::Recv records work->done_event() immediately after this call returns,
            // so ungrouped Recv must enqueue the destination copy before returning. Concurrent
            // Recv-before-Send across ranks must be grouped with BatchSendRecv.
            native.local_p2p()->Recv(native.rank(), peer, buffer, count, dtype, acl_stream);
            return;
        }
        CheckHccl(HcclRecv(buffer, count, ToHcclDtype(dtype), peer, native.handle(), acl_stream), "HcclRecv");
        if (g_hccl_group_depth == 0) {
            SynchronizeCollectiveStream(acl_stream, "pp");
        }
    }

private:
    CclComm *RegisterCommunicator(HcclComm comm, std::shared_ptr<void> context,
                                  std::shared_ptr<LocalP2PMailbox> local_p2p, int rank) const {
        // The factory can outlive HCCL's process state. Register cleanup after HCCL initialization.
        std::call_once(register_shutdown_, []() { CHECK_EQ(std::atexit(ShutdownAtExit), 0); });
        auto handle = std::make_shared<HcclHandle>(comm, std::move(context), std::move(local_p2p), rank);
        std::lock_guard lock(communicators_mutex_);
        std::erase_if(communicators_, [](const auto &entry) { return entry.expired(); });
        communicators_.emplace_back(handle);
        return new HcclCommunicator(std::move(handle));
    }

    static void ShutdownAtExit() {
        auto *impl = static_cast<HcclImpl *>(CclImplRegistry::Instance().Get(Device::DeviceType::kPrivateUse1));
        std::lock_guard lock(impl->communicators_mutex_);
        for (const auto &weak : impl->communicators_) {
            if (auto handle = weak.lock()) {
                handle->Close(/*synchronize=*/true);
            }
        }
    }

    mutable std::once_flag register_shutdown_;
    mutable std::mutex communicators_mutex_;
    mutable std::vector<std::weak_ptr<HcclHandle>> communicators_;
};

INFINI_TRAIN_REGISTER_CCL_IMPL(Device::DeviceType::kPrivateUse1, HcclImpl)

} // namespace
} // namespace infini_train::core::ascend
