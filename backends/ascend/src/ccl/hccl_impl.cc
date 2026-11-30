#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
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
#include "runtime/ascend_runtime.h"

namespace infini_train::core::ascend {
namespace {

using nn::parallel::comm::ReduceOpType;
using kernels::ascend::AclTensor;
using kernels::ascend::DescribeFloatingScalar;
using kernels::ascend::ToAclDtype;

void CheckHccl(HcclResult status, const char *api) {
    CHECK_EQ(status, HCCL_SUCCESS) << api << ": " << HcclGetErrorString(status);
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
    default:
        LOG(FATAL) << "Ascend collectives support FP32 and BF16";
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
    default:
        LOG(FATAL) << "Ascend collectives support SUM, MAX, and AVG";
        return HCCL_REDUCE_RESERVED;
    }
}

class HcclHandle {
public:
    HcclHandle(HcclComm handle, std::shared_ptr<void> context)
        : handle_(CHECK_NOTNULL(handle)), context_(std::move(context)) {}

    ~HcclHandle() { Close(); }

    HcclComm handle() const { return CHECK_NOTNULL(handle_); }

    void ScaleMean(void *buffer, size_t count, DataType dtype, aclrtStream stream) {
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
                INFINI_ASCEND_CHECK(aclrtMalloc(&workspace.data, size, ACL_MEM_MALLOC_NORMAL_ONLY));
                workspace.capacity = size;
            }
            scratch = workspace.data;
        }
        INFINI_ASCEND_CHECK(aclnnInplaceMuls(scratch, size, executor, stream));
    }

    void Close(bool synchronize = false) {
        if (handle_ != nullptr) {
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

class HcclImpl final : public CclImpl {
public:
    Device::DeviceType Type() const override { return Device::DeviceType::kPrivateUse1; }

    // ProcessGroup records its completion event after GroupEnd submits the grouped sends and receives.
    void GroupStart() const override { CheckHccl(HcclGroupStart(), "HcclGroupStart"); }
    void GroupEnd() const override { CheckHccl(HcclGroupEnd(), "HcclGroupEnd"); }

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
        *comm = RegisterCommunicator(handle, std::move(context));
    }

    void CommInitAll(CclComm **comms, int ndev, const int *devlist) const override {
        CHECK_NOTNULL(comms);
        CHECK_NOTNULL(devlist);
        CHECK_GT(ndev, 0);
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
        for (int rank = 0; rank < ndev; ++rank) {
            comms[rank] = RegisterCommunicator(handles[rank], std::move(contexts[rank]));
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
    }

    void Broadcast(const void *sendbuff, void *recvbuff, size_t count, DataType dtype, int root,
                   const CclComm *comm, Stream *stream) const override {
        if (count == 0) {
            return;
        }
        CHECK_GE(root, 0);
        const auto root_rank = static_cast<uint32_t>(root);
        const auto hccl_dtype = ToHcclDtype(dtype);
        const auto hccl_comm = GetHcclHandle(comm).handle();
        const auto acl_stream = GetAclStream(stream);
        // HCCL broadcasts in place. Stage a separate root input into its output when needed.
        if (sendbuff != nullptr && sendbuff != recvbuff) {
            uint32_t rank = 0;
            CheckHccl(HcclGetRankId(hccl_comm, &rank), "HcclGetRankId");
            if (rank == root_rank) {
                const auto bytes = count * kDataTypeToSize.at(dtype);
                INFINI_ASCEND_CHECK(aclrtMemcpyAsync(recvbuff, bytes, sendbuff, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE,
                                                     acl_stream));
            }
        }
        CheckHccl(HcclBroadcast(recvbuff, count, hccl_dtype, root_rank, hccl_comm, acl_stream), "HcclBroadcast");
    }

    void AllGather(const void *sendbuff, void *recvbuff, size_t count, DataType dtype, const CclComm *comm,
                   Stream *stream) const override {
        if (count == 0) {
            return;
        }
        CheckHccl(HcclAllGather(const_cast<void *>(sendbuff), recvbuff, count, ToHcclDtype(dtype),
                               GetHcclHandle(comm).handle(), GetAclStream(stream)),
                  "HcclAllGather");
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
    }

    void Send(const void *buffer, size_t count, DataType dtype, int peer, const CclComm *comm,
              Stream *stream) const override {
        if (count == 0) {
            return;
        }
        CHECK_GE(peer, 0);
        CheckHccl(HcclSend(const_cast<void *>(buffer), count, ToHcclDtype(dtype), peer,
                           GetHcclHandle(comm).handle(), GetAclStream(stream)),
                  "HcclSend");
    }

    void Recv(void *buffer, size_t count, DataType dtype, int peer, const CclComm *comm, Stream *stream) const override {
        if (count == 0) {
            return;
        }
        CHECK_GE(peer, 0);
        CheckHccl(HcclRecv(buffer, count, ToHcclDtype(dtype), peer, GetHcclHandle(comm).handle(), GetAclStream(stream)),
                  "HcclRecv");
    }

private:
    CclComm *RegisterCommunicator(HcclComm comm, std::shared_ptr<void> context) const {
        // The factory can outlive HCCL's process state. Register cleanup after HCCL initialization.
        std::call_once(register_shutdown_, []() { CHECK_EQ(std::atexit(ShutdownAtExit), 0); });
        auto handle = std::make_shared<HcclHandle>(comm, std::move(context));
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
