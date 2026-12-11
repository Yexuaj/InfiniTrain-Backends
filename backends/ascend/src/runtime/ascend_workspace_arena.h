#pragma once

#include <cstddef>
#include <memory>
#include <mutex>

#include "infini_train/include/device.h"

namespace infini_train::core {
class Stream;
}

namespace infini_train::core::ascend {
namespace detail {
struct Workspace;
}

class WorkspaceLease {
public:
    WorkspaceLease(const WorkspaceLease &) = delete;
    WorkspaceLease &operator=(const WorkspaceLease &) = delete;

    void *Data() const { return data_; }

private:
    friend WorkspaceLease AcquireWorkspace(Device device, Stream *stream, size_t size);
    WorkspaceLease() = default;
    WorkspaceLease(std::shared_ptr<detail::Workspace> workspace, std::unique_lock<std::mutex> lock, void *data);

    std::shared_ptr<detail::Workspace> workspace_;
    std::unique_lock<std::mutex> lock_;
    void *data_ = nullptr;
};

// Keep the lease until the launch has been submitted so growth cannot retire
// workspace handed out to another host thread on this stream.
WorkspaceLease AcquireWorkspace(Device device, Stream *stream, size_t size);

// Synchronizes ACL work and releases all cached workspace buffers at backend
// shutdown, before the ACL runtime and contexts are released.
void ReleaseAllWorkspaces();

} // namespace infini_train::core::ascend
