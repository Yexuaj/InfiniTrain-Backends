#include "runtime/ascend_workspace_arena.h"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include "infini_train/include/core/runtime/device_guard.h"

#include "runtime/ascend_runtime.h"

namespace infini_train::core::ascend {
namespace detail {

struct Workspace {
    std::mutex mutex;
    void *data = nullptr;
    size_t capacity = 0;
    std::shared_ptr<void> context;
};

} // namespace detail
namespace {

using WorkspaceKey = std::pair<int8_t, aclrtStream>;
using Workspaces = std::map<WorkspaceKey, std::shared_ptr<detail::Workspace>>;

struct WorkspaceArenaState {
    std::mutex mutex;
    Workspaces workspaces;
};

WorkspaceArenaState &GetWorkspaceArenaState() {
    // Intentionally leaked so static destruction cannot call ACL after
    // aclFinalize(). ReleaseAllWorkspaces performs the explicit cleanup.
    static auto *state = new WorkspaceArenaState();
    return *state;
}

std::shared_ptr<detail::Workspace> GetWorkspace(const WorkspaceKey &key) {
    auto &state = GetWorkspaceArenaState();
    std::lock_guard lock(state.mutex);
    auto &workspace = state.workspaces[key];
    if (workspace == nullptr) {
        workspace = std::make_shared<detail::Workspace>();
    }
    return workspace;
}

} // namespace

WorkspaceLease::WorkspaceLease(std::shared_ptr<detail::Workspace> workspace, std::unique_lock<std::mutex> lock,
                               void *data)
    : workspace_(std::move(workspace)), lock_(std::move(lock)), data_(data) {}

WorkspaceLease AcquireWorkspace(Device device, Stream *stream, size_t size) {
    if (size == 0) {
        return {};
    }

    auto workspace = GetWorkspace({device.index(), GetAclStream(stream)});
    std::unique_lock lock(workspace->mutex);

    if (workspace->capacity < size) {
        if (workspace->context == nullptr) {
            workspace->context = RetainAclContext(stream);
        }
        auto *runtime = GetDeviceGuardImpl(device.type());
        if (workspace->data != nullptr) {
            // Previous launches have been submitted. Record retirement on their stream.
            runtime->FreeAsync(workspace->data, stream);
        }
        runtime->MallocAsync(&workspace->data, size, stream);
        workspace->capacity = size;
    }

    auto *data = workspace->data;
    return WorkspaceLease(std::move(workspace), std::move(lock), data);
}

void ReleaseAllWorkspaces() {
    auto &state = GetWorkspaceArenaState();
    Workspaces workspaces;
    {
        std::lock_guard lock(state.mutex);
        workspaces.swap(state.workspaces);
    }

    for (auto &[key, workspace] : workspaces) {
        std::lock_guard lock(workspace->mutex);
        if (workspace->context == nullptr) {
            continue;
        }

        const Device device(Device::DeviceType::kPrivateUse1, key.first);
        DeviceGuard device_guard(device);
        ScopedAclContext context_guard(workspace->context.get());
        INFINI_ASCEND_CHECK(aclrtSynchronizeDevice());

        auto *runtime = GetDeviceGuardImpl(device.type());
        if (workspace->data != nullptr) {
            runtime->Free(workspace->data);
        }
    }
}

} // namespace infini_train::core::ascend
