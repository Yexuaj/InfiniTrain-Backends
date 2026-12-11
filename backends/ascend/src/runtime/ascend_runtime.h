#pragma once

#include <memory>

#include "acl/acl.h"
#include "glog/logging.h"

#include "infini_train/include/device.h"

namespace infini_train::core {
class Stream;
}

namespace infini_train::core::ascend {

// Retains the native context and runtime until the last device resource is released.
std::shared_ptr<void> RetainAclContext(Device device);
std::shared_ptr<void> RetainAclContext(Stream *stream);
aclrtStream GetAclStream(Device device);
aclrtStream GetAclStream(Stream *stream);

class ScopedAclContext {
public:
    explicit ScopedAclContext(aclrtContext context);
    ScopedAclContext(const ScopedAclContext &) = delete;
    ScopedAclContext &operator=(const ScopedAclContext &) = delete;
    ~ScopedAclContext();

private:
    const aclrtContext context_;
    aclrtContext previous_ = nullptr;
};

} // namespace infini_train::core::ascend

#define INFINI_ASCEND_CHECK(expr)                                                                                      \
    do {                                                                                                               \
        const auto status = (expr);                                                                                    \
        CHECK_EQ(status, ACL_SUCCESS) << #expr << ": " << aclGetRecentErrMsg();                                        \
    } while (false)
