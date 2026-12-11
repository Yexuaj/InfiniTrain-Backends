#include "infini_train_ascend/backend.h"

#include <mutex>

#include "infini_train/include/core/privateuse1_backend.h"
#include "infini_train/include/datatype.h"

namespace infini_train::ascend {

void RegisterBackend() {
    static std::once_flag once;
    std::call_once(once, []() {
        core::RegisterPrivateUse1Backend({.name = "ascend", .default_autocast_dtype = DataType::kBFLOAT16});
    });
}

} // namespace infini_train::ascend
