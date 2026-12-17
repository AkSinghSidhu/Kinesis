#pragma once

#include <cstdint>

namespace kinesis {

enum class BehaviorId : std::uint32_t {
    Balance       = 100,
    FallReflex    = 200,
    HitReaction   = 300,
    BlastResponse = 310,
    Grab          = 320,
    PanicFire     = 330,
    InjuryRelax   = 400
};

}  // namespace kinesis
