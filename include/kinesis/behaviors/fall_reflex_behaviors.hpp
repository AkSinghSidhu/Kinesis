#pragma once

#include "kinesis/behaviors/behavior_ids.hpp"
#include "kinesis/sim/behavior.hpp"

#include <string_view>

namespace kinesis {

enum class FallReflexState : std::uint8_t {
    Idle = 0,
    CatchFall,
    HighFallWindmill,
    BraceImpact,
    Rolling,
    FoetalCurl
};

struct FallReflexConfig {
    Real highFallHeightThreshold{1.8f};   ///< Ground clearance triggering airborne windmilling (m)
    Real highFallSpeedThreshold{3.5f};    ///< Downward COM speed triggering windmilling (m/s)
    Real landingImpactSpeed{2.5f};        ///< Downward speed on contact that emits ImpactLanded (m/s)
    Real braceTimeHorizon{0.45f};         ///< Look-ahead raycast time for imminent collisions (s)
    Real braceSpeedThreshold{2.2f};       ///< Minimum speed to trigger obstacle bracing (m/s)
    Real rollSpeedThreshold{1.8f};        ///< Grounded horizontal speed favoring protective roll (m/s)
    Real rollOmegaThreshold{2.4f};        ///< Grounded pelvis angular speed favoring protective roll (rad/s)
    Real catchFallUprightThreshold{0.72f};
    Real catchFallPelvisHeight{0.68f};
    Real windmillFrequencyHz{2.6f};
};

/// Procedural fall-protection controller: catch-fall arm reaching, airborne windmilling,
/// raycast-driven impact bracing, protective rolling, and foetal curl.
class FallReflexBehavior final : public Behavior {
public:
    explicit FallReflexBehavior(const FallReflexConfig& config = {}) noexcept : config_(config) {}

    std::uint32_t id() const noexcept override { return static_cast<std::uint32_t>(BehaviorId::FallReflex); }
    const char* name() const noexcept override { return "FallReflex"; }
    int priority() const noexcept override { return static_cast<int>(BehaviorPriority::Reflex); }

    bool isActive() const noexcept override { return active_; }
    void setActive(bool active) noexcept override { active_ = active; }

    void reset() noexcept override;
    void update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) override;

    void setRealParameter(std::string_view key, Real value) noexcept override;
    void setBoolParameter(std::string_view key, bool value) noexcept override;

    const FallReflexConfig& config() const noexcept { return config_; }
    void setConfig(const FallReflexConfig& config) noexcept { config_ = config; }

    FallReflexState state() const noexcept { return state_; }
    void setFoetalCurl(bool enabled) noexcept { forceFoetalCurl_ = enabled; }
    bool isFoetalCurlForced() const noexcept { return forceFoetalCurl_; }

private:
    void setState(FallReflexState next, const BehaviorContext& ctx, Real value = 0.0f);
    void writeCatchFall(const BehaviorContext& ctx, BehaviorWriteBuffer& out) const noexcept;
    void writeHighFallWindmill(const BehaviorContext& ctx, BehaviorWriteBuffer& out) const noexcept;
    void writeBraceImpact(const BehaviorContext& ctx, const Vec3& hitNormal, BehaviorWriteBuffer& out) const noexcept;
    void writeRolling(const BehaviorContext& ctx, BehaviorWriteBuffer& out) const noexcept;
    void writeFoetalCurl(const BehaviorContext& ctx, BehaviorWriteBuffer& out) const noexcept;

    FallReflexConfig config_{};
    bool active_{true};
    FallReflexState state_{FallReflexState::Idle};

    bool forceFoetalCurl_{false};
    bool wasAirborne_{false};
    Real prevComVy_{0.0f};
    Real phaseTime_{0.0f};
    Real braceHoldTimer_{0.0f};
    Vec3 lastBraceNormal_{Vec3::unitZ()};
};

}  // namespace kinesis
