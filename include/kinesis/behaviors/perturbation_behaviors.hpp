#pragma once

#include "kinesis/behaviors/behavior_ids.hpp"
#include "kinesis/sim/behavior.hpp"

#include <array>
#include <string_view>

namespace kinesis {

/// Directional bullet/melee hit recoil controller.
class HitReactionBehavior final : public Behavior {
public:
    std::uint32_t id() const noexcept override { return static_cast<std::uint32_t>(BehaviorId::HitReaction); }
    const char* name() const noexcept override { return "HitReaction"; }
    int priority() const noexcept override { return static_cast<int>(BehaviorPriority::Perturbation); }

    bool isActive() const noexcept override { return active_; }
    void setActive(bool active) noexcept override { active_ = active; }

    void reset() noexcept override;
    void update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) override;

    void setRealParameter(std::string_view key, Real value) noexcept override;
    void setVec3Parameter(std::string_view key, const Vec3& value) noexcept override;
    void setBoolParameter(std::string_view key, bool value) noexcept override;

    /// Triggers a localized flinch driven by a world-space impulse direction vector.
    void triggerHit(
        BodyId hitBody,
        const Vec3& worldImpulseDir,
        Real intensity = 1.0f,
        Real durationSec = 0.55f) noexcept;

    BodyId lastHitBody() const noexcept { return hitBody_; }
    Real elapsed() const noexcept { return elapsed_; }
    Real duration() const noexcept { return duration_; }

private:
    bool active_{false};
    bool pendingEvent_{false};
    BodyId hitBody_{BodyId::Spine2};
    Vec3 worldImpulseDir_{0.0f, 0.0f, -1.0f};
    Real intensity_{1.0f};
    Real duration_{0.55f};
    Real elapsed_{0.0f};
};

/// Radial explosion blast response: face shielding, chest tuck, and post-blast relaxation taper.
class BlastResponseBehavior final : public Behavior {
public:
    std::uint32_t id() const noexcept override { return static_cast<std::uint32_t>(BehaviorId::BlastResponse); }
    const char* name() const noexcept override { return "BlastResponse"; }
    int priority() const noexcept override { return static_cast<int>(BehaviorPriority::Perturbation); }

    bool isActive() const noexcept override { return active_; }
    void setActive(bool active) noexcept override { active_ = active; }

    void reset() noexcept override;
    void update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) override;

    void setRealParameter(std::string_view key, Real value) noexcept override;
    void setVec3Parameter(std::string_view key, const Vec3& value) noexcept override;
    void setBoolParameter(std::string_view key, bool value) noexcept override;

    void triggerBlast(const Vec3& origin, Real strength = 1.0f, Real radius = 6.0f, Real durationSec = 1.2f) noexcept;

    Real elapsed() const noexcept { return elapsed_; }

private:
    bool active_{false};
    bool pendingEvent_{false};
    Vec3 origin_{Vec3::zero()};
    Real strength_{1.0f};
    Real radius_{6.0f};
    Real duration_{1.2f};
    Real elapsed_{0.0f};
};

enum class GrabHand : std::uint8_t {
    Left = 0,
    Right
};

/// Actuator-only 2-link analytical arm reaching controller for ledge/object grabs.
class GrabBehavior final : public Behavior {
public:
    std::uint32_t id() const noexcept override { return static_cast<std::uint32_t>(BehaviorId::Grab); }
    const char* name() const noexcept override { return "Grab"; }
    int priority() const noexcept override { return static_cast<int>(BehaviorPriority::Reflex) + 5; }

    bool isActive() const noexcept override { return active_; }
    void setActive(bool active) noexcept override { active_ = active; }

    void reset() noexcept override;
    void update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) override;

    void setRealParameter(std::string_view key, Real value) noexcept override;
    void setVec3Parameter(std::string_view key, const Vec3& value) noexcept override;
    void setBoolParameter(std::string_view key, bool value) noexcept override;

    void setGrabTarget(GrabHand hand, const Vec3& worldPos, bool enabled) noexcept;
    bool isHolding(GrabHand hand) const noexcept { return hands_[static_cast<std::size_t>(hand)].acquired; }
    Real acquireDistance() const noexcept { return acquireDistance_; }

private:
    struct HandTarget {
        bool enabled{false};
        bool acquired{false};
        Vec3 worldPos{Vec3::zero()};
    };

    bool active_{false};
    std::array<HandTarget, 2> hands_{};
    Real acquireDistance_{0.24f};
    Real stiffnessScale_{1.55f};
};

/// On-fire / panic reaction controller driving rapid arm swatting, hunching, and frantic foot pumping.
class PanicFireBehavior final : public Behavior {
public:
    std::uint32_t id() const noexcept override { return static_cast<std::uint32_t>(BehaviorId::PanicFire); }
    const char* name() const noexcept override { return "PanicFire"; }
    int priority() const noexcept override { return static_cast<int>(BehaviorPriority::Reflex) + 2; }

    bool isActive() const noexcept override { return active_; }
    void setActive(bool active) noexcept override { active_ = active; }

    void reset() noexcept override;
    void update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) override;

    void setRealParameter(std::string_view key, Real value) noexcept override;
    void setBoolParameter(std::string_view key, bool value) noexcept override;

    void setIntensity(Real intensity) noexcept { intensity_ = std::clamp(intensity, 0.0f, 1.0f); }
    Real intensity() const noexcept { return intensity_; }

private:
    bool active_{false};
    Real intensity_{1.0f};
    Real frequencyHz_{3.8f};
    Real time_{0.0f};
};

/// Smooth global and per-BodyGroup muscle relaxation / injury stiffness scaler.
class InjuryRelaxBehavior final : public Behavior {
public:
    InjuryRelaxBehavior() noexcept {
        groupTargets_.fill(1.0f);
        groupCurrent_.fill(1.0f);
    }

    std::uint32_t id() const noexcept override { return static_cast<std::uint32_t>(BehaviorId::InjuryRelax); }
    const char* name() const noexcept override { return "InjuryRelax"; }
    int priority() const noexcept override { return static_cast<int>(BehaviorPriority::Override); }

    bool isActive() const noexcept override { return active_; }
    void setActive(bool active) noexcept override { active_ = active; }

    void reset() noexcept override;
    void update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) override;

    void setRealParameter(std::string_view key, Real value) noexcept override;
    void setBoolParameter(std::string_view key, bool value) noexcept override;

    void setGlobalScale(Real targetScale) noexcept;
    void setGroupScale(BodyGroup group, Real targetScale) noexcept;
    void setRelaxed(bool relaxed) noexcept;
    void setRampRate(Real ratePerSec) noexcept { rampRate_ = std::max(0.2f, ratePerSec); }

    Real currentGlobalScale() const noexcept { return globalCurrent_; }
    Real groupScale(BodyGroup group) const noexcept;

private:
    static int groupToSlot(BodyGroup group) noexcept;

    bool active_{true};
    bool pendingEvent_{false};
    Real globalTarget_{1.0f};
    Real globalCurrent_{1.0f};
    std::array<Real, 7> groupTargets_{};
    std::array<Real, 7> groupCurrent_{};
    Real rampRate_{6.0f};
};

}  // namespace kinesis
