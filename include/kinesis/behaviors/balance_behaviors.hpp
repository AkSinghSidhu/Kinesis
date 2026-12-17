#pragma once

#include "kinesis/behaviors/behavior_ids.hpp"
#include "kinesis/sim/behavior.hpp"

#include <string_view>

namespace kinesis {

enum class BalanceState : std::uint8_t {
    Balanced = 0,
    Stepping,
    Staggering,
    Fallen
};

enum class LegSide : std::uint8_t {
    Left = 0,
    Right
};

struct BalanceConfig {
    Real stepTriggerMargin{0.055f};      ///< Capture-point distance beyond support edge before stepping (m)
    Real staggerSpeedThreshold{1.65f};   ///< Horizontal COM speed triggering stagger recovery (m/s)
    Real staggerTiltThreshold{degToRad(24.0f)};
    Real fallUprightThreshold{0.35f};    ///< Average torso-up cosine below which character is considered fallen
    Real fallPelvisHeight{0.48f};        ///< Pelvis Y clearance above support below which fallen triggers (m)
    Real recoveryUprightThreshold{0.72f};
    Real recoveryPelvisHeight{0.68f};

    Real stepDuration{0.34f};            ///< Nominal recovery step duration (s)
    Real minStepDuration{0.18f};         ///< Minimum time before planted-foot termination triggers (s)
    int maxRecoverySteps{5};             ///< Consecutive steps before transitioning into Staggering

    Real baseCrouch{degToRad(6.0f)};     ///< Gentle athletic knee flexion bias to prevent straight-leg lock
    Real stanceStiffnessScale{1.45f};
    Real swingStiffnessScale{0.95f};
    Real fallenMuscleScale{0.25f};       ///< Residual posture tone when fallen so fall reflexes dominate

    Real anklePitchGain{1.6f};           ///< Sagittal ankle response (rad / m COM offset)
    Real anklePitchVelGain{0.50f};       ///< Sagittal ankle velocity damping (rad / (m/s))
    Real ankleRollGain{1.3f};            ///< Lateral ankle response (rad / m COM offset)
    Real ankleRollVelGain{0.45f};
    Real hipBalanceGain{1.2f};
    Real spineCounterLeanGain{0.85f};
};

/// Active standing balance, postural lean, stagger recovery, and capture-point stepping controller.
class BalanceBehavior final : public Behavior {
public:
    explicit BalanceBehavior(const BalanceConfig& config = {}) noexcept
        : config_(config), crouchBias_(config.baseCrouch) {}

    std::uint32_t id() const noexcept override { return static_cast<std::uint32_t>(BehaviorId::Balance); }
    const char* name() const noexcept override { return "Balance"; }
    int priority() const noexcept override { return static_cast<int>(BehaviorPriority::Balance); }

    bool isActive() const noexcept override { return active_; }
    void setActive(bool active) noexcept override { active_ = active; }

    void reset() noexcept override;
    void update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) override;

    void setRealParameter(std::string_view key, Real value) noexcept override;
    void setVec3Parameter(std::string_view key, const Vec3& value) noexcept override;
    void setBoolParameter(std::string_view key, bool value) noexcept override;

    const BalanceConfig& config() const noexcept { return config_; }
    void setConfig(const BalanceConfig& config) noexcept { config_ = config; }

    BalanceState state() const noexcept { return state_; }
    LegSide swingLeg() const noexcept { return swingLeg_; }
    Real stepPhase() const noexcept { return stepPhase_; }
    int stepCount() const noexcept { return stepCount_; }

    /// Desired leaning offsets (rad): positive forward leans +Z, positive right leans +X.
    void setLeanOffset(Real forwardRad, Real rightRad) noexcept {
        leanForward_ = std::clamp(forwardRad, degToRad(-25.0f), degToRad(25.0f));
        leanRight_ = std::clamp(rightRad, degToRad(-20.0f), degToRad(20.0f));
    }

    void setDesiredHeadingYaw(Real yawRad) noexcept { desiredHeadingYaw_ = yawRad; }
    void setCrouch(Real kneeFlexRad) noexcept { crouchBias_ = std::clamp(kneeFlexRad, 0.0f, degToRad(45.0f)); }

private:
    void setState(BalanceState next, const BehaviorContext& ctx, const char* detail);
    LegSide selectSwingLeg(const HumanoidRig& rig, const Vec3& localError) const noexcept;
    void writeSpineAndHead(
        const HumanoidRig& rig,
        Real pelvisPitch,
        Real pelvisRoll,
        Real desiredPitch,
        Real desiredRoll,
        Real blendWeight,
        BehaviorWriteBuffer& out) const noexcept;
    void writeStandingLegs(
        const HumanoidRig& rig,
        const Vec3& localComErr,
        const Vec3& localComVel,
        Real pelvisPitch,
        Real pelvisRoll,
        Real stanceWideRad,
        Real stiffnessMult,
        BehaviorWriteBuffer& out) const noexcept;
    void writeSteppingLegs(
        const HumanoidRig& rig,
        const Vec3& localComErr,
        const Vec3& localComVel,
        const Vec3& localCaptureErr,
        Real pelvisPitch,
        Real pelvisRoll,
        Real stiffnessMult,
        BehaviorWriteBuffer& out) const noexcept;
    void writeCounterArms(
        const HumanoidRig& rig,
        const Vec3& localComVel,
        Real staggerBlend,
        BehaviorWriteBuffer& out) const noexcept;

    BalanceConfig config_{};
    bool active_{true};

    BalanceState state_{BalanceState::Balanced};
    LegSide swingLeg_{LegSide::Right};
    LegSide lastSwingLeg_{LegSide::Left};
    Real stepTimer_{0.0f};
    Real stepPhase_{0.0f};
    int stepCount_{0};
    Real calmTimer_{0.0f};
    Vec3 stepTargetLocal_{Vec3::zero()};

    Real leanForward_{0.0f};
    Real leanRight_{0.0f};
    Real desiredHeadingYaw_{0.0f};
    Real crouchBias_{degToRad(6.0f)};
};

}  // namespace kinesis
