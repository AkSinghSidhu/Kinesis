#pragma once

#include "kinesis/rig/rig_types.hpp"
#include "kinesis/world/collision.hpp"

#include <array>
#include <cstdint>
#include <string_view>
#include <vector>

namespace kinesis {

enum class BehaviorPriority : int {
    Posture      = 10,
    Balance      = 20,
    Reflex       = 30,
    Perturbation = 40,
    Override     = 50
};

enum class EventType : std::uint16_t {
    BehaviorActivated = 0,
    BehaviorDeactivated,
    StateChanged,
    BalanceLost,
    BalanceRecovered,
    StepStarted,
    StepPlanted,
    ImpactBraced,
    ImpactLanded,
    GrabAcquired,
    GrabReleased,
    FlinchTriggered,
    BlastApplied,
    InjuryChanged
};

struct FeedbackEvent {
    EventType type{EventType::StateChanged};
    std::uint32_t behaviorId{0};
    BodyId body{BodyId::Pelvis};
    Real value{0.0f};
    Vec3 position{Vec3::zero()};
    Real simTime{0.0f};
    const char* detail{""};
};

/// Event queue cleared at the start of each simulation step/frame update.
class FeedbackQueue {
public:
    void clear() noexcept { events_.clear(); }

    void push(const FeedbackEvent& event) { events_.push_back(event); }

    void emit(
        EventType type,
        std::uint32_t behaviorId,
        Real simTime,
        BodyId body = BodyId::Pelvis,
        Real value = 0.0f,
        const Vec3& position = Vec3::zero(),
        const char* detail = "") {
        events_.push_back({type, behaviorId, body, value, position, simTime, detail});
    }

    const std::vector<FeedbackEvent>& events() const noexcept { return events_; }
    bool empty() const noexcept { return events_.empty(); }
    std::size_t size() const noexcept { return events_.size(); }

private:
    std::vector<FeedbackEvent> events_;
};

/// Per-joint desired target and gain write from a single behavior layer.
struct JointCommand {
    bool hasTargetRotation{false};
    Quat targetRotation{Quat::identity()};

    bool hasTargetAngle{false};
    Real targetAngle{0.0f};

    bool hasStiffness{false};
    Real stiffness{0.0f};

    bool hasDamping{false};
    Real damping{0.0f};

    bool hasPassiveStiffness{false};
    Real passiveStiffness{0.0f};

    bool hasMaxTorque{false};
    Real maxTorque{0.0f};

    Real weight{0.0f};

    void clear() noexcept { *this = JointCommand{}; }

    void setSphericalTarget(const Quat& q, Real blendWeight = 1.0f) noexcept {
        hasTargetRotation = true;
        targetRotation = q.normalized();
        weight = std::clamp(blendWeight, 0.0f, 1.0f);
    }

    void setHingeTarget(Real angleRad, Real blendWeight = 1.0f) noexcept {
        hasTargetAngle = true;
        targetAngle = angleRad;
        weight = std::clamp(blendWeight, 0.0f, 1.0f);
    }

    void setGains(Real kp, Real kd, Real blendWeight = 1.0f) noexcept {
        hasStiffness = true;
        stiffness = std::max(0.0f, kp);
        hasDamping = true;
        damping = std::max(0.0f, kd);
        weight = std::clamp(blendWeight, 0.0f, 1.0f);
    }

    void setPassiveStiffness(Real kpPass, Real blendWeight = 1.0f) noexcept {
        hasPassiveStiffness = true;
        passiveStiffness = std::max(0.0f, kpPass);
        weight = std::clamp(blendWeight, 0.0f, 1.0f);
    }

    void setMaxTorque(Real torque, Real blendWeight = 1.0f) noexcept {
        hasMaxTorque = true;
        maxTorque = std::max(0.0f, torque);
        weight = std::clamp(blendWeight, 0.0f, 1.0f);
    }
};

/// Output buffer populated by a behavior during one control step.
/// Contains only actuator targets, gains, and multiplicative muscle-scale factors.
struct BehaviorWriteBuffer {
    int priority{static_cast<int>(BehaviorPriority::Posture)};
    std::array<JointCommand, kJointCount> joints{};
    std::array<Real, kJointCount> muscleScaleFactors{};

    BehaviorWriteBuffer() noexcept { muscleScaleFactors.fill(1.0f); }

    void clear(int layerPriority) noexcept {
        priority = layerPriority;
        for (auto& cmd : joints) {
            cmd.clear();
        }
        muscleScaleFactors.fill(1.0f);
    }

    JointCommand& joint(JointId id) noexcept { return joints[toIndex(id)]; }
    const JointCommand& joint(JointId id) const noexcept { return joints[toIndex(id)]; }

    void scaleMuscle(JointId id, Real factor) noexcept {
        auto& dst = muscleScaleFactors[toIndex(id)];
        dst *= std::clamp(factor, 0.0f, 1.0f);
    }

    void scaleAllMuscles(Real factor) noexcept {
        const Real f = std::clamp(factor, 0.0f, 1.0f);
        for (Real& dst : muscleScaleFactors) {
            dst *= f;
        }
    }

    void scaleGroupMuscles(const HumanoidRig& rig, std::uint32_t groupMask, Real factor) noexcept {
        const Real f = std::clamp(factor, 0.0f, 1.0f);
        for (std::size_t i = 0; i < kJointCount; ++i) {
            const BodyGroup childGroup = rig.bodyDescs[toIndex(rig.jointDescs[i].childBody)].group;
            if ((static_cast<std::uint32_t>(childGroup) & groupMask) != 0u) {
                muscleScaleFactors[i] *= f;
            }
        }
    }
};

/// Read-only sensory snapshot supplied to behaviors each control step.
struct BehaviorContext {
    const HumanoidRig& rig;
    const WholeBodyKinematics& kinematics;
    const CollisionWorld* world{nullptr};
    FeedbackQueue& events;
    Real dt{1.0f / 60.0f};
    Real simTime{0.0f};
    Vec3 gravity{0.0f, -9.81f, 0.0f};
};

/// Base interface for all procedural animation and reflex controllers.
class Behavior {
public:
    virtual ~Behavior() = default;

    virtual std::uint32_t id() const noexcept = 0;
    virtual const char* name() const noexcept = 0;
    virtual int priority() const noexcept = 0;

    virtual bool isActive() const noexcept = 0;
    virtual void setActive(bool active) noexcept = 0;

    virtual void reset() noexcept = 0;
    virtual void update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) = 0;

    virtual void setRealParameter(std::string_view, Real) noexcept {}
    virtual void setVec3Parameter(std::string_view, const Vec3&) noexcept {}
    virtual void setBoolParameter(std::string_view, bool) noexcept {}
};

/// Blends priority-sorted BehaviorWriteBuffers into the rig's joint actuators.
class ActuatorMixer {
public:
    static void blend(
        HumanoidRig& rig,
        const std::vector<BehaviorWriteBuffer>& sortedLayers,
        Real globalMuscleScale = 1.0f) noexcept;
};

}  // namespace kinesis
