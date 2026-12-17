#pragma once

#include "kinesis/physics/contact_solver.hpp"
#include "kinesis/physics/joint_solver.hpp"
#include "kinesis/sim/behavior.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

namespace kinesis {

enum class SimulationMode : std::uint8_t {
    SelfOwnedPhysics = 0,  ///< Engine steps rigid-body physics, contacts, and behaviors internally.
    ExternalPhysics        ///< Host engine supplies body state and receives per-part wrenches/targets.
};

struct SimulationConfig {
    SimulationMode mode{SimulationMode::SelfOwnedPhysics};
    Real fixedRateHz{60.0f};       ///< Native behavior & control loop frequency (Hz).
    int physicsSubsteps{3};        ///< Internal physics substeps per fixed step (3 * 60 = 180 Hz).
    Real maxFrameDt{0.1f};         ///< Upper bound on frame dt to prevent spiral-of-death spikes.
    Vec3 gravity{0.0f, -9.81f, 0.0f};
    JointSolverConfig jointSolverConfig{};
    ContactSolverConfig contactSolverConfig{};
};

/// Per-body state ingested from a host physics engine in ExternalPhysics mode.
struct ExternalBodyInput {
    Transform transform{Transform::identity()};
    Vec3 linearVelocity{Vec3::zero()};
    Vec3 angularVelocity{Vec3::zero()};
    bool inContact{false};
    Vec3 contactNormal{Vec3::zero()};
    Vec3 contactPoint{Vec3::zero()};
};

/// Output returned to a host physics engine in ExternalPhysics mode.
struct ExternalStepOutput {
    std::array<BodyWrench, kBodyCount> wrenches{};
    std::array<JointActuator, kJointCount> actuators{};
};

/// Orchestrates fixed-rate behavior updates, priority actuator mixing,
/// per-step feedback events, and dual-mode physics integration.
class SimulationEngine {
public:
    explicit SimulationEngine(
        const SimulationConfig& config = {},
        const Vec3& worldOrigin = Vec3::zero());

    const SimulationConfig& config() const noexcept { return config_; }
    SimulationMode mode() const noexcept { return config_.mode; }
    void setMode(SimulationMode mode) noexcept { config_.mode = mode; }

    void setWorld(const CollisionWorld* world) noexcept { world_ = world; }
    const CollisionWorld* world() const noexcept { return world_; }

    HumanoidRig& rig() noexcept { return rig_; }
    const HumanoidRig& rig() const noexcept { return rig_; }

    const WholeBodyKinematics& kinematics() const noexcept { return kinematics_; }
    const FeedbackQueue& events() const noexcept { return events_; }
    const std::vector<ContactPoint>& lastContacts() const noexcept { return lastContacts_; }

    Real simTime() const noexcept { return simTime_; }
    Real fixedDt() const noexcept { return 1.0f / std::max(config_.fixedRateHz, 1.0f); }
    Real accumulator() const noexcept { return accumulator_; }

    /// Disable posture motors and neutral springs while preserving joint limits and contacts.
    void setDead(bool dead) noexcept { dead_ = dead; }
    bool isDead() const noexcept { return dead_; }

    void setGlobalMuscleScale(Real scale) noexcept { globalMuscleScale_ = std::clamp(scale, 0.0f, 1.0f); }
    Real globalMuscleScale() const noexcept { return globalMuscleScale_; }

    void setKinematicBodyMask(std::uint32_t mask) noexcept { kinematicBodyMask_ = mask; }
    std::uint32_t kinematicBodyMask() const noexcept { return kinematicBodyMask_; }

    /// Registers a behavior and keeps the internal evaluation stack sorted by ascending priority.
    template <typename T, typename... Args>
    T* addBehavior(Args&&... args) {
        auto ptr = std::make_unique<T>(std::forward<Args>(args)...);
        T* raw = ptr.get();
        registerBehavior(std::move(ptr));
        return raw;
    }

    Behavior* findBehavior(std::uint32_t id) noexcept;
    const Behavior* findBehavior(std::uint32_t id) const noexcept;
    Behavior* findBehaviorByName(std::string_view name) noexcept;
    const Behavior* findBehaviorByName(std::string_view name) const noexcept;

    /// Activates or deactivates a behavior and emits a FeedbackEvent on state change.
    bool setBehaviorActive(std::uint32_t id, bool active);

    /// Resets rig pose, actuators, behaviors, accumulator, and simulation clock.
    void reset(const Vec3& worldOrigin = Vec3::zero(), const Quat& worldHeading = Quat::identity());

    /// Self-owned mode: advances accumulator with bounded dt and executes fixed 60 Hz steps.
    /// Clears the event queue once at the start of the call; returns fixed steps executed.
    int advance(Real frameDt);

    /// Self-owned mode: executes exactly one fixed-rate step (1 / fixedRateHz seconds).
    /// Clears the event queue at the start of the step.
    void stepFixed();

    /// External-physics mode: syncs host body state into the rig without stepping physics.
    void syncExternalState(const std::array<ExternalBodyInput, kBodyCount>& inputs) noexcept;

    /// External-physics mode: ingests host state, runs active behaviors + mixer, and returns
    /// equal-and-opposite joint torques and blended actuator targets for host application.
    ExternalStepOutput stepExternal(
        const std::array<ExternalBodyInput, kBodyCount>& inputs,
        Real dt);

    /// Builds an ExternalBodyInput snapshot from the current internal rig state.
    std::array<ExternalBodyInput, kBodyCount> captureBodyInputs() const noexcept;

private:
    void registerBehavior(std::unique_ptr<Behavior> behavior);
    void runBehaviorsAndMix(Real dt);
    void executeFixedStep(bool clearEvents);

    SimulationConfig config_{};
    const CollisionWorld* world_{nullptr};
    HumanoidRig rig_{};
    WholeBodyKinematics kinematics_{};
    JointSolver jointSolver_{};
    ContactSolver contactSolver_{};
    FeedbackQueue events_{};

    std::vector<std::unique_ptr<Behavior>> behaviors_;
    std::vector<BehaviorWriteBuffer> layerBuffers_;
    std::vector<ContactPoint> lastContacts_;

    Real accumulator_{0.0f};
    Real simTime_{0.0f};
    bool dead_{false};
    Real globalMuscleScale_{1.0f};
    std::uint32_t kinematicBodyMask_{0u};
};

}  // namespace kinesis
