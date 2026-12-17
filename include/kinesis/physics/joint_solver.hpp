#pragma once

#include "kinesis/rig/rig_types.hpp"

#include <array>
#include <cstdint>

namespace kinesis {

/// Per-body wrench output used in external-physics mode so a host physics engine
/// can apply Kinesis actuator torques without relinquishing body integration.
struct BodyWrench {
    Vec3 force{Vec3::zero()};
    Vec3 torque{Vec3::zero()};
};

/// Accumulated per-joint impulse cache shared across PGS velocity iterations
/// (enables coupling contacts and joints inside a single solver loop).
struct JointIterState {
    Real accumHingeMotor{0.0f};
    Real accumHingePassive{0.0f};
    Vec3 accumSphericalMotor{Vec3::zero()};
    Vec3 accumSphericalPassive{Vec3::zero()};
    Real accumHingeLimit{0.0f};
    Real accumTwistLimit{0.0f};
    Real accumSwingLimit{0.0f};
};

using JointIterCache = std::array<JointIterState, kJointCount>;

struct JointSolverConfig {
    int velocityIterations{20};
    int positionIterations{4};
    Real anchorBaumgarte{0.25f};     ///< Positional error correction factor for joint anchors
    Real limitBaumgarte{0.20f};      ///< Angular error correction factor for joint limits
    Real alignBaumgarte{0.25f};      ///< Hinge axis alignment error correction factor
    Real angularSlop{degToRad(0.5f)};
    Real linearDrag{0.05f};          ///< Mild air/internal linear damping (1/s)
    Real angularDrag{0.10f};         ///< Mild air/internal angular damping (1/s)
    Real maxLinearSpeed{40.0f};
    Real maxAngularSpeed{35.0f};
};

/// Computes per-body world-space actuator torques from current joint states & motor targets
/// using an implicit-damping PD formulation. Equal and opposite torques are accumulated on
/// each joint's parent and child bodies.
std::array<BodyWrench, kBodyCount> computeExternalJointTorques(
    const HumanoidRig& rig,
    Real dt) noexcept;

/// Iterative rigid-body joint constraint & actuator solver for self-owned physics mode.
class JointSolver {
public:
    explicit JointSolver(const JointSolverConfig& config = {}) noexcept : config_(config) {}

    const JointSolverConfig& config() const noexcept { return config_; }
    void setConfig(const JointSolverConfig& config) noexcept { config_ = config; }

    /// Integrates gravity & accumulated external wrenches into velocities (semi-implicit step 1).
    void integrateForces(
        HumanoidRig& rig,
        const Vec3& gravity,
        Real dt,
        std::uint32_t kinematicBodyMask = 0u) const noexcept;

    /// Executes one PGS sweep over all joints (used to couple joints with contacts inside one loop).
    void solveSingleVelocityIteration(
        HumanoidRig& rig,
        Real dt,
        std::uint32_t kinematicBodyMask,
        JointIterCache& iterState,
        bool includeMotors,
        bool reverseOrder = false) const noexcept;

    /// Clamps body linear and angular velocities after all coupled iterations complete.
    void clampVelocities(
        HumanoidRig& rig,
        std::uint32_t kinematicBodyMask = 0u) const noexcept;

    /// Solves joint actuators, anchor constraints, hinge axes, and joint limits at the velocity level.
    void solveJointVelocityConstraints(
        HumanoidRig& rig,
        Real dt,
        std::uint32_t kinematicBodyMask = 0u) const noexcept;

    /// Polish pass solving only joint anchors, hinge axis alignment, and joint limits (no motor impulse).
    void solveAnchorsAndLimits(
        HumanoidRig& rig,
        Real dt,
        std::uint32_t kinematicBodyMask = 0u,
        int iterations = 4) const noexcept;

    /// Integrates body transforms from solved velocities and performs anchor stabilization (step 2).
    void integratePositions(
        HumanoidRig& rig,
        Real dt,
        std::uint32_t kinematicBodyMask = 0u) const noexcept;

    /// Convenience single-substep advance (no world contacts; useful for free-space & unit tests).
    void stepFreeSpace(
        HumanoidRig& rig,
        const Vec3& gravity,
        Real dt,
        std::uint32_t kinematicBodyMask = 0u) const noexcept;

private:
    void solveConstraintsInternal(
        HumanoidRig& rig,
        Real dt,
        std::uint32_t kinematicBodyMask,
        int iterations,
        bool includeMotors) const noexcept;

    JointSolverConfig config_{};
};

}  // namespace kinesis
