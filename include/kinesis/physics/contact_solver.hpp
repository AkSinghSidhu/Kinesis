#pragma once

#include "kinesis/physics/joint_solver.hpp"
#include "kinesis/world/collision.hpp"

#include <cstdint>
#include <vector>

namespace kinesis {

struct ContactSolverConfig {
    int velocityIterations{12};
    int coupledVelocityIterations{32};   ///< Joint+contact SGS iterations for ground-coupled torque transfer
    Real baumgarte{0.22f};
    Real penetrationSlop{0.002f};
    Real restitutionThreshold{1.2f};     ///< Minimum impact speed (m/s) before bounce applies
    Real positionCorrectionFactor{0.45f};
    Real maxPositionCorrection{0.05f};
};

/// Resolves world contacts with Coulomb friction and restitution, and coordinates
/// coupled joint + contact substeps for self-owned physics mode.
class ContactSolver {
public:
    explicit ContactSolver(const ContactSolverConfig& config = {}) noexcept : config_(config) {}

    const ContactSolverConfig& config() const noexcept { return config_; }
    void setConfig(const ContactSolverConfig& config) noexcept { config_ = config; }

    /// Updates BodyState::inContact, contactNormal, and contactPoint from the active contact list.
    static void updateBodyContactFlags(
        HumanoidRig& rig,
        const std::vector<ContactPoint>& contacts) noexcept;

    /// Solves contact normal + 2D Coulomb friction velocity constraints via PGS.
    void solveContactVelocities(
        HumanoidRig& rig,
        const std::vector<ContactPoint>& contacts,
        Real dt,
        std::uint32_t kinematicBodyMask = 0u) const noexcept;

    /// Applies gentle post-integration positional depenetration for overlapping contacts.
    void correctPenetrations(
        HumanoidRig& rig,
        const std::vector<ContactPoint>& contacts,
        std::uint32_t kinematicBodyMask = 0u) const noexcept;

    /// Advances a full coupled physics substep (gravity, joints, actuators, world contacts).
    void stepWorld(
        HumanoidRig& rig,
        const CollisionWorld& world,
        const JointSolver& jointSolver,
        const Vec3& gravity,
        Real dt,
        std::vector<ContactPoint>& outContacts,
        std::uint32_t kinematicBodyMask = 0u) const;

private:
    ContactSolverConfig config_{};
};

}  // namespace kinesis
