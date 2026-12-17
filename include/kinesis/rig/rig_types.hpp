#pragma once

#include "kinesis/math/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace kinesis {

enum class BodyId : std::uint8_t {
    Pelvis = 0,
    LeftThigh,
    LeftShin,
    LeftFoot,
    RightThigh,
    RightShin,
    RightFoot,
    Spine0,
    Spine1,
    Spine2,
    Spine3,
    Neck,
    Head,
    LeftClavicle,
    LeftUpperArm,
    LeftForearm,
    LeftHand,
    RightClavicle,
    RightUpperArm,
    RightForearm,
    RightHand,
    Count
};

enum class JointId : std::uint8_t {
    LeftHip = 0,
    LeftKnee,
    LeftAnkle,
    RightHip,
    RightKnee,
    RightAnkle,
    Spine0Joint,
    Spine1Joint,
    Spine2Joint,
    Spine3Joint,
    NeckJoint,
    HeadJoint,
    LeftClavicleJoint,
    LeftShoulder,
    LeftElbow,
    LeftWrist,
    RightClavicleJoint,
    RightShoulder,
    RightElbow,
    RightWrist,
    Count
};

inline constexpr std::size_t kBodyCount = static_cast<std::size_t>(BodyId::Count);
inline constexpr std::size_t kJointCount = static_cast<std::size_t>(JointId::Count);
inline constexpr std::int8_t kInvalidBodyIndex = -1;

constexpr std::size_t toIndex(BodyId id) noexcept { return static_cast<std::size_t>(id); }
constexpr std::size_t toIndex(JointId id) noexcept { return static_cast<std::size_t>(id); }

/// Bitmask helpers for selecting anatomical body/joint subsets in behaviors.
enum class BodyGroup : std::uint32_t {
    None      = 0,
    Pelvis    = 1u << 0,
    LeftLeg   = 1u << 1,
    RightLeg  = 1u << 2,
    Spine     = 1u << 3,
    HeadNeck  = 1u << 4,
    LeftArm   = 1u << 5,
    RightArm  = 1u << 6,
    LowerBody = Pelvis | LeftLeg | RightLeg,
    UpperBody = Spine | HeadNeck | LeftArm | RightArm,
    All       = LowerBody | UpperBody
};

constexpr std::uint32_t operator|(BodyGroup a, BodyGroup b) noexcept {
    return static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b);
}

enum class JointType : std::uint8_t {
    Spherical = 0,  ///< 3-DOF ball joint with elliptical swing cone + twist limits.
    Hinge           ///< 1-DOF revolute joint with [minAngle, maxAngle] limits.
};

struct CapsuleMassProperties {
    Real mass{1.0f};
    Real invMass{1.0f};
    Mat3 inertiaLocal{Mat3::identity()};
    Mat3 invInertiaLocal{Mat3::identity()};
};

/// Computes exact rigid-body mass and inertia tensor in body-local coordinates
/// for a uniform-density capsule centered at the local origin along (localB - localA).
CapsuleMassProperties computeCapsuleMassProperties(
    Real mass,
    const Vec3& localA,
    const Vec3& localB,
    Real radius) noexcept;

struct BodyDesc {
    BodyId id{BodyId::Pelvis};
    std::int8_t parentIndex{kInvalidBodyIndex};
    const char* name{""};
    BodyGroup group{BodyGroup::Pelvis};

    /// Capsule endpoints in body-local coordinates (centered around body COM).
    Vec3 capsuleLocalA{Vec3::zero()};
    Vec3 capsuleLocalB{Vec3::zero()};
    Real radius{0.05f};

    Real mass{1.0f};
    Transform refWorldTransform{Transform::identity()};
    CapsuleMassProperties massProps{};
};

struct BodyState {
    Transform transform{Transform::identity()};
    Vec3 linearVelocity{Vec3::zero()};
    Vec3 angularVelocity{Vec3::zero()};

    /// Accumulated external forces/torques cleared after each integration step.
    Vec3 forceAccum{Vec3::zero()};
    Vec3 torqueAccum{Vec3::zero()};

    /// Cached world-space inverse inertia tensor R * I_local^-1 * R^T.
    Mat3 invInertiaWorld{Mat3::identity()};

    /// Contact metadata populated by the collision system each step.
    bool inContact{false};
    Vec3 contactNormal{Vec3::zero()};
    Vec3 contactPoint{Vec3::zero()};

    CapsuleSegment worldCapsule(const BodyDesc& desc) const noexcept {
        return {
            transform.transformPoint(desc.capsuleLocalA),
            transform.transformPoint(desc.capsuleLocalB),
            desc.radius
        };
    }

    void updateWorldInertia(const BodyDesc& desc) noexcept {
        const Mat3 rot = Mat3::fromQuat(transform.rotation);
        invInertiaWorld = rot * desc.massProps.invInertiaLocal * rot.transposed();
    }
};

struct JointLimits {
    /// For Spherical joints: elliptical swing half-angles (rad) about local swing1 / swing2 axes,
    /// and symmetric/asymmetric twist range about local twistAxis.
    Real swing1Limit{degToRad(45.0f)};
    Real swing2Limit{degToRad(45.0f)};
    Real twistMin{degToRad(-30.0f)};
    Real twistMax{degToRad(30.0f)};

    /// For Hinge joints: allowed signed rotation angle around local hingeAxis (rad).
    Real hingeMin{0.0f};
    Real hingeMax{degToRad(140.0f)};
};

struct JointDesc {
    JointId id{JointId::LeftHip};
    const char* name{""};
    BodyId parentBody{BodyId::Pelvis};
    BodyId childBody{BodyId::LeftThigh};
    JointType type{JointType::Spherical};

    /// Attachment anchors in parent-local and child-local coordinates.
    Vec3 parentAnchor{Vec3::zero()};
    Vec3 childAnchor{Vec3::zero()};

    /// Orthonormal joint basis in parent-local frame:
    /// - Spherical: twistAxis is longitudinal bone axis; swing1Axis & swing2Axis span orthogonal plane.
    /// - Hinge: hingeAxis is the primary revolute axis (positive angle = anatomical flexion).
    Vec3 twistOrHingeAxis{Vec3::unitY()};
    Vec3 swing1Axis{Vec3::unitX()};
    Vec3 swing2Axis{Vec3::unitZ()};

    JointLimits limits{};

    /// Default physiological actuator parameters.
    Real defaultStiffness{120.0f};       ///< Active PD proportional gain (N*m/rad)
    Real defaultDamping{14.0f};          ///< Active PD derivative gain (N*m*s/rad)
    Real defaultPassiveStiffness{6.0f};  ///< Baseline soft-tissue stiffness toward neutral pose
    Real maxTorque{180.0f};              ///< Peak actuator torque ceiling (N*m)
};

/// Joint motor command state written exclusively by behaviors/mixers.
struct JointActuator {
    Quat targetRotation{Quat::identity()};  ///< Desired child-relative-to-parent rotation (Spherical)
    Real targetAngle{0.0f};                 ///< Desired signed hinge angle in radians (Hinge)

    Real stiffness{120.0f};                 ///< Active proportional stiffness (N*m/rad)
    Real damping{14.0f};                    ///< Active derivative damping (N*m*s/rad)
    Real passiveStiffness{6.0f};            ///< Passive ligament/muscle tone toward neutral pose
    Real passiveDamping{0.0f};              ///< Additional rotational resistance independent of pose
    Real maxTorque{180.0f};                 ///< Torque saturation limit (N*m)
    Real muscleScale{1.0f};                 ///< Global/injury scaling factor in [0, 1]
    bool enabled{true};

    void resetToDefault(const JointDesc& desc) noexcept {
        targetRotation = Quat::identity();
        targetAngle = 0.0f;
        stiffness = desc.defaultStiffness;
        damping = desc.defaultDamping;
        passiveStiffness = desc.defaultPassiveStiffness;
        passiveDamping = 0.0f;
        maxTorque = desc.maxTorque;
        muscleScale = 1.0f;
        enabled = true;
    }

    /// Convenience helper for spherical targets specified by local swing1, swing2, and twist angles (rad).
    void setTargetSwingTwist(const JointDesc& desc, Real swing1Rad, Real swing2Rad, Real twistRad) noexcept;
};

/// Complete static description + dynamic state of one articulated humanoid character.
struct HumanoidRig {
    std::array<BodyDesc, kBodyCount> bodyDescs{};
    std::array<JointDesc, kJointCount> jointDescs{};

    std::array<BodyState, kBodyCount> bodies{};
    std::array<JointActuator, kJointCount> actuators{};

    Real totalMass{0.0f};
    Real standingHeight{0.0f};

    /// Builds the default 21-body / 20-joint anthropometric humanoid standing at worldOrigin.
    static HumanoidRig createDefaultHumanoid(const Vec3& worldOrigin = Vec3::zero()) noexcept;

    /// Resets all body poses and velocities to the standing reference pose at worldOrigin.
    void resetPose(const Vec3& worldOrigin = Vec3::zero(), const Quat& worldHeading = Quat::identity()) noexcept;

    /// Resets all joint actuators to their physiological defaults.
    void resetActuators() noexcept;

    /// Applies an instantaneous velocity impulse to a single body at a world-space point.
    void applyImpulseAtPoint(BodyId id, const Vec3& worldImpulse, const Vec3& worldPoint) noexcept;

    /// Computes child orientation relative to parent: q_rel = conj(q_parent) * q_child.
    Quat getJointRelativeRotation(JointId id) const noexcept;

    /// Computes signed hinge angle around the joint's hinge axis in [-pi, pi].
    Real getHingeAngle(JointId id) const noexcept;
};

/// Clamps a relative joint rotation to the spherical joint's elliptical swing cone and twist bounds.
Quat clampSphericalRotation(const JointDesc& desc, const Quat& relativeRot, bool* outClamped = nullptr) noexcept;

/// Whole-body biomechanical snapshot used by balance, stepping, and fall reflexes.
struct WholeBodyKinematics {
    Vec3 comPosition{Vec3::zero()};
    Vec3 comVelocity{Vec3::zero()};
    Vec3 linearMomentum{Vec3::zero()};
    Vec3 angularMomentumAboutCom{Vec3::zero()};

    Vec3 supportCenter{Vec3::zero()};
    Real supportMinX{0.0f};
    Real supportMaxX{0.0f};
    Real supportMinZ{0.0f};
    Real supportMaxZ{0.0f};
    bool hasFootSupport{false};

    /// Extrapolated center of mass (capture point) on the ground plane (Y = supportCenter.y).
    Vec3 capturePoint{Vec3::zero()};

    /// Signed horizontal margin from COM to support box (> 0 inside support, < 0 outside).
    Real stabilityMargin{0.0f};

    /// Cosine of torso-up alignment with world +Y in [-1, 1].
    Real uprightness{1.0f};
};

WholeBodyKinematics computeWholeBodyKinematics(
    const HumanoidRig& rig,
    Real gravityMagnitude = 9.81f) noexcept;

}  // namespace kinesis
