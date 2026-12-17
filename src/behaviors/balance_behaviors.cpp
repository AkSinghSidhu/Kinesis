#include "kinesis/behaviors/balance_behaviors.hpp"

#include <algorithm>
#include <cmath>

namespace kinesis {

namespace {

const char* balanceStateName(BalanceState s) noexcept {
    switch (s) {
        case BalanceState::Balanced:   return "Balanced";
        case BalanceState::Stepping:   return "Stepping";
        case BalanceState::Staggering: return "Staggering";
        case BalanceState::Fallen:     return "Fallen";
    }
    return "Unknown";
}

/// Computes heading-aligned horizontal forward (+Z rotated by yaw) and right (+X rotated by yaw).
void computePelvisTilt(const Quat& pelvisWorldRot, Real& outPitchX, Real& outRollZ) noexcept {
    const Vec3 fwdWorld = pelvisWorldRot.rotate(Vec3::unitZ());
    Vec3 fwdHoriz{fwdWorld.x, 0.0f, fwdWorld.z};
    if (fwdHoriz.lengthSq() <= kEpsilon * kEpsilon) {
        fwdHoriz = Vec3::unitZ();
    } else {
        fwdHoriz = fwdHoriz.normalized();
    }
    const Vec3 rightHoriz = cross(Vec3::unitY(), fwdHoriz).normalized();
    const Vec3 pelvisUp = pelvisWorldRot.rotate(Vec3::unitY());

    // Positive pitch (+X rotation) tips +Y toward +Z (forward).
    outPitchX = std::atan2(dot(pelvisUp, fwdHoriz), std::max(dot(pelvisUp, Vec3::unitY()), 1.0e-3f));
    // Positive roll (+Z rotation) tips +Y toward -X (left); tilting right (+X) yields negative rollZ.
    outRollZ = std::atan2(-dot(pelvisUp, rightHoriz), std::max(dot(pelvisUp, Vec3::unitY()), 1.0e-3f));
}

Quat buildHeadingFrame(const Quat& pelvisWorldRot) noexcept {
    const Vec3 fwdWorld = pelvisWorldRot.rotate(Vec3::unitZ());
    const Real yaw = std::atan2(fwdWorld.x, fwdWorld.z);
    return Quat::fromAxisAngle(Vec3::unitY(), yaw);
}

/// Builds a spherical joint target directly in right-handed parent-local axes (+X right, +Y up, +Z forward):
/// - pitchX around +X: + tilts +Y toward +Z (forward) / -Y toward -Z (back)
/// - rollZ  around +Z: + tilts +Y toward -X (left)    / -Y toward +X (right)
/// - yawY   around +Y: + turns +Z toward +X (right)
/// Avoids sign flips where cross(twistAxis, swing1Axis) produces -Z.
void setAnatomicalAngles(
    BehaviorWriteBuffer& out,
    JointId id,
    Real pitchX,
    Real rollZ,
    Real yawY,
    Real weight = 1.0f) noexcept {
    const Quat q = (Quat::fromAxisAngle(Vec3::unitY(), yawY)
                  * Quat::fromAxisAngle(Vec3::unitZ(), rollZ)
                  * Quat::fromAxisAngle(Vec3::unitX(), pitchX)).normalized();
    out.joint(id).setSphericalTarget(q, weight);
}

void setJointGainsScaled(
    BehaviorWriteBuffer& out,
    const HumanoidRig& rig,
    JointId id,
    Real kpScale,
    Real kdScale,
    Real maxTorqueScale = 1.0f) noexcept {
    const auto& jd = rig.jointDescs[toIndex(id)];
    auto& cmd = out.joint(id);
    cmd.hasStiffness = true;
    cmd.stiffness = jd.defaultStiffness * kpScale;
    cmd.hasDamping = true;
    cmd.damping = jd.defaultDamping * kdScale;
    cmd.hasMaxTorque = true;
    cmd.maxTorque = jd.maxTorque * maxTorqueScale;
}

Real clampAngle(Real val, Real minRad, Real maxRad) noexcept {
    return std::clamp(val, minRad, maxRad);
}

}  // namespace

void BalanceBehavior::reset() noexcept {
    state_ = BalanceState::Balanced;
    swingLeg_ = LegSide::Right;
    lastSwingLeg_ = LegSide::Left;
    stepTimer_ = 0.0f;
    stepPhase_ = 0.0f;
    stepCount_ = 0;
    calmTimer_ = 0.0f;
    stepTargetLocal_ = Vec3::zero();
    leanForward_ = 0.0f;
    leanRight_ = 0.0f;
    desiredHeadingYaw_ = 0.0f;
    crouchBias_ = config_.baseCrouch;
}

void BalanceBehavior::setRealParameter(std::string_view key, Real value) noexcept {
    if (key == "lean_forward") {
        setLeanOffset(value, leanRight_);
    } else if (key == "lean_right") {
        setLeanOffset(leanForward_, value);
    } else if (key == "crouch") {
        setCrouch(value);
    } else if (key == "heading_yaw") {
        setDesiredHeadingYaw(value);
    } else if (key == "step_threshold") {
        config_.stepTriggerMargin = std::max(0.01f, value);
    } else if (key == "stagger_speed") {
        config_.staggerSpeedThreshold = std::max(0.2f, value);
    }
}

void BalanceBehavior::setVec3Parameter(std::string_view key, const Vec3& value) noexcept {
    if (key == "lean") {
        // Convention: x = lean right (rad), z = lean forward (rad).
        setLeanOffset(value.z, value.x);
    }
}

void BalanceBehavior::setBoolParameter(std::string_view key, bool value) noexcept {
    if (key == "balance_enabled" || key == "active") {
        setActive(value);
    }
}

void BalanceBehavior::setState(BalanceState next, const BehaviorContext& ctx, const char* detail) {
    if (next == state_) {
        return;
    }
    const BalanceState prev = state_;
    state_ = next;

    if (next == BalanceState::Fallen) {
        ctx.events.emit(EventType::BalanceLost, id(), ctx.simTime, BodyId::Pelvis,
                        ctx.kinematics.uprightness, ctx.kinematics.comPosition, detail);
    } else if (prev == BalanceState::Fallen && next == BalanceState::Balanced) {
        ctx.events.emit(EventType::BalanceRecovered, id(), ctx.simTime, BodyId::Pelvis,
                        ctx.kinematics.uprightness, ctx.kinematics.comPosition, detail);
    } else {
        ctx.events.emit(EventType::StateChanged, id(), ctx.simTime, BodyId::Pelvis,
                        static_cast<Real>(next), ctx.kinematics.comPosition, balanceStateName(next));
    }
}

LegSide BalanceBehavior::selectSwingLeg(const HumanoidRig& rig, const Vec3& localCaptureErr) const noexcept {
    const bool leftGrounded = rig.bodies[toIndex(BodyId::LeftFoot)].inContact;
    const bool rightGrounded = rig.bodies[toIndex(BodyId::RightFoot)].inContact;

    if (leftGrounded && !rightGrounded) {
        return LegSide::Right;
    }
    if (rightGrounded && !leftGrounded) {
        return LegSide::Left;
    }

    if (std::abs(localCaptureErr.x) > 0.14f) {
        return (localCaptureErr.x >= 0.0f) ? LegSide::Right : LegSide::Left;
    }

    return (lastSwingLeg_ == LegSide::Left) ? LegSide::Right : LegSide::Left;
}

void BalanceBehavior::writeSpineAndHead(
    const HumanoidRig&,
    Real pelvisPitch,
    Real pelvisRoll,
    Real desiredPitch,
    Real desiredRoll,
    Real blendWeight,
    BehaviorWriteBuffer& out) const noexcept {
    const Real spineTotalPitch = clampAngle((desiredPitch - pelvisPitch) * config_.spineCounterLeanGain,
                                            degToRad(-40.0f), degToRad(40.0f));
    const Real spineTotalRoll = clampAngle((desiredRoll - pelvisRoll) * config_.spineCounterLeanGain,
                                           degToRad(-32.0f), degToRad(32.0f));

    // Yaw rotation about +Y turns +Z toward +X (matching atan2(fwd.x, fwd.z)).
    const Real spineYawEach = 0.0f;
    (void)spineYawEach;

    const JointId spineJoints[4]{
        JointId::Spine0Joint, JointId::Spine1Joint, JointId::Spine2Joint, JointId::Spine3Joint
    };
    const Real shares[4]{0.30f, 0.27f, 0.23f, 0.20f};

    for (int i = 0; i < 4; ++i) {
        setAnatomicalAngles(
            out, spineJoints[i],
            spineTotalPitch * shares[i],
            spineTotalRoll * shares[i],
            0.0f,
            blendWeight);
    }

    const Real headPitch = clampAngle(-0.45f * (pelvisPitch + spineTotalPitch), degToRad(-25.0f), degToRad(25.0f));
    const Real headRoll = clampAngle(-0.45f * (pelvisRoll + spineTotalRoll), degToRad(-20.0f), degToRad(20.0f));
    setAnatomicalAngles(out, JointId::NeckJoint, headPitch * 0.5f, headRoll * 0.5f, 0.0f, blendWeight);
    setAnatomicalAngles(out, JointId::HeadJoint, headPitch * 0.5f, headRoll * 0.5f, 0.0f, blendWeight);
}

void BalanceBehavior::writeStandingLegs(
    const HumanoidRig& rig,
    const Vec3& localComErr,
    const Vec3& localComVel,
    Real pelvisPitch,
    Real pelvisRoll,
    Real stanceWideRad,
    Real stiffnessMult,
    BehaviorWriteBuffer& out) const noexcept {
    const Real crouchHip = -0.55f * crouchBias_;  // Negative X flexes thigh forward (+Z)
    const Real crouchKnee = crouchBias_;          // Positive X bends knee backward (-Z)

    // Reference quiet-standing COM over the foot arch (~2.5 cm behind midpoint of foot AABB)
    // so frame-1 ankle torque does not jerk the character onto its heels.
    const Real comErrZ = localComErr.z + 0.035f;

    // Ankle strategy (parent=Shin, child=Foot):
    // +X plantarflexes toes down -> -X reaction torque on shin -> pushes body backward (-Z).
    // -Z pushes outer right edge down -> +Z reaction torque on shin -> pushes body left (-X).
    const Real anklePitch = clampAngle(
        -0.45f * crouchBias_ + config_.anklePitchGain * comErrZ + config_.anklePitchVelGain * localComVel.z,
        degToRad(-32.0f), degToRad(32.0f));
    const Real ankleRoll = clampAngle(
        -(config_.ankleRollGain * localComErr.x + config_.ankleRollVelGain * localComVel.x),
        degToRad(-20.0f), degToRad(20.0f));

    // Hip reaction strategy (parent=Pelvis, child=Thigh):
    // +X gives -X torque on pelvis (rights forward-pitched pelvis).
    // -Z gives +Z torque on pelvis (rights right-tilted pelvis where pelvisRoll < 0).
    const Real hipPitchCorr = clampAngle(
        config_.hipBalanceGain * (pelvisPitch - leanForward_) + 0.65f * comErrZ + 0.25f * localComVel.z,
        degToRad(-28.0f), degToRad(28.0f));
    const Real hipRollCorr = clampAngle(
        config_.hipBalanceGain * (pelvisRoll + leanRight_) - 0.65f * localComErr.x - 0.22f * localComVel.x,
        degToRad(-22.0f), degToRad(22.0f));

    // Left leg: negative Z abducts thigh outward (-X); ankle compensates +Z to stay flat.
    setAnatomicalAngles(out, JointId::LeftHip, crouchHip + hipPitchCorr, hipRollCorr - stanceWideRad, 0.0f);
    out.joint(JointId::LeftKnee).setHingeTarget(crouchKnee, 1.0f);
    setAnatomicalAngles(out, JointId::LeftAnkle, anklePitch, ankleRoll + stanceWideRad, 0.0f);

    // Right leg: positive Z abducts thigh outward (+X); ankle compensates -Z to stay flat.
    setAnatomicalAngles(out, JointId::RightHip, crouchHip + hipPitchCorr, hipRollCorr + stanceWideRad, 0.0f);
    out.joint(JointId::RightKnee).setHingeTarget(crouchKnee, 1.0f);
    setAnatomicalAngles(out, JointId::RightAnkle, anklePitch, ankleRoll - stanceWideRad, 0.0f);

    const JointId legJoints[6]{
        JointId::LeftHip, JointId::LeftKnee, JointId::LeftAnkle,
        JointId::RightHip, JointId::RightKnee, JointId::RightAnkle
    };
    for (JointId j : legJoints) {
        setJointGainsScaled(out, rig, j, stiffnessMult, stiffnessMult * 1.25f, 1.35f);
    }
    setJointGainsScaled(out, rig, JointId::LeftAnkle, stiffnessMult * 1.45f, stiffnessMult * 1.55f, 1.50f);
    setJointGainsScaled(out, rig, JointId::RightAnkle, stiffnessMult * 1.45f, stiffnessMult * 1.55f, 1.50f);
}

void BalanceBehavior::writeSteppingLegs(
    const HumanoidRig& rig,
    const Vec3& localComErr,
    const Vec3& localComVel,
    const Vec3& localCaptureErr,
    Real pelvisPitch,
    Real pelvisRoll,
    Real stiffnessMult,
    BehaviorWriteBuffer& out) const noexcept {
    const bool swingIsRight = (swingLeg_ == LegSide::Right);
    const JointId stanceHip = swingIsRight ? JointId::LeftHip : JointId::RightHip;
    const JointId stanceKnee = swingIsRight ? JointId::LeftKnee : JointId::RightKnee;
    const JointId stanceAnkle = swingIsRight ? JointId::LeftAnkle : JointId::RightAnkle;

    const JointId swingHip = swingIsRight ? JointId::RightHip : JointId::LeftHip;
    const JointId swingKnee = swingIsRight ? JointId::RightKnee : JointId::LeftKnee;
    const JointId swingAnkle = swingIsRight ? JointId::RightAnkle : JointId::LeftAnkle;

    const Real abductSign = swingIsRight ? 1.0f : -1.0f;

    // Stance leg: bear body weight and oppose drift.
    const Real stanceHipPitch = clampAngle(
        -0.45f * crouchBias_ + config_.hipBalanceGain * pelvisPitch + 0.75f * localComErr.z + 0.25f * localComVel.z,
        degToRad(-32.0f), degToRad(32.0f));
    const Real stanceHipRoll = clampAngle(
        config_.hipBalanceGain * pelvisRoll - 0.75f * localComErr.x - 0.22f * localComVel.x,
        degToRad(-24.0f), degToRad(24.0f));
    const Real stanceAnklePitch = clampAngle(
        -0.45f * crouchBias_ + config_.anklePitchGain * localComErr.z + config_.anklePitchVelGain * localComVel.z,
        degToRad(-34.0f), degToRad(34.0f));
    const Real stanceAnkleRoll = clampAngle(
        -(config_.ankleRollGain * localComErr.x + config_.ankleRollVelGain * localComVel.x),
        degToRad(-22.0f), degToRad(22.0f));

    setAnatomicalAngles(out, stanceHip, stanceHipPitch, stanceHipRoll, 0.0f);
    out.joint(stanceKnee).setHingeTarget(crouchBias_ + degToRad(4.0f), 1.0f);
    setAnatomicalAngles(out, stanceAnkle, stanceAnklePitch, stanceAnkleRoll, 0.0f);

    setJointGainsScaled(out, rig, stanceHip, stiffnessMult * 1.15f, stiffnessMult * 1.25f, 1.35f);
    setJointGainsScaled(out, rig, stanceKnee, stiffnessMult * 1.10f, stiffnessMult * 1.20f, 1.25f);
    setJointGainsScaled(out, rig, stanceAnkle, stiffnessMult * 1.40f, stiffnessMult * 1.50f, 1.45f);

    // Swing leg: sinusoidal lift arc reaching toward capture-point offset.
    const Real phase = std::clamp(stepPhase_, 0.0f, 1.0f);
    const Real reachBlend = std::sin(phase * kHalfPi);  // 0 -> 1 smoothly
    const Real liftArc = std::sin(phase * kPi);         // 0 -> 1 -> 0 clearance arc

    // Forward capture offset (+Z) -> negative X hip flexion; rightward (+X) -> positive Z hip swing.
    const Real desiredSwingForward = clampAngle(localCaptureErr.z * 1.85f, -0.55f, 0.65f);
    const Real desiredSwingRight = clampAngle(localCaptureErr.x * 1.65f, -0.45f, 0.45f);

    const Real swingHipPitch = clampAngle(
        -desiredSwingForward * reachBlend - degToRad(28.0f) * liftArc,
        degToRad(-75.0f), degToRad(55.0f));
    const Real swingHipRoll = clampAngle(
        desiredSwingRight * reachBlend + abductSign * degToRad(4.0f),
        degToRad(-38.0f), degToRad(38.0f));
    const Real swingKneeAngle = clampAngle(
        crouchBias_ + degToRad(52.0f) * liftArc + degToRad(8.0f) * reachBlend,
        0.0f, degToRad(105.0f));
    // Keep foot near level with ground during swing and slightly dorsiflexed to clear toes.
    const Real swingAnklePitch = clampAngle(
        -(swingHipPitch + swingKneeAngle * 0.85f) - degToRad(8.0f) * liftArc,
        degToRad(-35.0f), degToRad(30.0f));

    setAnatomicalAngles(out, swingHip, swingHipPitch, swingHipRoll, 0.0f);
    out.joint(swingKnee).setHingeTarget(swingKneeAngle, 1.0f);
    setAnatomicalAngles(out, swingAnkle, swingAnklePitch, -swingHipRoll * 0.85f, 0.0f);

    const Real swScale = config_.swingStiffnessScale;
    setJointGainsScaled(out, rig, swingHip, swScale * 1.15f, swScale * 1.1f, 1.25f);
    setJointGainsScaled(out, rig, swingKnee, swScale * 1.05f, swScale * 1.0f, 1.15f);
    setJointGainsScaled(out, rig, swingAnkle, swScale * 0.90f, swScale * 0.95f, 1.0f);
}

void BalanceBehavior::writeCounterArms(
    const HumanoidRig& rig,
    const Vec3& localComVel,
    Real staggerBlend,
    BehaviorWriteBuffer& out) const noexcept {
    const Real speed = std::sqrt(localComVel.x * localComVel.x + localComVel.z * localComVel.z);
    const Real armRaise = std::clamp(0.18f + 0.35f * staggerBlend + 0.18f * speed, 0.0f, 1.0f);

    const Real fwdSwing = clampAngle(localComVel.z * 0.38f, degToRad(-55.0f), degToRad(55.0f));
    const Real lateralOut = degToRad(14.0f) + degToRad(48.0f) * armRaise;
    const Real elbowBend = degToRad(18.0f) + degToRad(36.0f) * armRaise;

    // -X swings hanging arm forward (+Z); -Z swings left arm out (-X), +Z swings right arm out (+X).
    setAnatomicalAngles(out, JointId::LeftShoulder, -fwdSwing - degToRad(10.0f) * armRaise, -lateralOut, 0.0f);
    out.joint(JointId::LeftElbow).setHingeTarget(elbowBend, 1.0f);
    setAnatomicalAngles(out, JointId::RightShoulder, -fwdSwing - degToRad(10.0f) * armRaise, lateralOut, 0.0f);
    out.joint(JointId::RightElbow).setHingeTarget(elbowBend, 1.0f);

    setJointGainsScaled(out, rig, JointId::LeftShoulder, 0.85f + 0.45f * staggerBlend, 1.0f, 1.0f);
    setJointGainsScaled(out, rig, JointId::RightShoulder, 0.85f + 0.45f * staggerBlend, 1.0f, 1.0f);
    setJointGainsScaled(out, rig, JointId::LeftElbow, 0.85f + 0.35f * staggerBlend, 1.0f, 1.0f);
    setJointGainsScaled(out, rig, JointId::RightElbow, 0.85f + 0.35f * staggerBlend, 1.0f, 1.0f);
}

void BalanceBehavior::update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) {
    const auto& rig = ctx.rig;
    const auto& kin = ctx.kinematics;

    const Quat pelvisRot = rig.bodies[toIndex(BodyId::Pelvis)].transform.rotation;
    const Quat headingFrame = buildHeadingFrame(pelvisRot);
    const Real pelvisHeightAboveSupport = rig.bodies[toIndex(BodyId::Pelvis)].transform.position.y - kin.supportCenter.y;

    Real pelvisPitch = 0.0f;
    Real pelvisRoll = 0.0f;
    computePelvisTilt(pelvisRot, pelvisPitch, pelvisRoll);
    const Real tiltMag = std::sqrt(pelvisPitch * pelvisPitch + pelvisRoll * pelvisRoll);

    const Vec3 localComErr = headingFrame.inverseRotate(kin.comPosition - kin.supportCenter);
    const Vec3 localComVel = headingFrame.inverseRotate(kin.comVelocity);
    const Vec3 localCaptureErr = headingFrame.inverseRotate(kin.capturePoint - kin.supportCenter);
    const Real horizSpeed = std::sqrt(localComVel.x * localComVel.x + localComVel.z * localComVel.z);

    const Real halfSpanX = 0.5f * (kin.supportMaxX - kin.supportMinX);
    const Real halfSpanZ = 0.5f * (kin.supportMaxZ - kin.supportMinZ);
    const Real excessX = std::max(0.0f, std::abs(localCaptureErr.x) - halfSpanX);
    const Real excessZ = std::max(0.0f, std::abs(localCaptureErr.z) - halfSpanZ);
    const Real captureExcess = std::sqrt(excessX * excessX + excessZ * excessZ);

    const bool fallenCondition =
        (kin.uprightness < config_.fallUprightThreshold) ||
        (pelvisHeightAboveSupport < config_.fallPelvisHeight);

    if (state_ == BalanceState::Fallen) {
        const bool recoveredCondition =
            kin.hasFootSupport &&
            (kin.uprightness > config_.recoveryUprightThreshold) &&
            (pelvisHeightAboveSupport > config_.recoveryPelvisHeight) &&
            (horizSpeed < 0.8f);
        if (recoveredCondition) {
            stepCount_ = 0;
            stepTimer_ = 0.0f;
            stepPhase_ = 0.0f;
            setState(BalanceState::Balanced, ctx, "Upright support restored");
        }
    } else if (fallenCondition) {
        setState(BalanceState::Fallen, ctx, "Uprightness or pelvis height collapsed");
    } else if (state_ == BalanceState::Balanced) {
        if (captureExcess > config_.stepTriggerMargin ||
            horizSpeed > config_.staggerSpeedThreshold ||
            tiltMag > config_.staggerTiltThreshold) {
            swingLeg_ = selectSwingLeg(rig, localCaptureErr);
            // Begin advancing the swing trajectory immediately on the trigger step.
            stepTimer_ = ctx.dt;
            stepPhase_ = std::clamp(stepTimer_ / std::max(config_.stepDuration, 0.1f), 0.0f, 1.0f);
            stepCount_ = 1;
            calmTimer_ = 0.0f;
            stepTargetLocal_ = localCaptureErr;

            if (horizSpeed > config_.staggerSpeedThreshold || tiltMag > config_.staggerTiltThreshold) {
                setState(BalanceState::Staggering, ctx, "High perturbation velocity or tilt");
            } else {
                setState(BalanceState::Stepping, ctx, "Capture point outside support");
            }

            ctx.events.emit(
                EventType::StepStarted, id(), ctx.simTime,
                (swingLeg_ == LegSide::Right) ? BodyId::RightFoot : BodyId::LeftFoot,
                captureExcess, kin.capturePoint,
                (swingLeg_ == LegSide::Right) ? "Right" : "Left");
        }
    } else {
        stepTimer_ += ctx.dt;
        stepPhase_ = std::clamp(stepTimer_ / std::max(config_.stepDuration, 0.1f), 0.0f, 1.0f);

        const BodyId swingFootId = (swingLeg_ == LegSide::Right) ? BodyId::RightFoot : BodyId::LeftFoot;
        const bool swingFootPlanted = (stepTimer_ >= config_.minStepDuration) &&
                                      rig.bodies[toIndex(swingFootId)].inContact;
        const bool stepFinished = (stepTimer_ >= config_.stepDuration) || swingFootPlanted;

        if (stepFinished) {
            ctx.events.emit(
                EventType::StepPlanted, id(), ctx.simTime, swingFootId,
                static_cast<Real>(stepCount_), rig.bodies[toIndex(swingFootId)].transform.position,
                (swingLeg_ == LegSide::Right) ? "Right" : "Left");
            lastSwingLeg_ = swingLeg_;

            const bool stillUnstable =
                (captureExcess > config_.stepTriggerMargin * 0.85f) ||
                (horizSpeed > 0.75f) ||
                (tiltMag > degToRad(16.0f));

            if (stillUnstable) {
                swingLeg_ = selectSwingLeg(rig, localCaptureErr);
                stepTimer_ = ctx.dt;
                stepPhase_ = std::clamp(stepTimer_ / std::max(config_.stepDuration, 0.1f), 0.0f, 1.0f);
                stepTargetLocal_ = localCaptureErr;
                ++stepCount_;
                calmTimer_ = 0.0f;
                if (stepCount_ >= config_.maxRecoverySteps || horizSpeed > config_.staggerSpeedThreshold) {
                    setState(BalanceState::Staggering, ctx, "Escalating to stagger recovery");
                } else {
                    setState(BalanceState::Stepping, ctx, "Chaining recovery step");
                }
                ctx.events.emit(
                    EventType::StepStarted, id(), ctx.simTime,
                    (swingLeg_ == LegSide::Right) ? BodyId::RightFoot : BodyId::LeftFoot,
                    captureExcess, kin.capturePoint,
                    (swingLeg_ == LegSide::Right) ? "Right" : "Left");
            } else {
                calmTimer_ = 0.0f;
                stepCount_ = 0;
                stepTimer_ = 0.0f;
                stepPhase_ = 0.0f;
                setState(BalanceState::Balanced, ctx, "Recovered within support");
            }
        }
    }

    if (state_ == BalanceState::Fallen) {
        out.scaleAllMuscles(config_.fallenMuscleScale);
        return;
    }

    // Apply gentle heading yaw alignment across the spine segments.
    const Vec3 fwd = rig.bodies[toIndex(BodyId::Pelvis)].transform.transformVector(Vec3::unitZ());
    const Real currentYaw = std::atan2(fwd.x, fwd.z);
    Real yawErr = desiredHeadingYaw_ - currentYaw;
    while (yawErr > kPi) { yawErr -= kTwoPi; }
    while (yawErr < -kPi) { yawErr += kTwoPi; }
    const Real spineYawEach = clampAngle(yawErr * 0.12f, degToRad(-10.0f), degToRad(10.0f));

    // Upper-body counter-lean opposes forward/right momentum and applies user lean offsets.
    const Real desiredPitch = clampAngle(
        leanForward_ - 0.14f * localComVel.z - 0.35f * localComErr.z,
        degToRad(-28.0f), degToRad(28.0f));
    const Real desiredRoll = clampAngle(
        -leanRight_ + 0.14f * localComVel.x + 0.35f * localComErr.x,
        degToRad(-22.0f), degToRad(22.0f));

    if (state_ == BalanceState::Balanced) {
        calmTimer_ += ctx.dt;
        writeSpineAndHead(rig, pelvisPitch, pelvisRoll, desiredPitch, desiredRoll, 1.0f, out);
        writeStandingLegs(
            rig, localComErr, localComVel, pelvisPitch, pelvisRoll,
            degToRad(1.5f), config_.stanceStiffnessScale, out);
        writeCounterArms(rig, localComVel, 0.0f, out);
    } else if (state_ == BalanceState::Stepping) {
        writeSpineAndHead(rig, pelvisPitch, pelvisRoll, desiredPitch, desiredRoll, 1.0f, out);
        writeSteppingLegs(
            rig, localComErr, localComVel, stepTargetLocal_,
            pelvisPitch, pelvisRoll, config_.stanceStiffnessScale, out);
        writeCounterArms(rig, localComVel, 0.45f, out);
    } else {
        const Real staggerPitch = clampAngle(
            leanForward_ - 0.24f * localComVel.z - 0.45f * localComErr.z,
            degToRad(-35.0f), degToRad(35.0f));
        const Real staggerRoll = clampAngle(
            -leanRight_ + 0.24f * localComVel.x + 0.45f * localComErr.x,
            degToRad(-28.0f), degToRad(28.0f));
        writeSpineAndHead(rig, pelvisPitch, pelvisRoll, staggerPitch, staggerRoll, 1.0f, out);
        writeSteppingLegs(
            rig, localComErr, localComVel, stepTargetLocal_,
            pelvisPitch, pelvisRoll, config_.stanceStiffnessScale * 1.15f, out);
        writeCounterArms(rig, localComVel, 1.0f, out);
    }

    // Re-apply spine/head heading yaw and stiffness boost uniformly.
    const JointId spineJoints[4]{
        JointId::Spine0Joint, JointId::Spine1Joint, JointId::Spine2Joint, JointId::Spine3Joint
    };
    const Real spinePitch = clampAngle((desiredPitch - pelvisPitch) * config_.spineCounterLeanGain,
                                       degToRad(-40.0f), degToRad(40.0f));
    const Real spineRoll = clampAngle((desiredRoll - pelvisRoll) * config_.spineCounterLeanGain,
                                      degToRad(-32.0f), degToRad(32.0f));
    const Real shares[4]{0.30f, 0.27f, 0.23f, 0.20f};
    if (std::abs(spineYawEach) > 1.0e-4f && state_ != BalanceState::Staggering) {
        for (int i = 0; i < 4; ++i) {
            setAnatomicalAngles(out, spineJoints[i], spinePitch * shares[i], spineRoll * shares[i], spineYawEach, 1.0f);
        }
    }
    for (JointId sj : spineJoints) {
        setJointGainsScaled(out, rig, sj, 1.15f, 1.25f, 1.15f);
    }
}

}  // namespace kinesis
