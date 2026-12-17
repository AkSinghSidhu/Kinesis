#include "kinesis/behaviors/fall_reflex_behaviors.hpp"

#include <algorithm>
#include <cmath>

namespace kinesis {

namespace {

const char* fallStateName(FallReflexState s) noexcept {
    switch (s) {
        case FallReflexState::Idle:             return "Idle";
        case FallReflexState::CatchFall:        return "CatchFall";
        case FallReflexState::HighFallWindmill: return "HighFallWindmill";
        case FallReflexState::BraceImpact:      return "BraceImpact";
        case FallReflexState::Rolling:          return "Rolling";
        case FallReflexState::FoetalCurl:       return "FoetalCurl";
    }
    return "Unknown";
}

void setAnatomical(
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

void setGains(
    BehaviorWriteBuffer& out,
    const HumanoidRig& rig,
    JointId id,
    Real kpScale,
    Real kdScale,
    Real weight = 1.0f) noexcept {
    const auto& jd = rig.jointDescs[toIndex(id)];
    out.joint(id).setGains(jd.defaultStiffness * kpScale, jd.defaultDamping * kdScale, weight);
}

void aimArmAlongDirection(
    const HumanoidRig& rig,
    bool isRight,
    const Vec3& worldDir,
    Real elbowFlexRad,
    Real kpScale,
    Real kdScale,
    BehaviorWriteBuffer& out) noexcept {
    const BodyId clavId = isRight ? BodyId::RightClavicle : BodyId::LeftClavicle;
    const JointId shId = isRight ? JointId::RightShoulder : JointId::LeftShoulder;
    const JointId elId = isRight ? JointId::RightElbow : JointId::LeftElbow;
    const JointId wrId = isRight ? JointId::RightWrist : JointId::LeftWrist;

    const Quat& parentRot = rig.bodies[toIndex(clavId)].transform.rotation;
    Vec3 localDir = parentRot.inverseRotate(worldDir).normalized(-Vec3::unitY());
    // Bias straight-up directions slightly forward to avoid sideways antiparallel flips.
    if (localDir.y > 0.94f) {
        localDir = Vec3{localDir.x, localDir.y, localDir.z + 0.15f}.normalized();
    }

    const Quat qAim = Quat::fromTwoVectors(-Vec3::unitY(), localDir);
    out.joint(shId).setSphericalTarget(qAim, 0.95f);
    setGains(out, rig, shId, kpScale, kdScale, 0.95f);

    out.joint(elId).setHingeTarget(std::clamp(elbowFlexRad, 0.0f, degToRad(140.0f)), 0.95f);
    setGains(out, rig, elId, kpScale, kdScale, 0.95f);

    // Slight wrist extension prepares palms for ground/wall impact.
    setAnatomical(out, wrId, degToRad(-28.0f), 0.0f, 0.0f, 0.85f);
}

}  // namespace

void FallReflexBehavior::reset() noexcept {
    state_ = FallReflexState::Idle;
    forceFoetalCurl_ = false;
    wasAirborne_ = false;
    prevComVy_ = 0.0f;
    phaseTime_ = 0.0f;
    braceHoldTimer_ = 0.0f;
    lastBraceNormal_ = Vec3::unitZ();
}

void FallReflexBehavior::setRealParameter(std::string_view key, Real value) noexcept {
    if (key == "high_fall_height") {
        config_.highFallHeightThreshold = std::max(0.5f, value);
    } else if (key == "high_fall_speed") {
        config_.highFallSpeedThreshold = std::max(1.0f, value);
    } else if (key == "brace_horizon") {
        config_.braceTimeHorizon = std::clamp(value, 0.1f, 1.5f);
    } else if (key == "roll_speed") {
        config_.rollSpeedThreshold = std::max(0.5f, value);
    }
}

void FallReflexBehavior::setBoolParameter(std::string_view key, bool value) noexcept {
    if (key == "foetal_curl") {
        forceFoetalCurl_ = value;
    } else if (key == "active") {
        setActive(value);
    }
}

void FallReflexBehavior::setState(FallReflexState next, const BehaviorContext& ctx, Real value) {
    if (next == state_) {
        return;
    }
    state_ = next;
    ctx.events.emit(
        EventType::StateChanged, id(), ctx.simTime, BodyId::Pelvis,
        value, ctx.kinematics.comPosition, fallStateName(next));
}

void FallReflexBehavior::writeCatchFall(const BehaviorContext& ctx, BehaviorWriteBuffer& out) const noexcept {
    const auto& rig = ctx.rig;
    const auto& kin = ctx.kinematics;

    const Vec3 pelvisFwd = rig.bodies[toIndex(BodyId::Pelvis)].transform.transformVector(Vec3::unitZ());
    Vec3 fallDir{kin.comVelocity.x, -0.55f, kin.comVelocity.z};
    if (kin.comVelocity.x * kin.comVelocity.x + kin.comVelocity.z * kin.comVelocity.z < 0.15f) {
        fallDir = Vec3{pelvisFwd.x, -0.60f, pelvisFwd.z};
    }
    fallDir = fallDir.normalized(-Vec3::unitY());

    // Slightly spread arms outward so hands land shoulder-width apart instead of colliding.
    const Vec3 right = cross(Vec3::unitY(), Vec3{fallDir.x, 0.0f, fallDir.z}).normalized(Vec3::unitX());
    aimArmAlongDirection(rig, false, (fallDir - right * 0.35f).normalized(), degToRad(26.0f), 1.35f, 1.25f, out);
    aimArmAlongDirection(rig, true,  (fallDir + right * 0.35f).normalized(), degToRad(26.0f), 1.35f, 1.25f, out);

    // Tuck chin toward chest and bend knees slightly to absorb ground contact.
    setAnatomical(out, JointId::NeckJoint, degToRad(24.0f), 0.0f, 0.0f, 0.9f);
    setAnatomical(out, JointId::HeadJoint, degToRad(22.0f), 0.0f, 0.0f, 0.9f);
    setGains(out, rig, JointId::NeckJoint, 1.25f, 1.25f, 0.9f);
    setGains(out, rig, JointId::HeadJoint, 1.25f, 1.25f, 0.9f);

    out.joint(JointId::LeftKnee).setHingeTarget(degToRad(32.0f), 0.7f);
    out.joint(JointId::RightKnee).setHingeTarget(degToRad(32.0f), 0.7f);
}

void FallReflexBehavior::writeHighFallWindmill(const BehaviorContext& ctx, BehaviorWriteBuffer& out) const noexcept {
    const auto& rig = ctx.rig;
    const Real omega = kTwoPi * config_.windmillFrequencyHz * phaseTime_;

    // Counter-phase circular arm windmilling generates angular momentum compensation while airborne.
    const Real lPitch = -degToRad(95.0f) + degToRad(45.0f) * std::sin(omega);
    const Real lRoll = -degToRad(35.0f) - degToRad(25.0f) * std::cos(omega);
    const Real rPitch = -degToRad(95.0f) - degToRad(45.0f) * std::sin(omega);
    const Real rRoll =  degToRad(35.0f) + degToRad(25.0f) * std::cos(omega);

    setAnatomical(out, JointId::LeftShoulder, lPitch, lRoll, 0.0f, 0.95f);
    setAnatomical(out, JointId::RightShoulder, rPitch, rRoll, 0.0f, 0.95f);
    out.joint(JointId::LeftElbow).setHingeTarget(degToRad(28.0f), 0.85f);
    out.joint(JointId::RightElbow).setHingeTarget(degToRad(28.0f), 0.85f);
    setGains(out, rig, JointId::LeftShoulder, 1.15f, 1.10f, 0.95f);
    setGains(out, rig, JointId::RightShoulder, 1.15f, 1.10f, 0.95f);

    // Slight alternating leg pedaling + knee bend prepares for landing shock absorption.
    const Real pedal = degToRad(22.0f) * std::sin(omega * 0.85f);
    setAnatomical(out, JointId::LeftHip, degToRad(-28.0f) + pedal, degToRad(-6.0f), 0.0f, 0.85f);
    setAnatomical(out, JointId::RightHip, degToRad(-28.0f) - pedal, degToRad(6.0f), 0.0f, 0.85f);
    out.joint(JointId::LeftKnee).setHingeTarget(degToRad(46.0f), 0.85f);
    out.joint(JointId::RightKnee).setHingeTarget(degToRad(46.0f), 0.85f);

    // Keep spine braced uprightish and head slightly tucked.
    const JointId spines[4]{JointId::Spine0Joint, JointId::Spine1Joint, JointId::Spine2Joint, JointId::Spine3Joint};
    for (JointId sj : spines) {
        setAnatomical(out, sj, degToRad(4.0f), 0.0f, 0.0f, 0.65f);
    }
    setAnatomical(out, JointId::NeckJoint, degToRad(16.0f), 0.0f, 0.0f, 0.85f);
}

void FallReflexBehavior::writeBraceImpact(
    const BehaviorContext& ctx,
    const Vec3& hitNormal,
    BehaviorWriteBuffer& out) const noexcept {
    const auto& rig = ctx.rig;
    const Vec3 towardWall = (-hitNormal).normalized(Vec3::unitZ());
    const Vec3 right = cross(Vec3::unitY(), Vec3{towardWall.x, 0.0f, towardWall.z}).normalized(Vec3::unitX());

    // Raise both arms toward the imminent impact surface with flexed elbows to absorb shock.
    aimArmAlongDirection(rig, false, (towardWall + Vec3{0.0f, 0.35f, 0.0f} - right * 0.25f).normalized(),
                         degToRad(42.0f), 1.50f, 1.35f, out);
    aimArmAlongDirection(rig, true,  (towardWall + Vec3{0.0f, 0.35f, 0.0f} + right * 0.25f).normalized(),
                         degToRad(42.0f), 1.50f, 1.35f, out);

    // Protect head/neck and curl upper spine away from surface.
    setAnatomical(out, JointId::NeckJoint, degToRad(26.0f), 0.0f, 0.0f, 0.95f);
    setAnatomical(out, JointId::HeadJoint, degToRad(20.0f), 0.0f, 0.0f, 0.95f);

    const JointId spines[4]{JointId::Spine0Joint, JointId::Spine1Joint, JointId::Spine2Joint, JointId::Spine3Joint};
    for (JointId sj : spines) {
        setAnatomical(out, sj, degToRad(6.0f), 0.0f, 0.0f, 0.75f);
        setGains(out, rig, sj, 1.25f, 1.30f, 0.75f);
    }
}

void FallReflexBehavior::writeRolling(const BehaviorContext& ctx, BehaviorWriteBuffer& out) const noexcept {
    const auto& rig = ctx.rig;

    // Compact rounded tuck across spine, hips, knees, and arms promotes smooth rolling down slopes/stairs.
    const JointId spines[4]{JointId::Spine0Joint, JointId::Spine1Joint, JointId::Spine2Joint, JointId::Spine3Joint};
    for (JointId sj : spines) {
        setAnatomical(out, sj, degToRad(16.0f), 0.0f, 0.0f, 0.90f);
        setGains(out, rig, sj, 0.95f, 1.15f, 0.90f);
    }

    setAnatomical(out, JointId::NeckJoint, degToRad(28.0f), 0.0f, 0.0f, 0.95f);
    setAnatomical(out, JointId::HeadJoint, degToRad(24.0f), 0.0f, 0.0f, 0.95f);

    setAnatomical(out, JointId::LeftShoulder, degToRad(-75.0f), degToRad(25.0f), 0.0f, 0.90f);
    setAnatomical(out, JointId::RightShoulder, degToRad(-75.0f), degToRad(-25.0f), 0.0f, 0.90f);
    out.joint(JointId::LeftElbow).setHingeTarget(degToRad(110.0f), 0.90f);
    out.joint(JointId::RightElbow).setHingeTarget(degToRad(110.0f), 0.90f);

    setAnatomical(out, JointId::LeftHip, degToRad(-68.0f), degToRad(-4.0f), 0.0f, 0.85f);
    setAnatomical(out, JointId::RightHip, degToRad(-68.0f), degToRad(4.0f), 0.0f, 0.85f);
    out.joint(JointId::LeftKnee).setHingeTarget(degToRad(102.0f), 0.85f);
    out.joint(JointId::RightKnee).setHingeTarget(degToRad(102.0f), 0.85f);
}

void FallReflexBehavior::writeFoetalCurl(const BehaviorContext& ctx, BehaviorWriteBuffer& out) const noexcept {
    const auto& rig = ctx.rig;

    const JointId spines[4]{JointId::Spine0Joint, JointId::Spine1Joint, JointId::Spine2Joint, JointId::Spine3Joint};
    for (JointId sj : spines) {
        setAnatomical(out, sj, degToRad(20.0f), 0.0f, 0.0f, 1.0f);
        setGains(out, rig, sj, 1.10f, 1.20f, 1.0f);
    }

    setAnatomical(out, JointId::NeckJoint, degToRad(32.0f), 0.0f, 0.0f, 1.0f);
    setAnatomical(out, JointId::HeadJoint, degToRad(30.0f), 0.0f, 0.0f, 1.0f);

    // Cross forearms tightly in front of face/chest.
    setAnatomical(out, JointId::LeftShoulder, degToRad(-95.0f), degToRad(32.0f), 0.0f, 1.0f);
    setAnatomical(out, JointId::RightShoulder, degToRad(-95.0f), degToRad(-32.0f), 0.0f, 1.0f);
    out.joint(JointId::LeftElbow).setHingeTarget(degToRad(128.0f), 1.0f);
    out.joint(JointId::RightElbow).setHingeTarget(degToRad(128.0f), 1.0f);

    // Pull knees tightly up toward abdomen.
    setAnatomical(out, JointId::LeftHip, degToRad(-88.0f), degToRad(-5.0f), 0.0f, 1.0f);
    setAnatomical(out, JointId::RightHip, degToRad(-88.0f), degToRad(5.0f), 0.0f, 1.0f);
    out.joint(JointId::LeftKnee).setHingeTarget(degToRad(130.0f), 1.0f);
    out.joint(JointId::RightKnee).setHingeTarget(degToRad(130.0f), 1.0f);
}

void FallReflexBehavior::update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) {
    const auto& rig = ctx.rig;
    const auto& kin = ctx.kinematics;
    phaseTime_ += ctx.dt;

    if (braceHoldTimer_ > 0.0f) {
        braceHoldTimer_ = std::max(0.0f, braceHoldTimer_ - ctx.dt);
    }

    // Contact summary across entire rig
    bool anyContact = false;
    bool torsoOrPelvisContact = false;
    for (std::size_t i = 0; i < kBodyCount; ++i) {
        if (rig.bodies[i].inContact) {
            anyContact = true;
            if (i == toIndex(BodyId::Pelvis) ||
                (i >= toIndex(BodyId::Spine0) && i <= toIndex(BodyId::Spine3))) {
                torsoOrPelvisContact = true;
            }
        }
    }

    // Ground clearance query directly below COM
    Real groundClearance = kin.comPosition.y;
    if (ctx.world != nullptr) {
        RaycastHit groundHit{};
        if (ctx.world->raycast(kin.comPosition, {0.0f, -1.0f, 0.0f}, 8.0f, groundHit)) {
            groundClearance = groundHit.distance;
        }
    }

    const Real comSpeed = kin.comVelocity.length();
    const Real horizSpeed = std::sqrt(kin.comVelocity.x * kin.comVelocity.x + kin.comVelocity.z * kin.comVelocity.z);
    const Real pelvisOmegaMag = rig.bodies[toIndex(BodyId::Pelvis)].angularVelocity.length();
    const Real pelvisHeight = rig.bodies[toIndex(BodyId::Pelvis)].transform.position.y - kin.supportCenter.y;

    const bool airborne = !anyContact && (groundClearance > 1.25f || kin.comVelocity.y < -1.8f);

    // Emit ImpactLanded when transitioning from airborne descent to solid contact.
    if (wasAirborne_ && anyContact && prevComVy_ < -config_.landingImpactSpeed) {
        ctx.events.emit(
            EventType::ImpactLanded, id(), ctx.simTime, BodyId::Pelvis,
            std::abs(prevComVy_), kin.comPosition, "Landing impact");
    }
    wasAirborne_ = airborne;

    // Velocity-path raycast for imminent obstacle bracing
    bool braceTriggered = false;
    Vec3 braceNormal = lastBraceNormal_;
    if (ctx.world != nullptr && comSpeed > config_.braceSpeedThreshold) {
        const Vec3 dir = kin.comVelocity / comSpeed;
        const Real lookAhead = std::clamp(comSpeed * config_.braceTimeHorizon, 0.35f, 2.2f);
        RaycastHit hit{};
        const Vec3 chestPos = rig.bodies[toIndex(BodyId::Spine2)].transform.position;
        if (ctx.world->raycast(chestPos, dir, lookAhead, hit)) {
            // Skip plain flat floor directly under standing feet unless tilted/falling rapidly.
            const bool isFlatFloorStanding = kin.hasFootSupport && hit.normal.y > 0.85f && kin.uprightness > 0.8f;
            if (!isFlatFloorStanding) {
                braceTriggered = true;
                braceNormal = hit.normal;
                lastBraceNormal_ = hit.normal;
                if (braceHoldTimer_ <= 0.0f) {
                    ctx.events.emit(
                        EventType::ImpactBraced, id(), ctx.simTime, BodyId::Spine2,
                        hit.distance, hit.point, "Imminent impact");
                }
                braceHoldTimer_ = 0.25f;
            }
        }
    }

    // Priority selection among fall reflex sub-states
    if (forceFoetalCurl_) {
        setState(FallReflexState::FoetalCurl, ctx, 1.0f);
        writeFoetalCurl(ctx, out);
    } else if (braceTriggered || braceHoldTimer_ > 0.0f) {
        setState(FallReflexState::BraceImpact, ctx, comSpeed);
        writeBraceImpact(ctx, braceNormal, out);
    } else if (airborne && (groundClearance > config_.highFallHeightThreshold ||
                            kin.comVelocity.y < -config_.highFallSpeedThreshold)) {
        setState(FallReflexState::HighFallWindmill, ctx, groundClearance);
        writeHighFallWindmill(ctx, out);
    } else if (torsoOrPelvisContact &&
               (horizSpeed > config_.rollSpeedThreshold || pelvisOmegaMag > config_.rollOmegaThreshold)) {
        setState(FallReflexState::Rolling, ctx, std::max(horizSpeed, pelvisOmegaMag));
        writeRolling(ctx, out);
    } else if (kin.uprightness < config_.catchFallUprightThreshold ||
               pelvisHeight < config_.catchFallPelvisHeight ||
               (!kin.hasFootSupport && kin.comVelocity.y < -0.9f)) {
        setState(FallReflexState::CatchFall, ctx, kin.uprightness);
        writeCatchFall(ctx, out);
    } else {
        // Standby: write zero overrides so BalanceBehavior has full authority.
        setState(FallReflexState::Idle, ctx, 0.0f);
    }

    prevComVy_ = kin.comVelocity.y;
}

}  // namespace kinesis
