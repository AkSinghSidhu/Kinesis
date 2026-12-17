#include "kinesis/behaviors/perturbation_behaviors.hpp"

#include <algorithm>
#include <cmath>

namespace kinesis {

namespace {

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

/// Exact analytical 2-link shoulder/elbow target solver in parent-local coordinates.
void solveTwoLinkArmGrab(
    const HumanoidRig& rig,
    bool isRight,
    const Vec3& targetWorld,
    Real stiffnessScale,
    BehaviorWriteBuffer& out) noexcept {
    const BodyId clavId = isRight ? BodyId::RightClavicle : BodyId::LeftClavicle;
    const JointId shId = isRight ? JointId::RightShoulder : JointId::LeftShoulder;
    const JointId elId = isRight ? JointId::RightElbow : JointId::LeftElbow;
    const JointId wrId = isRight ? JointId::RightWrist : JointId::LeftWrist;

    const auto& clavState = rig.bodies[toIndex(clavId)];
    const auto& shDesc = rig.jointDescs[toIndex(shId)];
    const Vec3 shoulderWorld = clavState.transform.transformPoint(shDesc.parentAnchor);
    const Vec3 toTargetLocal = clavState.transform.inverseTransformVector(targetWorld - shoulderWorld);

    constexpr Real kUpperLen = 0.30f;  // 1.45 - 1.15 m
    constexpr Real kLowerLen = 0.34f;  // 1.15 - 0.81 m
    const Real maxReach = kUpperLen + kLowerLen - 0.02f;
    const Real dist = std::clamp(toTargetLocal.length(), 0.14f, maxReach);

    Vec3 aimDir = toTargetLocal.normalized(-Vec3::unitY());
    if (aimDir.y > 0.94f) {
        aimDir = Vec3{aimDir.x, aimDir.y, aimDir.z + 0.15f}.normalized();
    }

    const Real cosInternal = std::clamp(
        (kUpperLen * kUpperLen + kLowerLen * kLowerLen - dist * dist) / (2.0f * kUpperLen * kLowerLen),
        -1.0f, 1.0f);
    const Real elbowFlex = std::clamp(kPi - std::acos(cosInternal), 0.0f, degToRad(138.0f));

    // Compensate shoulder tilt downward so elbow flexion around -X lifts hand back onto aim line.
    const Real cosShoulderOff = std::clamp(
        (kUpperLen * kUpperLen + dist * dist - kLowerLen * kLowerLen) / (2.0f * kUpperLen * dist),
        -1.0f, 1.0f);
    const Real shoulderDrop = std::acos(cosShoulderOff);

    const Quat qAim = Quat::fromTwoVectors(-Vec3::unitY(), aimDir);
    const Quat qShoulder = (qAim * Quat::fromAxisAngle(Vec3::unitX(), shoulderDrop)).normalized();

    out.joint(shId).setSphericalTarget(qShoulder, 1.0f);
    setGains(out, rig, shId, stiffnessScale, stiffnessScale * 1.1f, 1.0f);

    out.joint(elId).setHingeTarget(elbowFlex, 1.0f);
    setGains(out, rig, elId, stiffnessScale, stiffnessScale * 1.1f, 1.0f);

    setAnatomical(out, wrId, degToRad(-15.0f), 0.0f, 0.0f, 0.8f);
}

Real smoothStep01(Real x) noexcept {
    const Real t = std::clamp(x, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

}  // namespace

// --- HitReactionBehavior ---

void HitReactionBehavior::reset() noexcept {
    active_ = false;
    pendingEvent_ = false;
    hitBody_ = BodyId::Spine2;
    worldImpulseDir_ = {0.0f, 0.0f, -1.0f};
    intensity_ = 1.0f;
    duration_ = 0.55f;
    elapsed_ = 0.0f;
}

void HitReactionBehavior::triggerHit(
    BodyId hitBody,
    const Vec3& worldImpulseDir,
    Real intensity,
    Real durationSec) noexcept {
    hitBody_ = hitBody;
    worldImpulseDir_ = worldImpulseDir.normalized({0.0f, 0.0f, -1.0f});
    intensity_ = std::clamp(intensity, 0.1f, 2.0f);
    duration_ = std::max(0.15f, durationSec);
    elapsed_ = 0.0f;
    active_ = true;
    pendingEvent_ = true;
}

void HitReactionBehavior::setRealParameter(std::string_view key, Real value) noexcept {
    if (key == "intensity") {
        intensity_ = std::clamp(value, 0.1f, 2.0f);
    } else if (key == "duration") {
        duration_ = std::max(0.15f, value);
    }
}

void HitReactionBehavior::setVec3Parameter(std::string_view key, const Vec3& value) noexcept {
    if (key == "hit_dir") {
        worldImpulseDir_ = value.normalized({0.0f, 0.0f, -1.0f});
        elapsed_ = 0.0f;
        pendingEvent_ = true;
        active_ = true;
    }
}

void HitReactionBehavior::setBoolParameter(std::string_view key, bool value) noexcept {
    if (key == "active") {
        setActive(value);
        if (value) {
            elapsed_ = 0.0f;
            pendingEvent_ = true;
        }
    }
}

void HitReactionBehavior::update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) {
    if (pendingEvent_) {
        pendingEvent_ = false;
        ctx.events.emit(
            EventType::FlinchTriggered, id(), ctx.simTime, hitBody_,
            intensity_, ctx.rig.bodies[toIndex(hitBody_)].transform.position, "HitReaction");
    }

    elapsed_ += ctx.dt;
    if (elapsed_ >= duration_) {
        active_ = false;
        return;
    }

    const Real attack = smoothStep01(elapsed_ / 0.06f);
    const Real decay = std::exp(-elapsed_ / std::max(0.08f, duration_ * 0.42f));
    const Real env = std::clamp(attack * decay * intensity_, 0.0f, 1.0f);

    const Quat& pelvisRot = ctx.rig.bodies[toIndex(BodyId::Pelvis)].transform.rotation;
    const Vec3 localDir = pelvisRot.inverseRotate(worldImpulseDir_);

    // Backward push (localDir.z < 0) arches spine back (pitchX < 0); forward push hunches forward.
    const Real recoilPitch = std::clamp(localDir.z * degToRad(26.0f), degToRad(-28.0f), degToRad(28.0f));
    const Real recoilRoll = std::clamp(-localDir.x * degToRad(20.0f), degToRad(-22.0f), degToRad(22.0f));

    const BodyGroup hitGroup = ctx.rig.bodyDescs[toIndex(hitBody_)].group;
    Real twistSign = 0.0f;
    if (hitGroup == BodyGroup::LeftArm || hitGroup == BodyGroup::LeftLeg) {
        twistSign = -1.0f;
    } else if (hitGroup == BodyGroup::RightArm || hitGroup == BodyGroup::RightLeg) {
        twistSign = 1.0f;
    } else {
        twistSign = std::clamp(localDir.x, -1.0f, 1.0f);
    }

    const JointId spines[4]{JointId::Spine0Joint, JointId::Spine1Joint, JointId::Spine2Joint, JointId::Spine3Joint};
    for (int i = 0; i < 4; ++i) {
        setAnatomical(
            out, spines[i],
            recoilPitch * (0.28f + 0.08f * static_cast<Real>(i)),
            recoilRoll * 0.35f,
            twistSign * degToRad(14.0f) * 0.45f,
            env);
    }

    // Neck/head whip along impulse then recover.
    setAnatomical(out, JointId::NeckJoint, recoilPitch * 0.7f, recoilRoll * 0.5f, twistSign * degToRad(16.0f), env);
    setAnatomical(out, JointId::HeadJoint, recoilPitch * 0.6f, recoilRoll * 0.4f, twistSign * degToRad(14.0f), env);

    // Flinching arm raise / guard reaction biased toward the struck side.
    const bool hitLeft = (hitGroup == BodyGroup::LeftArm || localDir.x > 0.25f);
    const bool hitRight = (hitGroup == BodyGroup::RightArm || localDir.x < -0.25f);

    if (hitLeft || (!hitLeft && !hitRight)) {
        setAnatomical(out, JointId::LeftShoulder, degToRad(-55.0f), degToRad(-28.0f), 0.0f, env * 0.9f);
        out.joint(JointId::LeftElbow).setHingeTarget(degToRad(88.0f), env * 0.9f);
    }
    if (hitRight || (!hitLeft && !hitRight)) {
        setAnatomical(out, JointId::RightShoulder, degToRad(-55.0f), degToRad(28.0f), 0.0f, env * 0.9f);
        out.joint(JointId::RightElbow).setHingeTarget(degToRad(88.0f), env * 0.9f);
    }

    // Brief softening on struck extremity mimics impact shock before recovery.
    if (hitGroup == BodyGroup::LeftArm || hitGroup == BodyGroup::RightArm ||
        hitGroup == BodyGroup::LeftLeg || hitGroup == BodyGroup::RightLeg) {
        out.scaleGroupMuscles(ctx.rig, static_cast<std::uint32_t>(hitGroup), 1.0f - 0.55f * env);
    }
}

// --- BlastResponseBehavior ---

void BlastResponseBehavior::reset() noexcept {
    active_ = false;
    pendingEvent_ = false;
    origin_ = Vec3::zero();
    strength_ = 1.0f;
    radius_ = 6.0f;
    duration_ = 1.2f;
    elapsed_ = 0.0f;
}

void BlastResponseBehavior::triggerBlast(
    const Vec3& origin,
    Real strength,
    Real radius,
    Real durationSec) noexcept {
    origin_ = origin;
    strength_ = std::clamp(strength, 0.1f, 3.0f);
    radius_ = std::max(0.5f, radius);
    duration_ = std::max(0.4f, durationSec);
    elapsed_ = 0.0f;
    active_ = true;
    pendingEvent_ = true;
}

void BlastResponseBehavior::setRealParameter(std::string_view key, Real value) noexcept {
    if (key == "strength") {
        strength_ = std::clamp(value, 0.1f, 3.0f);
    } else if (key == "radius") {
        radius_ = std::max(0.5f, value);
    } else if (key == "duration") {
        duration_ = std::max(0.4f, value);
    }
}

void BlastResponseBehavior::setVec3Parameter(std::string_view key, const Vec3& value) noexcept {
    if (key == "origin") {
        origin_ = value;
        elapsed_ = 0.0f;
        pendingEvent_ = true;
        active_ = true;
    }
}

void BlastResponseBehavior::setBoolParameter(std::string_view key, bool value) noexcept {
    if (key == "active") {
        setActive(value);
    }
}

void BlastResponseBehavior::update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) {
    const Vec3 delta = ctx.kinematics.comPosition - origin_;
    const Real dist = delta.length();
    const Real atten = std::clamp(1.0f - dist / std::max(radius_, 0.5f), 0.15f, 1.0f);

    if (pendingEvent_) {
        pendingEvent_ = false;
        ctx.events.emit(
            EventType::BlastApplied, id(), ctx.simTime, BodyId::Pelvis,
            strength_ * atten, origin_, "BlastResponse");
    }

    elapsed_ += ctx.dt;
    if (elapsed_ >= duration_) {
        active_ = false;
        return;
    }

    const Real tNorm = elapsed_ / duration_;
    const Real shieldWeight = std::clamp((1.0f - smoothStep01((tNorm - 0.15f) / 0.65f)) * atten * strength_, 0.0f, 1.0f);

    // Shield head & face with both forearms while curling spine away from blast wave.
    setAnatomical(out, JointId::LeftShoulder, degToRad(-105.0f), degToRad(26.0f), 0.0f, shieldWeight);
    setAnatomical(out, JointId::RightShoulder, degToRad(-105.0f), degToRad(-26.0f), 0.0f, shieldWeight);
    out.joint(JointId::LeftElbow).setHingeTarget(degToRad(115.0f), shieldWeight);
    out.joint(JointId::RightElbow).setHingeTarget(degToRad(115.0f), shieldWeight);

    setAnatomical(out, JointId::NeckJoint, degToRad(28.0f), 0.0f, 0.0f, shieldWeight);
    setAnatomical(out, JointId::HeadJoint, degToRad(24.0f), 0.0f, 0.0f, shieldWeight);

    const JointId spines[4]{JointId::Spine0Joint, JointId::Spine1Joint, JointId::Spine2Joint, JointId::Spine3Joint};
    for (JointId sj : spines) {
        setAnatomical(out, sj, degToRad(12.0f), 0.0f, 0.0f, shieldWeight * 0.85f);
    }

    // Gradually relax muscle tone post-blast so landing collapses organically.
    const Real toneFactor = std::clamp(1.0f - 0.60f * atten * smoothStep01(tNorm / 0.5f), 0.30f, 1.0f);
    out.scaleAllMuscles(toneFactor);
}

// --- GrabBehavior ---

void GrabBehavior::reset() noexcept {
    active_ = false;
    for (auto& h : hands_) {
        h = HandTarget{};
    }
}

void GrabBehavior::setGrabTarget(GrabHand hand, const Vec3& worldPos, bool enabled) noexcept {
    auto& h = hands_[static_cast<std::size_t>(hand)];
    h.worldPos = worldPos;
    h.enabled = enabled;
    if (!enabled) {
        h.acquired = false;
    }
    active_ = hands_[0].enabled || hands_[1].enabled;
}

void GrabBehavior::setRealParameter(std::string_view key, Real value) noexcept {
    if (key == "acquire_distance") {
        acquireDistance_ = std::max(0.05f, value);
    } else if (key == "stiffness_scale") {
        stiffnessScale_ = std::clamp(value, 0.5f, 2.5f);
    }
}

void GrabBehavior::setVec3Parameter(std::string_view key, const Vec3& value) noexcept {
    if (key == "left_target") {
        setGrabTarget(GrabHand::Left, value, true);
    } else if (key == "right_target") {
        setGrabTarget(GrabHand::Right, value, true);
    } else if (key == "both_target") {
        setGrabTarget(GrabHand::Left, value + Vec3{-0.22f, 0.0f, 0.0f}, true);
        setGrabTarget(GrabHand::Right, value + Vec3{0.22f, 0.0f, 0.0f}, true);
    }
}

void GrabBehavior::setBoolParameter(std::string_view key, bool value) noexcept {
    if (key == "release_all" && value) {
        hands_[0].enabled = false;
        hands_[1].enabled = false;
    } else if (key == "active") {
        setActive(value);
    }
}

void GrabBehavior::update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) {
    bool anyEnabled = false;
    for (int i = 0; i < 2; ++i) {
        auto& h = hands_[static_cast<std::size_t>(i)];
        const bool isRight = (i == 1);
        const BodyId handBody = isRight ? BodyId::RightHand : BodyId::LeftHand;
        const Vec3 handPos = ctx.rig.bodies[toIndex(handBody)].transform.position;

        if (!h.enabled) {
            if (h.acquired) {
                h.acquired = false;
                ctx.events.emit(
                    EventType::GrabReleased, id(), ctx.simTime, handBody,
                    0.0f, handPos, isRight ? "Right" : "Left");
            }
            continue;
        }

        anyEnabled = true;
        solveTwoLinkArmGrab(ctx.rig, isRight, h.worldPos, stiffnessScale_, out);

        const Real dist = (handPos - h.worldPos).length();
        if (!h.acquired && dist <= acquireDistance_) {
            h.acquired = true;
            ctx.events.emit(
                EventType::GrabAcquired, id(), ctx.simTime, handBody,
                dist, h.worldPos, isRight ? "Right" : "Left");
        } else if (h.acquired && dist > acquireDistance_ * 2.2f) {
            h.acquired = false;
            ctx.events.emit(
                EventType::GrabReleased, id(), ctx.simTime, handBody,
                dist, handPos, isRight ? "Right" : "Left");
        }
    }

    if (!anyEnabled) {
        active_ = false;
    }
}

// --- PanicFireBehavior ---

void PanicFireBehavior::reset() noexcept {
    active_ = false;
    intensity_ = 1.0f;
    frequencyHz_ = 3.8f;
    time_ = 0.0f;
}

void PanicFireBehavior::setRealParameter(std::string_view key, Real value) noexcept {
    if (key == "intensity") {
        setIntensity(value);
    } else if (key == "frequency_hz") {
        frequencyHz_ = std::clamp(value, 1.0f, 7.0f);
    }
}

void PanicFireBehavior::setBoolParameter(std::string_view key, bool value) noexcept {
    if (key == "active" || key == "on_fire") {
        setActive(value);
    }
}

void PanicFireBehavior::update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) {
    time_ += ctx.dt;
    const Real w = kTwoPi * frequencyHz_ * time_;
    const Real a = intensity_;

    // Rapid asymmetric swatting/flailing across shoulders & elbows.
    setAnatomical(out, JointId::LeftShoulder,
                  degToRad(-75.0f) + degToRad(38.0f) * std::sin(w),
                  degToRad(-28.0f) + degToRad(30.0f) * std::cos(w * 1.15f),
                  0.0f, 0.95f * a);
    setAnatomical(out, JointId::RightShoulder,
                  degToRad(-75.0f) - degToRad(38.0f) * std::sin(w + 0.7f),
                  degToRad(28.0f) - degToRad(30.0f) * std::cos(w * 1.15f + 0.5f),
                  0.0f, 0.95f * a);

    out.joint(JointId::LeftElbow).setHingeTarget(degToRad(75.0f) + degToRad(35.0f) * std::sin(w * 1.4f), 0.9f * a);
    out.joint(JointId::RightElbow).setHingeTarget(degToRad(75.0f) - degToRad(35.0f) * std::sin(w * 1.4f), 0.9f * a);

    // Agitated torso twist + hunching + rapid head shake.
    const JointId spines[4]{JointId::Spine0Joint, JointId::Spine1Joint, JointId::Spine2Joint, JointId::Spine3Joint};
    for (JointId sj : spines) {
        setAnatomical(out, sj,
                      degToRad(8.0f) + degToRad(5.0f) * std::sin(w * 0.7f),
                      degToRad(6.0f) * std::cos(w * 0.65f),
                      degToRad(10.0f) * std::sin(w * 0.8f),
                      0.85f * a);
    }
    setAnatomical(out, JointId::NeckJoint, degToRad(12.0f), 0.0f, degToRad(22.0f) * std::sin(w * 1.3f), 0.9f * a);
    setAnatomical(out, JointId::HeadJoint, degToRad(10.0f), 0.0f, degToRad(18.0f) * std::sin(w * 1.3f), 0.9f * a);

    // Mild frantic knee pumping while keeping feet roughly under character.
    out.joint(JointId::LeftKnee).setHingeTarget(degToRad(18.0f) + degToRad(14.0f) * std::max(0.0f, std::sin(w * 0.9f)), 0.55f * a);
    out.joint(JointId::RightKnee).setHingeTarget(degToRad(18.0f) + degToRad(14.0f) * std::max(0.0f, -std::sin(w * 0.9f)), 0.55f * a);
}

// --- InjuryRelaxBehavior ---

int InjuryRelaxBehavior::groupToSlot(BodyGroup group) noexcept {
    switch (group) {
        case BodyGroup::Pelvis:   return 0;
        case BodyGroup::LeftLeg:  return 1;
        case BodyGroup::RightLeg: return 2;
        case BodyGroup::Spine:    return 3;
        case BodyGroup::HeadNeck: return 4;
        case BodyGroup::LeftArm:  return 5;
        case BodyGroup::RightArm: return 6;
        default:                  return -1;
    }
}

void InjuryRelaxBehavior::reset() noexcept {
    active_ = true;
    pendingEvent_ = false;
    globalTarget_ = 1.0f;
    globalCurrent_ = 1.0f;
    groupTargets_.fill(1.0f);
    groupCurrent_.fill(1.0f);
}

void InjuryRelaxBehavior::setGlobalScale(Real targetScale) noexcept {
    const Real clamped = std::clamp(targetScale, 0.0f, 1.0f);
    if (std::abs(clamped - globalTarget_) > 1.0e-3f) {
        globalTarget_ = clamped;
        pendingEvent_ = true;
    }
}

void InjuryRelaxBehavior::setGroupScale(BodyGroup group, Real targetScale) noexcept {
    const int slot = groupToSlot(group);
    if (slot < 0) {
        return;
    }
    const Real clamped = std::clamp(targetScale, 0.0f, 1.0f);
    if (std::abs(clamped - groupTargets_[static_cast<std::size_t>(slot)]) > 1.0e-3f) {
        groupTargets_[static_cast<std::size_t>(slot)] = clamped;
        pendingEvent_ = true;
    }
}

void InjuryRelaxBehavior::setRelaxed(bool relaxed) noexcept {
    setGlobalScale(relaxed ? 0.10f : 1.0f);
}

Real InjuryRelaxBehavior::groupScale(BodyGroup group) const noexcept {
    const int slot = groupToSlot(group);
    return (slot >= 0) ? groupCurrent_[static_cast<std::size_t>(slot)] : globalCurrent_;
}

void InjuryRelaxBehavior::setRealParameter(std::string_view key, Real value) noexcept {
    if (key == "global_scale") {
        setGlobalScale(value);
    } else if (key == "left_arm_scale") {
        setGroupScale(BodyGroup::LeftArm, value);
    } else if (key == "right_arm_scale") {
        setGroupScale(BodyGroup::RightArm, value);
    } else if (key == "left_leg_scale") {
        setGroupScale(BodyGroup::LeftLeg, value);
    } else if (key == "right_leg_scale") {
        setGroupScale(BodyGroup::RightLeg, value);
    } else if (key == "spine_scale") {
        setGroupScale(BodyGroup::Spine, value);
    } else if (key == "ramp_rate") {
        setRampRate(value);
    }
}

void InjuryRelaxBehavior::setBoolParameter(std::string_view key, bool value) noexcept {
    if (key == "relaxed") {
        setRelaxed(value);
    } else if (key == "active") {
        setActive(value);
    }
}

void InjuryRelaxBehavior::update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) {
    if (pendingEvent_) {
        pendingEvent_ = false;
        ctx.events.emit(
            EventType::InjuryChanged, id(), ctx.simTime, BodyId::Pelvis,
            globalTarget_, ctx.kinematics.comPosition, "InjuryRelax");
    }

    const Real alpha = std::clamp(1.0f - std::exp(-rampRate_ * ctx.dt), 0.0f, 1.0f);
    globalCurrent_ += (globalTarget_ - globalCurrent_) * alpha;
    out.scaleAllMuscles(globalCurrent_);

    const BodyGroup groups[7]{
        BodyGroup::Pelvis, BodyGroup::LeftLeg, BodyGroup::RightLeg,
        BodyGroup::Spine, BodyGroup::HeadNeck, BodyGroup::LeftArm, BodyGroup::RightArm
    };
    for (std::size_t i = 0; i < 7; ++i) {
        groupCurrent_[i] += (groupTargets_[i] - groupCurrent_[i]) * alpha;
        if (groupCurrent_[i] < 0.999f) {
            out.scaleGroupMuscles(ctx.rig, static_cast<std::uint32_t>(groups[i]), groupCurrent_[i]);
        }
    }
}

}  // namespace kinesis
