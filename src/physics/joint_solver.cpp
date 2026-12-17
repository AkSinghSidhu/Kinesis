#include "kinesis/physics/joint_solver.hpp"

#include <algorithm>
#include <cmath>

namespace kinesis {

namespace {

inline bool isKinematic(std::uint32_t mask, std::size_t bodyIdx) noexcept {
    return (mask & (1u << bodyIdx)) != 0u;
}

inline Real effectiveInvMass(const HumanoidRig& rig, std::size_t idx, std::uint32_t kinMask) noexcept {
    return isKinematic(kinMask, idx) ? 0.0f : rig.bodyDescs[idx].massProps.invMass;
}

inline Mat3 effectiveInvInertia(const HumanoidRig& rig, std::size_t idx, std::uint32_t kinMask) noexcept {
    return isKinematic(kinMask, idx) ? Mat3::zero() : rig.bodies[idx].invInertiaWorld;
}

/// World-space inverse inertia about a joint anchor offset r from body COM (parallel-axis theorem).
Mat3 anchorInvInertiaWorld(const BodyDesc& desc, const BodyState& st, const Vec3& rWorld) noexcept {
    const Mat3 rot = Mat3::fromQuat(st.transform.rotation);
    const Mat3 iComWorld = rot * desc.massProps.inertiaLocal * rot.transposed();
    const Real rSq = rWorld.lengthSq();
    const Real m = desc.mass;
    const Mat3 parallelAxis{
        {m * (rSq - rWorld.x * rWorld.x), -m * rWorld.y * rWorld.x,         -m * rWorld.z * rWorld.x},
        {-m * rWorld.x * rWorld.y,         m * (rSq - rWorld.y * rWorld.y), -m * rWorld.z * rWorld.y},
        {-m * rWorld.x * rWorld.z,        -m * rWorld.y * rWorld.z,          m * (rSq - rWorld.z * rWorld.z)}
    };
    return (iComWorld + parallelAxis).inverse();
}

void iterateSoftMotor1D(
    const Vec3& axisWorld,
    Real angleError,
    Real kp,
    Real kd,
    Real maxImpulse,
    Real dt,
    const Mat3& invIp,
    const Mat3& invIc,
    Vec3& omegaP,
    Vec3& omegaC,
    Real& accumImpulse) noexcept {
    if (maxImpulse <= kEpsilon || (kp <= kEpsilon && kd <= kEpsilon)) {
        return;
    }
    const Real denom = kd + dt * kp;
    if (denom <= kEpsilon) {
        return;
    }
    const Real gamma = 1.0f / (dt * denom);
    const Real velTarget = (kp / denom) * angleError;
    const Real kAxis = dot(axisWorld, (invIp + invIc) * axisWorld);
    const Real effMass = kAxis + gamma;
    if (effMass <= kEpsilon) {
        return;
    }

    const Real relOmegaAxis = dot(axisWorld, omegaC - omegaP);
    const Real delta = (velTarget - relOmegaAxis - gamma * accumImpulse) / effMass;
    const Real oldAccum = accumImpulse;
    accumImpulse = std::clamp(oldAccum + delta, -maxImpulse, maxImpulse);
    const Vec3 applied = axisWorld * (accumImpulse - oldAccum);

    omegaC += invIc * applied;
    omegaP -= invIp * applied;
}

void iterateSoftMotor3D(
    const Vec3& errWorld,
    Real kp,
    Real kd,
    Real maxImpulse,
    Real dt,
    const Mat3& invIp,
    const Mat3& invIc,
    Vec3& omegaP,
    Vec3& omegaC,
    Vec3& accumImpulse) noexcept {
    if (maxImpulse <= kEpsilon || (kp <= kEpsilon && kd <= kEpsilon)) {
        return;
    }
    const Real denom = kd + dt * kp;
    if (denom <= kEpsilon) {
        return;
    }
    const Real gamma = 1.0f / (dt * denom);
    const Mat3 A = (invIp + invIc) + Mat3::diagonal({gamma, gamma, gamma});
    const Mat3 Ainv = A.inverse();

    const Vec3 rhs = errWorld * (kp / denom) - (omegaC - omegaP) - accumImpulse * gamma;
    const Vec3 delta = Ainv * rhs;
    const Vec3 oldAccum = accumImpulse;
    accumImpulse = (oldAccum + delta).clampedMagnitude(maxImpulse);
    const Vec3 applied = accumImpulse - oldAccum;

    omegaC += invIc * applied;
    omegaP -= invIp * applied;
}

}  // namespace

std::array<BodyWrench, kBodyCount> computeExternalJointTorques(
    const HumanoidRig& rig,
    Real dt) noexcept {
    std::array<BodyWrench, kBodyCount> wrenches{};
    const Real safeDt = std::max(dt, 1.0e-4f);

    for (std::size_t i = 0; i < kJointCount; ++i) {
        const auto& jd = rig.jointDescs[i];
        const auto& act = rig.actuators[i];
        const std::size_t pIdx = toIndex(jd.parentBody);
        const std::size_t cIdx = toIndex(jd.childBody);
        const auto& bp = rig.bodies[pIdx];
        const auto& bc = rig.bodies[cIdx];

        const Vec3 rp = bp.transform.transformVector(jd.parentAnchor);
        const Vec3 rc = bc.transform.transformVector(jd.childAnchor);
        const Mat3 invIp = anchorInvInertiaWorld(rig.bodyDescs[pIdx], bp, rp);
        const Mat3 invIc = anchorInvInertiaWorld(rig.bodyDescs[cIdx], bc, rc);
        const Mat3 K = invIp + invIc;

        const Vec3 relOmega = bc.angularVelocity - bp.angularVelocity;
        const Real activeScale = act.enabled ? std::clamp(act.muscleScale, 0.0f, 1.0f) : 0.0f;
        const Real passiveScale = 1.0f - 0.85f * activeScale;

        auto eval1D = [&](const Vec3& axisWorld, Real angleError, Real kp, Real kd, Real maxTau) noexcept -> Vec3 {
            if (kp <= kEpsilon && kd <= kEpsilon) {
                return Vec3::zero();
            }
            const Real denom = kd + safeDt * kp;
            if (denom <= kEpsilon) {
                return Vec3::zero();
            }
            const Real gamma = 1.0f / (safeDt * denom);
            const Real velTarget = (kp / denom) * angleError;
            const Real kAxis = dot(axisWorld, K * axisWorld);
            const Real omegaAxis = dot(axisWorld, relOmega);
            const Real impulse = std::clamp((velTarget - omegaAxis) / (kAxis + gamma), -maxTau * safeDt, maxTau * safeDt);
            return axisWorld * (impulse / safeDt);
        };

        auto eval3D = [&](const Vec3& errWorld, Real kp, Real kd, Real maxTau) noexcept -> Vec3 {
            if (kp <= kEpsilon && kd <= kEpsilon) {
                return Vec3::zero();
            }
            const Real denom = kd + safeDt * kp;
            if (denom <= kEpsilon) {
                return Vec3::zero();
            }
            const Real gamma = 1.0f / (safeDt * denom);
            const Mat3 Ainv = (K + Mat3::diagonal({gamma, gamma, gamma})).inverse();
            const Vec3 impulse = (Ainv * (errWorld * (kp / denom) - relOmega)).clampedMagnitude(maxTau * safeDt);
            return impulse / safeDt;
        };

        Vec3 torque = Vec3::zero();
        if (jd.type == JointType::Hinge) {
            const Vec3 axisWorld = bp.transform.transformVector(jd.twistOrHingeAxis).normalized();
            const Real currentAngle = rig.getHingeAngle(jd.id);

            if (activeScale > kEpsilon) {
                const Real targetAngle = std::clamp(act.targetAngle, jd.limits.hingeMin, jd.limits.hingeMax);
                torque += eval1D(
                    axisWorld,
                    targetAngle - currentAngle,
                    act.stiffness * activeScale,
                    act.damping * activeScale,
                    act.maxTorque * activeScale);
            }
            if (act.passiveStiffness > kEpsilon || act.passiveDamping > kEpsilon) {
                const Real kpPass = act.passiveStiffness * passiveScale;
                const Real kdPass = act.passiveDamping + 0.08f * kpPass + 0.15f * passiveScale;
                torque += eval1D(axisWorld, -currentAngle, kpPass, kdPass, 0.35f * act.maxTorque);
            }
        } else {
            const Quat qRel = (bp.transform.rotation.conjugate() * bc.transform.rotation).normalized();

            if (activeScale > kEpsilon) {
                const Quat qTarget = clampSphericalRotation(jd, act.targetRotation);
                const Quat qErrLocal = (qTarget * qRel.conjugate()).normalized();
                const Vec3 errWorld = bp.transform.transformVector(qErrLocal.toRotationVector());
                torque += eval3D(
                    errWorld,
                    act.stiffness * activeScale,
                    act.damping * activeScale,
                    act.maxTorque * activeScale);
            }
            if (act.passiveStiffness > kEpsilon || act.passiveDamping > kEpsilon) {
                const Vec3 errNeutWorld = bp.transform.transformVector(qRel.conjugate().toRotationVector());
                const Real kpPass = act.passiveStiffness * passiveScale;
                const Real kdPass = act.passiveDamping + 0.08f * kpPass + 0.15f * passiveScale;
                torque += eval3D(errNeutWorld, kpPass, kdPass, 0.35f * act.maxTorque);
            }
        }

        wrenches[cIdx].torque += torque;
        wrenches[pIdx].torque -= torque;
    }

    return wrenches;
}

void JointSolver::integrateForces(
    HumanoidRig& rig,
    const Vec3& gravity,
    Real dt,
    std::uint32_t kinematicBodyMask) const noexcept {
    const Real linDamp = std::max(0.0f, 1.0f - config_.linearDrag * dt);
    const Real angDamp = std::max(0.0f, 1.0f - config_.angularDrag * dt);

    for (std::size_t i = 0; i < kBodyCount; ++i) {
        auto& body = rig.bodies[i];
        const auto& desc = rig.bodyDescs[i];
        body.updateWorldInertia(desc);

        if (isKinematic(kinematicBodyMask, i)) {
            body.forceAccum = Vec3::zero();
            body.torqueAccum = Vec3::zero();
            continue;
        }

        body.linearVelocity += (gravity + body.forceAccum * desc.massProps.invMass) * dt;
        body.angularVelocity += (body.invInertiaWorld * body.torqueAccum) * dt;

        body.linearVelocity *= linDamp;
        body.angularVelocity *= angDamp;

        body.forceAccum = Vec3::zero();
        body.torqueAccum = Vec3::zero();
    }
}

void JointSolver::solveSingleVelocityIteration(
    HumanoidRig& rig,
    Real dt,
    std::uint32_t kinematicBodyMask,
    JointIterCache& iterState,
    bool includeMotors,
    bool reverseOrder) const noexcept {
    const Real safeDt = std::max(dt, 1.0e-5f);
    const Real invDt = 1.0f / safeDt;

    for (std::size_t step = 0; step < kJointCount; ++step) {
        const std::size_t i = reverseOrder ? (kJointCount - 1u - step) : step;
        const auto& jd = rig.jointDescs[i];
        const auto& act = rig.actuators[i];
        const std::size_t pIdx = toIndex(jd.parentBody);
        const std::size_t cIdx = toIndex(jd.childBody);
        auto& bp = rig.bodies[pIdx];
        auto& bc = rig.bodies[cIdx];

        const Real invMp = effectiveInvMass(rig, pIdx, kinematicBodyMask);
        const Real invMc = effectiveInvMass(rig, cIdx, kinematicBodyMask);
        const Mat3 invIp = effectiveInvInertia(rig, pIdx, kinematicBodyMask);
        const Mat3 invIc = effectiveInvInertia(rig, cIdx, kinematicBodyMask);

        if (invMp + invMc <= kEpsilon) {
            continue;
        }

        // (a) 3-DOF Point-to-Point Anchor Constraint
        {
            const Vec3 rp = bp.transform.transformVector(jd.parentAnchor);
            const Vec3 rc = bc.transform.transformVector(jd.childAnchor);
            const Vec3 posErr = (bc.transform.position + rc) - (bp.transform.position + rp);

            const Vec3 vp = bp.linearVelocity + cross(bp.angularVelocity, rp);
            const Vec3 vc = bc.linearVelocity + cross(bc.angularVelocity, rc);
            const Vec3 relVel = vc - vp;

            const Mat3 skewP = Mat3::skewSymmetric(rp);
            const Mat3 skewC = Mat3::skewSymmetric(rc);
            const Real sumInvM = invMp + invMc;
            const Mat3 K = Mat3::diagonal({sumInvM, sumInvM, sumInvM})
                         - skewP * invIp * skewP
                         - skewC * invIc * skewC;

            const Vec3 bias = posErr * (config_.anchorBaumgarte * invDt);
            const Vec3 impulse = K.inverse() * (-(relVel + bias));

            bc.linearVelocity += impulse * invMc;
            bc.angularVelocity += invIc * cross(rc, impulse);
            bp.linearVelocity -= impulse * invMp;
            bp.angularVelocity -= invIp * cross(rp, impulse);
        }

        const Mat3 invISum = invIp + invIc;
        const Real activeScale = act.enabled ? std::clamp(act.muscleScale, 0.0f, 1.0f) : 0.0f;
        const Real passiveScale = 1.0f - 0.85f * activeScale;

        if (jd.type == JointType::Hinge) {
            const Vec3 aParent = bp.transform.transformVector(jd.twistOrHingeAxis).normalized();
            const Vec3 aChild = bc.transform.transformVector(jd.twistOrHingeAxis).normalized();
            const Vec3 alignErr = cross(aChild, aParent);

            const Vec3 orthoAxes[2]{
                bp.transform.transformVector(jd.swing1Axis).normalized(),
                bp.transform.transformVector(jd.swing2Axis).normalized()
            };

            for (const Vec3& axis : orthoAxes) {
                const Real kAxis = dot(axis, invISum * axis);
                if (kAxis <= kEpsilon) {
                    continue;
                }
                const Real relOmegaAxis = dot(axis, bc.angularVelocity - bp.angularVelocity);
                const Real targetVel = (config_.alignBaumgarte * invDt) * dot(axis, alignErr);
                const Real lambda = (targetVel - relOmegaAxis) / kAxis;
                const Vec3 imp = axis * lambda;
                bc.angularVelocity += invIc * imp;
                bp.angularVelocity -= invIp * imp;
            }

            const Real angle = rig.getHingeAngle(jd.id);
            if (includeMotors) {
                if (activeScale > kEpsilon) {
                    const Real targetAngle = std::clamp(act.targetAngle, jd.limits.hingeMin, jd.limits.hingeMax);
                    iterateSoftMotor1D(
                        aParent,
                        targetAngle - angle,
                        act.stiffness * activeScale,
                        act.damping * activeScale,
                        act.maxTorque * activeScale * safeDt,
                        safeDt,
                        invIp,
                        invIc,
                        bp.angularVelocity,
                        bc.angularVelocity,
                        iterState[i].accumHingeMotor);
                }
                if (act.passiveStiffness > kEpsilon || act.passiveDamping > kEpsilon) {
                    const Real kpPass = act.passiveStiffness * passiveScale;
                    const Real kdPass = act.passiveDamping + 0.08f * kpPass + 0.15f * passiveScale;
                    iterateSoftMotor1D(
                        aParent,
                        -angle,
                        kpPass,
                        kdPass,
                        0.35f * act.maxTorque * safeDt,
                        safeDt,
                        invIp,
                        invIc,
                        bp.angularVelocity,
                        bc.angularVelocity,
                        iterState[i].accumHingePassive);
                }
            }

            const Real kHinge = dot(aParent, invISum * aParent);
            if (kHinge > kEpsilon) {
                const Real omegaAxis = dot(aParent, bc.angularVelocity - bp.angularVelocity);
                if (angle < jd.limits.hingeMin) {
                    const Real pen = std::max(0.0f, (jd.limits.hingeMin - angle) - config_.angularSlop);
                    const Real targetVel = (config_.limitBaumgarte * invDt) * pen;
                    const Real delta = (targetVel - omegaAxis) / kHinge;
                    const Real oldAccum = iterState[i].accumHingeLimit;
                    iterState[i].accumHingeLimit = std::max(0.0f, oldAccum + delta);
                    const Real applied = iterState[i].accumHingeLimit - oldAccum;
                    const Vec3 imp = aParent * applied;
                    bc.angularVelocity += invIc * imp;
                    bp.angularVelocity -= invIp * imp;
                } else if (angle > jd.limits.hingeMax) {
                    const Real pen = std::max(0.0f, (angle - jd.limits.hingeMax) - config_.angularSlop);
                    const Real targetVel = -(config_.limitBaumgarte * invDt) * pen;
                    const Real delta = (targetVel - omegaAxis) / kHinge;
                    const Real oldAccum = iterState[i].accumHingeLimit;
                    iterState[i].accumHingeLimit = std::min(0.0f, oldAccum + delta);
                    const Real applied = iterState[i].accumHingeLimit - oldAccum;
                    const Vec3 imp = aParent * applied;
                    bc.angularVelocity += invIc * imp;
                    bp.angularVelocity -= invIp * imp;
                }
            }
        } else {
            const Quat qRel = (bp.transform.rotation.conjugate() * bc.transform.rotation).normalized();

            if (includeMotors) {
                if (activeScale > kEpsilon) {
                    const Quat qTarget = clampSphericalRotation(jd, act.targetRotation);
                    const Quat qErrLocal = (qTarget * qRel.conjugate()).normalized();
                    const Vec3 errWorld = bp.transform.transformVector(qErrLocal.toRotationVector());
                    iterateSoftMotor3D(
                        errWorld,
                        act.stiffness * activeScale,
                        act.damping * activeScale,
                        act.maxTorque * activeScale * safeDt,
                        safeDt,
                        invIp,
                        invIc,
                        bp.angularVelocity,
                        bc.angularVelocity,
                        iterState[i].accumSphericalMotor);
                }
                if (act.passiveStiffness > kEpsilon || act.passiveDamping > kEpsilon) {
                    const Vec3 errNeutWorld = bp.transform.transformVector(qRel.conjugate().toRotationVector());
                    const Real kpPass = act.passiveStiffness * passiveScale;
                    const Real kdPass = act.passiveDamping + 0.08f * kpPass + 0.15f * passiveScale;
                    iterateSoftMotor3D(
                        errNeutWorld,
                        kpPass,
                        kdPass,
                        0.35f * act.maxTorque * safeDt,
                        safeDt,
                        invIp,
                        invIc,
                        bp.angularVelocity,
                        bc.angularVelocity,
                        iterState[i].accumSphericalPassive);
                }
            }

            Quat swing, twist;
            qRel.decomposeSwingTwist(jd.twistOrHingeAxis, swing, twist);

            const Real twistAngle = dot(twist.toRotationVector(), jd.twistOrHingeAxis);
            const Vec3 twistAxisWorld = bp.transform.transformVector(jd.twistOrHingeAxis).normalized();
            const Real kTwist = dot(twistAxisWorld, invISum * twistAxisWorld);
            if (kTwist > kEpsilon) {
                const Real omegaTwist = dot(twistAxisWorld, bc.angularVelocity - bp.angularVelocity);
                if (twistAngle < jd.limits.twistMin) {
                    const Real pen = std::max(0.0f, (jd.limits.twistMin - twistAngle) - config_.angularSlop);
                    const Real targetVel = (config_.limitBaumgarte * invDt) * pen;
                    const Real delta = (targetVel - omegaTwist) / kTwist;
                    const Real oldAccum = iterState[i].accumTwistLimit;
                    iterState[i].accumTwistLimit = std::max(0.0f, oldAccum + delta);
                    const Real applied = iterState[i].accumTwistLimit - oldAccum;
                    const Vec3 imp = twistAxisWorld * applied;
                    bc.angularVelocity += invIc * imp;
                    bp.angularVelocity -= invIp * imp;
                } else if (twistAngle > jd.limits.twistMax) {
                    const Real pen = std::max(0.0f, (twistAngle - jd.limits.twistMax) - config_.angularSlop);
                    const Real targetVel = -(config_.limitBaumgarte * invDt) * pen;
                    const Real delta = (targetVel - omegaTwist) / kTwist;
                    const Real oldAccum = iterState[i].accumTwistLimit;
                    iterState[i].accumTwistLimit = std::min(0.0f, oldAccum + delta);
                    const Real applied = iterState[i].accumTwistLimit - oldAccum;
                    const Vec3 imp = twistAxisWorld * applied;
                    bc.angularVelocity += invIc * imp;
                    bp.angularVelocity -= invIp * imp;
                }
            }

            const Vec3 swingVec = swing.toRotationVector();
            const Real s1 = dot(swingVec, jd.swing1Axis);
            const Real s2 = dot(swingVec, jd.swing2Axis);
            const Real lim1 = std::max(jd.limits.swing1Limit, 1.0e-3f);
            const Real lim2 = std::max(jd.limits.swing2Limit, 1.0e-3f);
            const Real u1 = s1 / lim1;
            const Real u2 = s2 / lim2;
            const Real norm = std::sqrt(u1 * u1 + u2 * u2);

            if (norm > 1.0f) {
                const Vec3 outwardLocal = (jd.swing1Axis * (s1 / (lim1 * lim1))
                                         + jd.swing2Axis * (s2 / (lim2 * lim2))).normalized();
                const Vec3 outwardWorld = bp.transform.transformVector(outwardLocal).normalized();
                const Real kSwing = dot(outwardWorld, invISum * outwardWorld);
                if (kSwing > kEpsilon) {
                    const Real swingMag = swingVec.length();
                    const Real excess = std::max(0.0f, swingMag * (1.0f - 1.0f / norm) - config_.angularSlop);
                    const Real omegaSwing = dot(outwardWorld, bc.angularVelocity - bp.angularVelocity);
                    const Real targetVel = -(config_.limitBaumgarte * invDt) * excess;
                    const Real delta = (targetVel - omegaSwing) / kSwing;
                    const Real oldAccum = iterState[i].accumSwingLimit;
                    iterState[i].accumSwingLimit = std::min(0.0f, oldAccum + delta);
                    const Real applied = iterState[i].accumSwingLimit - oldAccum;
                    const Vec3 imp = outwardWorld * applied;
                    bc.angularVelocity += invIc * imp;
                    bp.angularVelocity -= invIp * imp;
                }
            }
        }
    }
}

void JointSolver::clampVelocities(
    HumanoidRig& rig,
    std::uint32_t kinematicBodyMask) const noexcept {
    for (std::size_t i = 0; i < kBodyCount; ++i) {
        if (isKinematic(kinematicBodyMask, i)) {
            continue;
        }
        rig.bodies[i].linearVelocity = rig.bodies[i].linearVelocity.clampedMagnitude(config_.maxLinearSpeed);
        rig.bodies[i].angularVelocity = rig.bodies[i].angularVelocity.clampedMagnitude(config_.maxAngularSpeed);
    }
}

void JointSolver::solveJointVelocityConstraints(
    HumanoidRig& rig,
    Real dt,
    std::uint32_t kinematicBodyMask) const noexcept {
    solveConstraintsInternal(rig, dt, kinematicBodyMask, config_.velocityIterations, true);
}

void JointSolver::solveAnchorsAndLimits(
    HumanoidRig& rig,
    Real dt,
    std::uint32_t kinematicBodyMask,
    int iterations) const noexcept {
    solveConstraintsInternal(rig, dt, kinematicBodyMask, std::max(1, iterations), false);
}

void JointSolver::solveConstraintsInternal(
    HumanoidRig& rig,
    Real dt,
    std::uint32_t kinematicBodyMask,
    int iterations,
    bool includeMotors) const noexcept {
    JointIterCache iterState{};
    for (int iter = 0; iter < iterations; ++iter) {
        solveSingleVelocityIteration(rig, dt, kinematicBodyMask, iterState, includeMotors, (iter & 1) != 0);
    }
    clampVelocities(rig, kinematicBodyMask);
}

void JointSolver::integratePositions(
    HumanoidRig& rig,
    Real dt,
    std::uint32_t kinematicBodyMask) const noexcept {
    for (std::size_t i = 0; i < kBodyCount; ++i) {
        auto& body = rig.bodies[i];
        if (!isKinematic(kinematicBodyMask, i)) {
            body.transform.position += body.linearVelocity * dt;
            body.transform.rotation = Quat::integrateAngularVelocity(
                body.transform.rotation, body.angularVelocity, dt);
        }
        body.updateWorldInertia(rig.bodyDescs[i]);
    }

    for (int iter = 0; iter < config_.positionIterations; ++iter) {
        for (std::size_t i = 0; i < kJointCount; ++i) {
            const auto& jd = rig.jointDescs[i];
            const std::size_t pIdx = toIndex(jd.parentBody);
            const std::size_t cIdx = toIndex(jd.childBody);
            auto& bp = rig.bodies[pIdx];
            auto& bc = rig.bodies[cIdx];

            const Real invMp = effectiveInvMass(rig, pIdx, kinematicBodyMask);
            const Real invMc = effectiveInvMass(rig, cIdx, kinematicBodyMask);
            const Real sumInvM = invMp + invMc;
            if (sumInvM <= kEpsilon) {
                continue;
            }

            const Vec3 wp = bp.transform.transformPoint(jd.parentAnchor);
            const Vec3 wc = bc.transform.transformPoint(jd.childAnchor);
            const Vec3 err = wc - wp;
            if (err.lengthSq() <= 1.0e-10f) {
                continue;
            }

            const Vec3 corr = err * (0.5f / sumInvM);
            bp.transform.position += corr * invMp;
            bc.transform.position -= corr * invMc;
        }
    }

    for (std::size_t i = 0; i < kBodyCount; ++i) {
        rig.bodies[i].updateWorldInertia(rig.bodyDescs[i]);
    }
}

void JointSolver::stepFreeSpace(
    HumanoidRig& rig,
    const Vec3& gravity,
    Real dt,
    std::uint32_t kinematicBodyMask) const noexcept {
    integrateForces(rig, gravity, dt, kinematicBodyMask);
    solveJointVelocityConstraints(rig, dt, kinematicBodyMask);
    integratePositions(rig, dt, kinematicBodyMask);
}

}  // namespace kinesis
