#include "kinesis/physics/contact_solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace kinesis {

namespace {

inline bool isKinematic(std::uint32_t mask, std::size_t bodyIdx) noexcept {
    return (mask & (1u << bodyIdx)) != 0u;
}

void buildTangentBasis(const Vec3& normal, Vec3& outT1, Vec3& outT2) noexcept {
    const Vec3 ref = (std::abs(normal.y) < 0.9f) ? Vec3::unitY() : Vec3::unitX();
    outT1 = cross(normal, ref).normalized();
    outT2 = cross(normal, outT1).normalized();
}

struct PreparedContact {
    std::size_t bodyIdx{0};
    std::size_t other{kBodyCount};
    Vec3 otherR{};
    bool movableA{}, movableB{};
    Vec3 r{Vec3::zero()};

    Vec3 relativeVelocity(const HumanoidRig& rig) const noexcept {
        const auto& a = rig.bodies[bodyIdx];
        Vec3 v = a.linearVelocity + cross(a.angularVelocity, r);
        if (other != kBodyCount) {
            const auto& b = rig.bodies[other];
            v -= b.linearVelocity + cross(b.angularVelocity, otherR);
        }
        return v;
    }

    void apply(HumanoidRig& rig, const Vec3& impulse) const noexcept {
        if (movableA) {
            auto& a = rig.bodies[bodyIdx];
            a.linearVelocity += impulse * rig.bodyDescs[bodyIdx].massProps.invMass;
            a.angularVelocity += a.invInertiaWorld * cross(r, impulse);
        }
        if (movableB) {
            auto& b = rig.bodies[other];
            b.linearVelocity -= impulse * rig.bodyDescs[other].massProps.invMass;
            b.angularVelocity -= b.invInertiaWorld * cross(otherR, impulse);
        }
    }
    Vec3 n{Vec3::unitY()};
    Vec3 t1{Vec3::unitX()};
    Vec3 t2{Vec3::unitZ()};
    Real kNormal{0.0f};
    Real kT1{0.0f};
    Real kT2{0.0f};
    Real targetVn{0.0f};
    Real friction{0.7f};
    Real accumN{0.0f};
    Real accumT1{0.0f};
    Real accumT2{0.0f};
};

void prepareContacts(
    const HumanoidRig& rig,
    const std::vector<ContactPoint>& contacts,
    std::uint32_t kinematicBodyMask,
    Real dt,
    const ContactSolverConfig& cfg,
    std::vector<PreparedContact>& outPrepared) {
    outPrepared.clear();
    if (contacts.empty()) {
        return;
    }

    const Real safeDt = std::max(dt, 1.0e-5f);
    const Real invDt = 1.0f / safeDt;
    outPrepared.reserve(contacts.size());

    for (const auto& cp : contacts) {
        const std::size_t idx = toIndex(cp.body);
        PreparedContact pc{};
        pc.bodyIdx = idx;
        pc.other = toIndex(cp.other);
        pc.movableA = !isKinematic(kinematicBodyMask, idx);
        pc.movableB = pc.other != kBodyCount && !isKinematic(kinematicBodyMask, pc.other);
        if (!pc.movableA && !pc.movableB) continue;
        pc.r = cp.position - rig.bodies[idx].transform.position;
        if (pc.other != kBodyCount)
            pc.otherR = cp.position - rig.bodies[pc.other].transform.position;
        pc.n = cp.normal.normalized(Vec3::unitY());
        buildTangentBasis(pc.n, pc.t1, pc.t2);

        auto addMass = [&](std::size_t index, const Vec3& r) {
            const auto& invI = rig.bodies[index].invInertiaWorld;
            auto mass = [&](const Vec3& axis) {
                const Vec3 rx = cross(r, axis);
                return rig.bodyDescs[index].massProps.invMass + dot(rx, invI * rx);
            };
            pc.kNormal += mass(pc.n);
            pc.kT1 += mass(pc.t1);
            pc.kT2 += mass(pc.t2);
        };
        if (pc.movableA) addMass(idx, pc.r);
        if (pc.movableB) addMass(pc.other, pc.otherR);
        if (pc.kNormal <= kEpsilon) {
            continue;
        }

        const Vec3 vContact0 = pc.relativeVelocity(rig);
        const Real vn0 = dot(vContact0, pc.n);
        const Real bounce = (vn0 < -cfg.restitutionThreshold) ? (-cp.restitution * vn0) : 0.0f;
        const Real penBias = (cfg.baumgarte * invDt) * std::max(0.0f, cp.penetration - cfg.penetrationSlop);
        pc.targetVn = cp.other == BodyId::Count ? std::max(bounce, penBias) : std::min(penBias, 1.5f);
        pc.friction = std::max(0.0f, cp.friction);
        outPrepared.push_back(pc);
    }
}

void solvePreparedContactsIteration(
    HumanoidRig& rig,
    std::vector<PreparedContact>& prepared) noexcept {
    for (auto& pc : prepared) {
        // Normal impulse
        {
            const Vec3 vContact = pc.relativeVelocity(rig);
            const Real vn = dot(vContact, pc.n);
            const Real deltaN = (pc.targetVn - vn) / pc.kNormal;
            const Real oldN = pc.accumN;
            pc.accumN = std::max(0.0f, oldN + deltaN);
            const Vec3 impN = pc.n * (pc.accumN - oldN);

            pc.apply(rig, impN);
        }

        // Coupled 2D Coulomb friction cone
        const Real maxFriction = pc.friction * pc.accumN;
        if (maxFriction > kEpsilon && pc.kT1 > kEpsilon && pc.kT2 > kEpsilon) {
            const Vec3 vContact = pc.relativeVelocity(rig);
            const Real vt1 = dot(vContact, pc.t1);
            const Real vt2 = dot(vContact, pc.t2);

            Real newT1 = pc.accumT1 - vt1 / pc.kT1;
            Real newT2 = pc.accumT2 - vt2 / pc.kT2;

            const Real magSq = newT1 * newT1 + newT2 * newT2;
            if (magSq > maxFriction * maxFriction) {
                const Real scale = maxFriction / std::sqrt(magSq);
                newT1 *= scale;
                newT2 *= scale;
            }

            const Vec3 impT = pc.t1 * (newT1 - pc.accumT1) + pc.t2 * (newT2 - pc.accumT2);
            pc.accumT1 = newT1;
            pc.accumT2 = newT2;

            pc.apply(rig, impT);
        }
    }
}

}  // namespace

void ContactSolver::updateBodyContactFlags(
    HumanoidRig& rig,
    const std::vector<ContactPoint>& contacts) noexcept {
    std::array<Real, kBodyCount> maxDepth{};
    for (auto& body : rig.bodies) {
        body.inContact = false;
        body.contactNormal = Vec3::zero();
        body.contactPoint = Vec3::zero();
    }

    for (const auto& cp : contacts) {
        const std::size_t idx = toIndex(cp.body);
        if (cp.other != BodyId::Count) continue;  // Only world contacts provide support.
        if (!rig.bodies[idx].inContact || cp.penetration > maxDepth[idx]) {
            rig.bodies[idx].inContact = true;
            rig.bodies[idx].contactNormal = cp.normal;
            rig.bodies[idx].contactPoint = cp.position;
            maxDepth[idx] = cp.penetration;
        }
    }
}

void ContactSolver::solveContactVelocities(
    HumanoidRig& rig,
    const std::vector<ContactPoint>& contacts,
    Real dt,
    std::uint32_t kinematicBodyMask) const noexcept {
    std::vector<PreparedContact> prepared;
    prepareContacts(rig, contacts, kinematicBodyMask, dt, config_, prepared);
    if (prepared.empty()) {
        return;
    }

    for (int iter = 0; iter < config_.velocityIterations; ++iter) {
        solvePreparedContactsIteration(rig, prepared);
    }
}

void ContactSolver::correctPenetrations(
    HumanoidRig& rig,
    const std::vector<ContactPoint>& contacts,
    std::uint32_t kinematicBodyMask) const noexcept {
    if (contacts.empty()) {
        return;
    }

    std::array<Vec3, kBodyCount> bodyCorr{};
    std::array<Real, kBodyCount> maxPen{};

    for (const auto& cp : contacts) {
        const std::size_t idx = toIndex(cp.body);
        if (cp.other != BodyId::Count) {
            const auto j = toIndex(cp.other);
            const Real a = isKinematic(kinematicBodyMask, idx) ? 0 : rig.bodyDescs[idx].massProps.invMass;
            const Real b = isKinematic(kinematicBodyMask, j) ? 0 : rig.bodyDescs[j].massProps.invMass;
            if (a + b <= kEpsilon) continue;
            const Real depth = std::max(0.0f, cp.penetration - config_.penetrationSlop);
            const Vec3 correction = cp.normal * (std::min(depth * config_.positionCorrectionFactor,
                                                           config_.maxPositionCorrection) / (a + b));
            rig.bodies[idx].transform.position += correction * a;
            rig.bodies[j].transform.position -= correction * b;
            continue;
        }
        if (isKinematic(kinematicBodyMask, idx)) {
            continue;
        }
        const Real excess = cp.penetration - config_.penetrationSlop;
        if (excess > maxPen[idx]) {
            maxPen[idx] = excess;
            const Real step = std::min(excess * config_.positionCorrectionFactor, config_.maxPositionCorrection);
            bodyCorr[idx] = cp.normal * step;
        }
    }

    for (std::size_t i = 0; i < kBodyCount; ++i) {
        if (maxPen[i] > 0.0f) {
            rig.bodies[i].transform.position += bodyCorr[i];
        }
    }
}

void ContactSolver::stepWorld(
    HumanoidRig& rig,
    const CollisionWorld& world,
    const JointSolver& jointSolver,
    const Vec3& gravity,
    Real dt,
    std::vector<ContactPoint>& outContacts,
    std::uint32_t kinematicBodyMask) const {
    jointSolver.integrateForces(rig, gravity, dt, kinematicBodyMask);

    world.generateRigContacts(rig, outContacts);
    updateBodyContactFlags(rig, outContacts);

    if (!outContacts.empty()) {
        std::vector<PreparedContact> prepared;
        prepareContacts(rig, outContacts, kinematicBodyMask, dt, config_, prepared);

        if (!prepared.empty()) {
            // Couple contacts and joints inside one Symmetric Gauss-Seidel loop so
            // ankle/leg motor torques react directly against the grounded foot contact.
            JointIterCache jointState{};
            const int coupledIters = std::max(
                config_.coupledVelocityIterations,
                jointSolver.config().velocityIterations);

            for (int iter = 0; iter < coupledIters; ++iter) {
                solvePreparedContactsIteration(rig, prepared);
                jointSolver.solveSingleVelocityIteration(
                    rig, dt, kinematicBodyMask, jointState, true, (iter & 1) != 0);
            }

            // Final contact non-penetration polish
            solvePreparedContactsIteration(rig, prepared);
            solvePreparedContactsIteration(rig, prepared);
            jointSolver.clampVelocities(rig, kinematicBodyMask);
        } else {
            jointSolver.solveJointVelocityConstraints(rig, dt, kinematicBodyMask);
        }
    } else {
        jointSolver.solveJointVelocityConstraints(rig, dt, kinematicBodyMask);
    }

    jointSolver.integratePositions(rig, dt, kinematicBodyMask);

    if (!outContacts.empty()) {
        correctPenetrations(rig, outContacts, kinematicBodyMask);
    }
}

}  // namespace kinesis
