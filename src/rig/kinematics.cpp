#include "kinesis/rig/rig_types.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace kinesis {

WholeBodyKinematics computeWholeBodyKinematics(
    const HumanoidRig& rig,
    Real gravityMagnitude) noexcept {
    WholeBodyKinematics kin{};

    Real totalMass = 0.0f;
    Vec3 weightedPos = Vec3::zero();
    Vec3 totalMom = Vec3::zero();

    for (std::size_t i = 0; i < kBodyCount; ++i) {
        const Real m = rig.bodyDescs[i].mass;
        totalMass += m;
        weightedPos += rig.bodies[i].transform.position * m;
        totalMom += rig.bodies[i].linearVelocity * m;
    }

    const Real invTotalMass = (totalMass > kEpsilon) ? (1.0f / totalMass) : 0.0f;
    kin.comPosition = weightedPos * invTotalMass;
    kin.linearMomentum = totalMom;
    kin.comVelocity = totalMom * invTotalMass;

    // Whole-body angular momentum about COM: sum_i (r_i x (m_i v_i) + I_world_i * omega_i).
    Vec3 totalAngMom = Vec3::zero();
    for (std::size_t i = 0; i < kBodyCount; ++i) {
        const auto& desc = rig.bodyDescs[i];
        const auto& st = rig.bodies[i];
        const Vec3 r = st.transform.position - kin.comPosition;
        const Vec3 relV = st.linearVelocity - kin.comVelocity;
        const Mat3 rot = Mat3::fromQuat(st.transform.rotation);
        const Mat3 inertiaWorld = rot * desc.massProps.inertiaLocal * rot.transposed();
        totalAngMom += cross(r, relV * desc.mass) + inertiaWorld * st.angularVelocity;
    }
    kin.angularMomentumAboutCom = totalAngMom;

    // Support region spanned by grounded feet (or both feet as nominal stance fallback).
    const std::array<BodyId, 2> footIds{BodyId::LeftFoot, BodyId::RightFoot};
    bool anyGrounded = false;
    for (BodyId fid : footIds) {
        if (rig.bodies[toIndex(fid)].inContact) {
            anyGrounded = true;
        }
    }
    kin.hasFootSupport = anyGrounded;

    Real minX = std::numeric_limits<Real>::max();
    Real maxX = std::numeric_limits<Real>::lowest();
    Real minZ = std::numeric_limits<Real>::max();
    Real maxZ = std::numeric_limits<Real>::lowest();
    Real avgY = 0.0f;
    int footCount = 0;

    for (BodyId fid : footIds) {
        const auto& st = rig.bodies[toIndex(fid)];
        const auto& desc = rig.bodyDescs[toIndex(fid)];
        if (anyGrounded && !st.inContact) {
            continue;
        }
        const CapsuleSegment cap = st.worldCapsule(desc);
        const Aabb box = cap.computeAabb();
        minX = std::min(minX, box.min.x);
        maxX = std::max(maxX, box.max.x);
        minZ = std::min(minZ, box.min.z);
        maxZ = std::max(maxZ, box.max.z);
        avgY += box.min.y;
        ++footCount;
    }

    if (footCount > 0) {
        kin.supportMinX = minX;
        kin.supportMaxX = maxX;
        kin.supportMinZ = minZ;
        kin.supportMaxZ = maxZ;
        kin.supportCenter = {0.5f * (minX + maxX), avgY / static_cast<Real>(footCount), 0.5f * (minZ + maxZ)};

        const Real marginX = std::min(kin.comPosition.x - minX, maxX - kin.comPosition.x);
        const Real marginZ = std::min(kin.comPosition.z - minZ, maxZ - kin.comPosition.z);
        kin.stabilityMargin = std::min(marginX, marginZ);
    }

    // Extrapolated COM (capture point) using inverted-pendulum natural frequency omega0 = sqrt(g / h).
    const Real comHeight = std::max(kin.comPosition.y - kin.supportCenter.y, 0.15f);
    const Real invOmega0 = std::sqrt(comHeight / std::max(gravityMagnitude, 0.1f));
    kin.capturePoint = {
        kin.comPosition.x + kin.comVelocity.x * invOmega0,
        kin.supportCenter.y,
        kin.comPosition.z + kin.comVelocity.z * invOmega0
    };

    // Uprightness based on upper torso + pelvis alignment with world +Y.
    const Vec3 pelvisUp = rig.bodies[toIndex(BodyId::Pelvis)].transform.transformVector(Vec3::unitY());
    const Vec3 chestUp = rig.bodies[toIndex(BodyId::Spine3)].transform.transformVector(Vec3::unitY());
    kin.uprightness = 0.5f * (dot(pelvisUp, Vec3::unitY()) + dot(chestUp, Vec3::unitY()));

    return kin;
}

}  // namespace kinesis
