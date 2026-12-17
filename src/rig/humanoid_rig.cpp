#include "kinesis/rig/rig_types.hpp"

#include <algorithm>
#include <cmath>

namespace kinesis {

CapsuleMassProperties computeCapsuleMassProperties(
    Real mass,
    const Vec3& localA,
    const Vec3& localB,
    Real radius) noexcept {
    CapsuleMassProperties props{};
    const Real safeMass = std::max(mass, 1.0e-4f);
    const Real r = std::max(radius, 1.0e-4f);
    const Vec3 diff = localB - localA;
    const Real cylLen = diff.length();

    const Real volCyl = kPi * r * r * cylLen;
    const Real volSph = (4.0f / 3.0f) * kPi * r * r * r;
    const Real volTotal = std::max(volCyl + volSph, kEpsilon);

    const Real mCyl = safeMass * (volCyl / volTotal);
    const Real mSph = safeMass * (volSph / volTotal);

    const Real iParallel = 0.5f * mCyl * r * r + 0.4f * mSph * r * r;
    const Real iPerp =
        mCyl * ((1.0f / 12.0f) * cylLen * cylLen + 0.25f * r * r) +
        mSph * (0.4f * r * r + 0.25f * cylLen * cylLen + 0.375f * cylLen * r);

    const Vec3 axis = (cylLen > kEpsilon) ? (diff / cylLen) : Vec3::unitY();

    // I = iPerp * I_3 + (iParallel - iPerp) * (axis * axis^T)
    auto buildAxisTensor = [&](Real par, Real perp) noexcept {
        const Real delta = par - perp;
        const Vec3 c0{perp + delta * axis.x * axis.x, delta * axis.y * axis.x, delta * axis.z * axis.x};
        const Vec3 c1{delta * axis.x * axis.y, perp + delta * axis.y * axis.y, delta * axis.z * axis.y};
        const Vec3 c2{delta * axis.x * axis.z, delta * axis.y * axis.z, perp + delta * axis.z * axis.z};
        return Mat3{c0, c1, c2};
    };

    props.mass = safeMass;
    props.invMass = 1.0f / safeMass;
    props.inertiaLocal = buildAxisTensor(iParallel, iPerp);
    props.invInertiaLocal = buildAxisTensor(
        1.0f / std::max(iParallel, 1.0e-6f),
        1.0f / std::max(iPerp, 1.0e-6f));
    return props;
}

void JointActuator::setTargetSwingTwist(
    const JointDesc& desc,
    Real swing1Rad,
    Real swing2Rad,
    Real twistRad) noexcept {
    const Quat qS1 = Quat::fromAxisAngle(desc.swing1Axis, swing1Rad);
    const Quat qS2 = Quat::fromAxisAngle(desc.swing2Axis, swing2Rad);
    const Quat qT = Quat::fromAxisAngle(desc.twistOrHingeAxis, twistRad);
    targetRotation = (qS1 * qS2 * qT).normalized();
}

Quat clampSphericalRotation(const JointDesc& desc, const Quat& relativeRot, bool* outClamped) noexcept {
    bool clamped = false;
    Quat swing, twist;
    relativeRot.normalized().decomposeSwingTwist(desc.twistOrHingeAxis, swing, twist);

    // Clamp twist angle around twistOrHingeAxis.
    const Vec3 twistVec = twist.toRotationVector();
    const Real twistAngle = dot(twistVec, desc.twistOrHingeAxis);
    const Real clampedTwistAngle = std::clamp(twistAngle, desc.limits.twistMin, desc.limits.twistMax);
    if (std::abs(clampedTwistAngle - twistAngle) > 1.0e-5f) {
        clamped = true;
    }
    const Quat clampedTwist = Quat::fromAxisAngle(desc.twistOrHingeAxis, clampedTwistAngle);

    // Clamp swing rotation vector against elliptical cone (swing1Limit, swing2Limit).
    const Vec3 swingVec = swing.toRotationVector();
    const Real s1 = dot(swingVec, desc.swing1Axis);
    const Real s2 = dot(swingVec, desc.swing2Axis);

    const Real lim1 = std::max(desc.limits.swing1Limit, 1.0e-4f);
    const Real lim2 = std::max(desc.limits.swing2Limit, 1.0e-4f);
    const Real u1 = s1 / lim1;
    const Real u2 = s2 / lim2;
    const Real ellipseNormSq = u1 * u1 + u2 * u2;

    Quat clampedSwing = swing;
    if (ellipseNormSq > 1.0f) {
        clamped = true;
        const Real invNorm = 1.0f / std::sqrt(ellipseNormSq);
        const Vec3 projected = desc.swing1Axis * (s1 * invNorm) + desc.swing2Axis * (s2 * invNorm);
        const Real angle = projected.length();
        clampedSwing = (angle > kEpsilon)
            ? Quat::fromAxisAngle(projected / angle, angle)
            : Quat::identity();
    }

    if (outClamped != nullptr) {
        *outClamped = clamped;
    }
    return (clampedSwing * clampedTwist).normalized();
}

namespace {

BodyDesc makeBody(
    BodyId id,
    std::int8_t parentIdx,
    const char* name,
    BodyGroup group,
    const Vec3& worldCenter,
    const Vec3& localA,
    const Vec3& localB,
    Real radius,
    Real mass) noexcept {
    BodyDesc d{};
    d.id = id;
    d.parentIndex = parentIdx;
    d.name = name;
    d.group = group;
    d.capsuleLocalA = localA;
    d.capsuleLocalB = localB;
    d.radius = radius;
    d.mass = mass;
    d.refWorldTransform = Transform{worldCenter, Quat::identity()};
    d.massProps = computeCapsuleMassProperties(mass, localA, localB, radius);
    return d;
}

JointDesc makeSphericalJoint(
    JointId id,
    const char* name,
    const std::array<BodyDesc, kBodyCount>& bodies,
    BodyId parent,
    BodyId child,
    const Vec3& worldAnchor,
    const Vec3& twistAxis,
    const Vec3& swing1Axis,
    Real swing1Deg,
    Real swing2Deg,
    Real twistMinDeg,
    Real twistMaxDeg,
    Real stiffness,
    Real damping,
    Real passiveStiffness,
    Real maxTorque) noexcept {
    JointDesc j{};
    j.id = id;
    j.name = name;
    j.parentBody = parent;
    j.childBody = child;
    j.type = JointType::Spherical;
    j.parentAnchor = worldAnchor - bodies[toIndex(parent)].refWorldTransform.position;
    j.childAnchor = worldAnchor - bodies[toIndex(child)].refWorldTransform.position;

    j.twistOrHingeAxis = twistAxis.normalized(Vec3::unitY());
    Vec3 s1 = swing1Axis - j.twistOrHingeAxis * dot(swing1Axis, j.twistOrHingeAxis);
    j.swing1Axis = s1.normalized(Vec3::unitX());
    j.swing2Axis = cross(j.twistOrHingeAxis, j.swing1Axis).normalized();

    j.limits.swing1Limit = degToRad(swing1Deg);
    j.limits.swing2Limit = degToRad(swing2Deg);
    j.limits.twistMin = degToRad(twistMinDeg);
    j.limits.twistMax = degToRad(twistMaxDeg);

    j.defaultStiffness = stiffness;
    j.defaultDamping = damping;
    j.defaultPassiveStiffness = passiveStiffness;
    j.maxTorque = maxTorque;
    return j;
}

JointDesc makeHingeJoint(
    JointId id,
    const char* name,
    const std::array<BodyDesc, kBodyCount>& bodies,
    BodyId parent,
    BodyId child,
    const Vec3& worldAnchor,
    const Vec3& hingeAxis,
    Real minDeg,
    Real maxDeg,
    Real stiffness,
    Real damping,
    Real passiveStiffness,
    Real maxTorque) noexcept {
    JointDesc j{};
    j.id = id;
    j.name = name;
    j.parentBody = parent;
    j.childBody = child;
    j.type = JointType::Hinge;
    j.parentAnchor = worldAnchor - bodies[toIndex(parent)].refWorldTransform.position;
    j.childAnchor = worldAnchor - bodies[toIndex(child)].refWorldTransform.position;

    j.twistOrHingeAxis = hingeAxis.normalized(Vec3::unitX());
    const Vec3 ref = (std::abs(dot(j.twistOrHingeAxis, Vec3::unitY())) < 0.9f)
        ? Vec3::unitY()
        : Vec3::unitZ();
    j.swing1Axis = cross(j.twistOrHingeAxis, ref).normalized();
    j.swing2Axis = cross(j.twistOrHingeAxis, j.swing1Axis).normalized();

    j.limits.hingeMin = degToRad(minDeg);
    j.limits.hingeMax = degToRad(maxDeg);

    j.defaultStiffness = stiffness;
    j.defaultDamping = damping;
    j.defaultPassiveStiffness = passiveStiffness;
    j.maxTorque = maxTorque;
    return j;
}

}  // namespace

HumanoidRig HumanoidRig::createDefaultHumanoid(const Vec3& worldOrigin) noexcept {
    HumanoidRig rig{};
    auto& b = rig.bodyDescs;

    auto idx = [](BodyId id) -> std::int8_t { return static_cast<std::int8_t>(id); };

    // Pelvis root
    b[toIndex(BodyId::Pelvis)] = makeBody(
        BodyId::Pelvis, kInvalidBodyIndex, "Pelvis", BodyGroup::Pelvis,
        {0.0f, 0.98f, 0.0f}, {-0.09f, 0.0f, 0.0f}, {0.09f, 0.0f, 0.0f}, 0.095f, 11.0f);

    // Left Leg
    b[toIndex(BodyId::LeftThigh)] = makeBody(
        BodyId::LeftThigh, idx(BodyId::Pelvis), "LeftThigh", BodyGroup::LeftLeg,
        {-0.10f, 0.715f, 0.0f}, {0.0f, -0.14f, 0.0f}, {0.0f, 0.14f, 0.0f}, 0.075f, 7.5f);
    b[toIndex(BodyId::LeftShin)] = makeBody(
        BodyId::LeftShin, idx(BodyId::LeftThigh), "LeftShin", BodyGroup::LeftLeg,
        {-0.10f, 0.295f, 0.0f}, {0.0f, -0.15f, 0.0f}, {0.0f, 0.15f, 0.0f}, 0.055f, 3.4f);
    b[toIndex(BodyId::LeftFoot)] = makeBody(
        BodyId::LeftFoot, idx(BodyId::LeftShin), "LeftFoot", BodyGroup::LeftLeg,
        {-0.10f, 0.045f, 0.04f}, {0.0f, 0.0f, -0.10f}, {0.0f, 0.0f, 0.10f}, 0.045f, 1.1f);

    // Right Leg
    b[toIndex(BodyId::RightThigh)] = makeBody(
        BodyId::RightThigh, idx(BodyId::Pelvis), "RightThigh", BodyGroup::RightLeg,
        {0.10f, 0.715f, 0.0f}, {0.0f, -0.14f, 0.0f}, {0.0f, 0.14f, 0.0f}, 0.075f, 7.5f);
    b[toIndex(BodyId::RightShin)] = makeBody(
        BodyId::RightShin, idx(BodyId::RightThigh), "RightShin", BodyGroup::RightLeg,
        {0.10f, 0.295f, 0.0f}, {0.0f, -0.15f, 0.0f}, {0.0f, 0.15f, 0.0f}, 0.055f, 3.4f);
    b[toIndex(BodyId::RightFoot)] = makeBody(
        BodyId::RightFoot, idx(BodyId::RightShin), "RightFoot", BodyGroup::RightLeg,
        {0.10f, 0.045f, 0.04f}, {0.0f, 0.0f, -0.10f}, {0.0f, 0.0f, 0.10f}, 0.045f, 1.1f);

    // 4-Segment Spine
    b[toIndex(BodyId::Spine0)] = makeBody(
        BodyId::Spine0, idx(BodyId::Pelvis), "Spine0", BodyGroup::Spine,
        {0.0f, 1.105f, 0.0f}, {-0.05f, 0.0f, 0.0f}, {0.05f, 0.0f, 0.0f}, 0.100f, 5.5f);
    b[toIndex(BodyId::Spine1)] = makeBody(
        BodyId::Spine1, idx(BodyId::Spine0), "Spine1", BodyGroup::Spine,
        {0.0f, 1.215f, 0.0f}, {-0.06f, 0.0f, 0.0f}, {0.06f, 0.0f, 0.0f}, 0.105f, 6.0f);
    b[toIndex(BodyId::Spine2)] = makeBody(
        BodyId::Spine2, idx(BodyId::Spine1), "Spine2", BodyGroup::Spine,
        {0.0f, 1.325f, 0.0f}, {-0.07f, 0.0f, 0.0f}, {0.07f, 0.0f, 0.0f}, 0.110f, 6.5f);
    b[toIndex(BodyId::Spine3)] = makeBody(
        BodyId::Spine3, idx(BodyId::Spine2), "Spine3", BodyGroup::Spine,
        {0.0f, 1.435f, 0.0f}, {-0.08f, 0.0f, 0.0f}, {0.08f, 0.0f, 0.0f}, 0.110f, 7.0f);

    // Neck & Head
    b[toIndex(BodyId::Neck)] = makeBody(
        BodyId::Neck, idx(BodyId::Spine3), "Neck", BodyGroup::HeadNeck,
        {0.0f, 1.535f, 0.0f}, {0.0f, -0.02f, 0.0f}, {0.0f, 0.02f, 0.0f}, 0.055f, 1.5f);
    b[toIndex(BodyId::Head)] = makeBody(
        BodyId::Head, idx(BodyId::Neck), "Head", BodyGroup::HeadNeck,
        {0.0f, 1.670f, 0.0f}, {0.0f, -0.02f, 0.0f}, {0.0f, 0.02f, 0.0f}, 0.095f, 4.5f);

    // Left Arm Chain
    b[toIndex(BodyId::LeftClavicle)] = makeBody(
        BodyId::LeftClavicle, idx(BodyId::Spine3), "LeftClavicle", BodyGroup::LeftArm,
        {-0.135f, 1.45f, 0.0f}, {-0.04f, 0.0f, 0.0f}, {0.04f, 0.0f, 0.0f}, 0.045f, 1.0f);
    b[toIndex(BodyId::LeftUpperArm)] = makeBody(
        BodyId::LeftUpperArm, idx(BodyId::LeftClavicle), "LeftUpperArm", BodyGroup::LeftArm,
        {-0.21f, 1.30f, 0.0f}, {0.0f, -0.10f, 0.0f}, {0.0f, 0.10f, 0.0f}, 0.048f, 2.1f);
    b[toIndex(BodyId::LeftForearm)] = makeBody(
        BodyId::LeftForearm, idx(BodyId::LeftUpperArm), "LeftForearm", BodyGroup::LeftArm,
        {-0.21f, 1.02f, 0.0f}, {0.0f, -0.09f, 0.0f}, {0.0f, 0.09f, 0.0f}, 0.040f, 1.3f);
    b[toIndex(BodyId::LeftHand)] = makeBody(
        BodyId::LeftHand, idx(BodyId::LeftForearm), "LeftHand", BodyGroup::LeftArm,
        {-0.21f, 0.81f, 0.0f}, {0.0f, -0.04f, 0.0f}, {0.0f, 0.04f, 0.0f}, 0.036f, 0.5f);

    // Right Arm Chain
    b[toIndex(BodyId::RightClavicle)] = makeBody(
        BodyId::RightClavicle, idx(BodyId::Spine3), "RightClavicle", BodyGroup::RightArm,
        {0.135f, 1.45f, 0.0f}, {-0.04f, 0.0f, 0.0f}, {0.04f, 0.0f, 0.0f}, 0.045f, 1.0f);
    b[toIndex(BodyId::RightUpperArm)] = makeBody(
        BodyId::RightUpperArm, idx(BodyId::RightClavicle), "RightUpperArm", BodyGroup::RightArm,
        {0.21f, 1.30f, 0.0f}, {0.0f, -0.10f, 0.0f}, {0.0f, 0.10f, 0.0f}, 0.048f, 2.1f);
    b[toIndex(BodyId::RightForearm)] = makeBody(
        BodyId::RightForearm, idx(BodyId::RightUpperArm), "RightForearm", BodyGroup::RightArm,
        {0.21f, 1.02f, 0.0f}, {0.0f, -0.09f, 0.0f}, {0.0f, 0.09f, 0.0f}, 0.040f, 1.3f);
    b[toIndex(BodyId::RightHand)] = makeBody(
        BodyId::RightHand, idx(BodyId::RightForearm), "RightHand", BodyGroup::RightArm,
        {0.21f, 0.81f, 0.0f}, {0.0f, -0.04f, 0.0f}, {0.0f, 0.04f, 0.0f}, 0.036f, 0.5f);

    // 20 Joints
    auto& j = rig.jointDescs;

    // Legs
    j[toIndex(JointId::LeftHip)] = makeSphericalJoint(
        JointId::LeftHip, "LeftHip", b, BodyId::Pelvis, BodyId::LeftThigh,
        {-0.10f, 0.93f, 0.0f}, Vec3::unitY(), Vec3::unitX(),
        95.0f, 45.0f, -35.0f, 40.0f, 240.0f, 24.0f, 10.0f, 260.0f);
    j[toIndex(JointId::LeftKnee)] = makeHingeJoint(
        JointId::LeftKnee, "LeftKnee", b, BodyId::LeftThigh, BodyId::LeftShin,
        {-0.10f, 0.50f, 0.0f}, Vec3::unitX(),
        0.0f, 145.0f, 200.0f, 20.0f, 8.0f, 220.0f);
    j[toIndex(JointId::LeftAnkle)] = makeSphericalJoint(
        JointId::LeftAnkle, "LeftAnkle", b, BodyId::LeftShin, BodyId::LeftFoot,
        {-0.10f, 0.09f, 0.0f}, Vec3::unitY(), Vec3::unitX(),
        45.0f, 25.0f, -20.0f, 20.0f, 160.0f, 16.0f, 6.0f, 160.0f);

    j[toIndex(JointId::RightHip)] = makeSphericalJoint(
        JointId::RightHip, "RightHip", b, BodyId::Pelvis, BodyId::RightThigh,
        {0.10f, 0.93f, 0.0f}, Vec3::unitY(), Vec3::unitX(),
        95.0f, 45.0f, -40.0f, 35.0f, 240.0f, 24.0f, 10.0f, 260.0f);
    j[toIndex(JointId::RightKnee)] = makeHingeJoint(
        JointId::RightKnee, "RightKnee", b, BodyId::RightThigh, BodyId::RightShin,
        {0.10f, 0.50f, 0.0f}, Vec3::unitX(),
        0.0f, 145.0f, 200.0f, 20.0f, 8.0f, 220.0f);
    j[toIndex(JointId::RightAnkle)] = makeSphericalJoint(
        JointId::RightAnkle, "RightAnkle", b, BodyId::RightShin, BodyId::RightFoot,
        {0.10f, 0.09f, 0.0f}, Vec3::unitY(), Vec3::unitX(),
        45.0f, 25.0f, -20.0f, 20.0f, 160.0f, 16.0f, 6.0f, 160.0f);

    // 4-Segment Spine
    j[toIndex(JointId::Spine0Joint)] = makeSphericalJoint(
        JointId::Spine0Joint, "Spine0Joint", b, BodyId::Pelvis, BodyId::Spine0,
        {0.0f, 1.05f, 0.0f}, Vec3::unitY(), Vec3::unitX(),
        25.0f, 20.0f, -20.0f, 20.0f, 220.0f, 22.0f, 12.0f, 220.0f);
    j[toIndex(JointId::Spine1Joint)] = makeSphericalJoint(
        JointId::Spine1Joint, "Spine1Joint", b, BodyId::Spine0, BodyId::Spine1,
        {0.0f, 1.16f, 0.0f}, Vec3::unitY(), Vec3::unitX(),
        25.0f, 20.0f, -20.0f, 20.0f, 200.0f, 20.0f, 10.0f, 200.0f);
    j[toIndex(JointId::Spine2Joint)] = makeSphericalJoint(
        JointId::Spine2Joint, "Spine2Joint", b, BodyId::Spine1, BodyId::Spine2,
        {0.0f, 1.27f, 0.0f}, Vec3::unitY(), Vec3::unitX(),
        22.0f, 18.0f, -20.0f, 20.0f, 180.0f, 18.0f, 10.0f, 180.0f);
    j[toIndex(JointId::Spine3Joint)] = makeSphericalJoint(
        JointId::Spine3Joint, "Spine3Joint", b, BodyId::Spine2, BodyId::Spine3,
        {0.0f, 1.38f, 0.0f}, Vec3::unitY(), Vec3::unitX(),
        20.0f, 18.0f, -20.0f, 20.0f, 170.0f, 17.0f, 9.0f, 170.0f);

    // Neck & Head
    j[toIndex(JointId::NeckJoint)] = makeSphericalJoint(
        JointId::NeckJoint, "NeckJoint", b, BodyId::Spine3, BodyId::Neck,
        {0.0f, 1.49f, 0.0f}, Vec3::unitY(), Vec3::unitX(),
        35.0f, 30.0f, -40.0f, 40.0f, 70.0f, 8.0f, 4.0f, 65.0f);
    j[toIndex(JointId::HeadJoint)] = makeSphericalJoint(
        JointId::HeadJoint, "HeadJoint", b, BodyId::Neck, BodyId::Head,
        {0.0f, 1.58f, 0.0f}, Vec3::unitY(), Vec3::unitX(),
        35.0f, 25.0f, -45.0f, 45.0f, 60.0f, 7.0f, 4.0f, 55.0f);

    // Left Arm (positive hinge around -X flexes forearm forward from hanging -Y toward +Z)
    j[toIndex(JointId::LeftClavicleJoint)] = makeSphericalJoint(
        JointId::LeftClavicleJoint, "LeftClavicleJoint", b, BodyId::Spine3, BodyId::LeftClavicle,
        {-0.06f, 1.45f, 0.0f}, -Vec3::unitX(), Vec3::unitZ(),
        25.0f, 20.0f, -15.0f, 15.0f, 110.0f, 12.0f, 6.0f, 100.0f);
    j[toIndex(JointId::LeftShoulder)] = makeSphericalJoint(
        JointId::LeftShoulder, "LeftShoulder", b, BodyId::LeftClavicle, BodyId::LeftUpperArm,
        {-0.21f, 1.45f, 0.0f}, -Vec3::unitY(), Vec3::unitX(),
        125.0f, 95.0f, -75.0f, 75.0f, 100.0f, 11.0f, 5.0f, 110.0f);
    j[toIndex(JointId::LeftElbow)] = makeHingeJoint(
        JointId::LeftElbow, "LeftElbow", b, BodyId::LeftUpperArm, BodyId::LeftForearm,
        {-0.21f, 1.15f, 0.0f}, -Vec3::unitX(),
        0.0f, 145.0f, 80.0f, 9.0f, 4.0f, 90.0f);
    j[toIndex(JointId::LeftWrist)] = makeSphericalJoint(
        JointId::LeftWrist, "LeftWrist", b, BodyId::LeftForearm, BodyId::LeftHand,
        {-0.21f, 0.89f, 0.0f}, -Vec3::unitY(), Vec3::unitX(),
        65.0f, 35.0f, -65.0f, 65.0f, 35.0f, 4.0f, 2.0f, 35.0f);

    // Right Arm
    j[toIndex(JointId::RightClavicleJoint)] = makeSphericalJoint(
        JointId::RightClavicleJoint, "RightClavicleJoint", b, BodyId::Spine3, BodyId::RightClavicle,
        {0.06f, 1.45f, 0.0f}, Vec3::unitX(), Vec3::unitZ(),
        25.0f, 20.0f, -15.0f, 15.0f, 110.0f, 12.0f, 6.0f, 100.0f);
    j[toIndex(JointId::RightShoulder)] = makeSphericalJoint(
        JointId::RightShoulder, "RightShoulder", b, BodyId::RightClavicle, BodyId::RightUpperArm,
        {0.21f, 1.45f, 0.0f}, -Vec3::unitY(), Vec3::unitX(),
        125.0f, 95.0f, -75.0f, 75.0f, 100.0f, 11.0f, 5.0f, 110.0f);
    j[toIndex(JointId::RightElbow)] = makeHingeJoint(
        JointId::RightElbow, "RightElbow", b, BodyId::RightUpperArm, BodyId::RightForearm,
        {0.21f, 1.15f, 0.0f}, -Vec3::unitX(),
        0.0f, 145.0f, 80.0f, 9.0f, 4.0f, 90.0f);
    j[toIndex(JointId::RightWrist)] = makeSphericalJoint(
        JointId::RightWrist, "RightWrist", b, BodyId::RightForearm, BodyId::RightHand,
        {0.21f, 0.89f, 0.0f}, -Vec3::unitY(), Vec3::unitX(),
        65.0f, 35.0f, -65.0f, 65.0f, 35.0f, 4.0f, 2.0f, 35.0f);

    rig.totalMass = 0.0f;
    Real maxY = 0.0f;
    for (const auto& desc : rig.bodyDescs) {
        rig.totalMass += desc.mass;
        const Real topA = desc.refWorldTransform.position.y + desc.capsuleLocalA.y + desc.radius;
        const Real topB = desc.refWorldTransform.position.y + desc.capsuleLocalB.y + desc.radius;
        maxY = std::max(maxY, std::max(topA, topB));
    }
    rig.standingHeight = maxY;

    rig.resetPose(worldOrigin, Quat::identity());
    rig.resetActuators();
    return rig;
}

void HumanoidRig::resetPose(const Vec3& worldOrigin, const Quat& worldHeading) noexcept {
    const Transform rootXform{worldOrigin, worldHeading.normalized()};
    for (std::size_t i = 0; i < kBodyCount; ++i) {
        auto& st = bodies[i];
        st.transform = rootXform * bodyDescs[i].refWorldTransform;
        st.linearVelocity = Vec3::zero();
        st.angularVelocity = Vec3::zero();
        st.forceAccum = Vec3::zero();
        st.torqueAccum = Vec3::zero();
        st.inContact = false;
        st.contactNormal = Vec3::zero();
        st.contactPoint = Vec3::zero();
        st.updateWorldInertia(bodyDescs[i]);
    }
}

void HumanoidRig::resetActuators() noexcept {
    for (std::size_t i = 0; i < kJointCount; ++i) {
        actuators[i].resetToDefault(jointDescs[i]);
    }
}

void HumanoidRig::applyImpulseAtPoint(
    BodyId id,
    const Vec3& worldImpulse,
    const Vec3& worldPoint) noexcept {
    const std::size_t i = toIndex(id);
    auto& st = bodies[i];
    const auto& desc = bodyDescs[i];
    st.updateWorldInertia(desc);
    st.linearVelocity += worldImpulse * desc.massProps.invMass;
    const Vec3 r = worldPoint - st.transform.position;
    st.angularVelocity += st.invInertiaWorld * cross(r, worldImpulse);
}

Quat HumanoidRig::getJointRelativeRotation(JointId id) const noexcept {
    const auto& jd = jointDescs[toIndex(id)];
    const Quat& qp = bodies[toIndex(jd.parentBody)].transform.rotation;
    const Quat& qc = bodies[toIndex(jd.childBody)].transform.rotation;
    return (qp.conjugate() * qc).normalized();
}

Real HumanoidRig::getHingeAngle(JointId id) const noexcept {
    const auto& jd = jointDescs[toIndex(id)];
    const Quat qRel = getJointRelativeRotation(id);
    Quat swing, twist;
    qRel.decomposeSwingTwist(jd.twistOrHingeAxis, swing, twist);
    return dot(twist.toRotationVector(), jd.twistOrHingeAxis);
}

}  // namespace kinesis
