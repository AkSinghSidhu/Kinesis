#include "kinesis/rig/rig_types.hpp"

#include <cmath>
#include <iostream>

using namespace kinesis;

namespace {

int gFailures = 0;

void expectTrue(bool cond, const char* label) {
    if (!cond) {
        std::cerr << "[FAIL] " << label << "\n";
        ++gFailures;
    }
}

void expectNear(Real actual, Real expected, Real tol, const char* label) {
    if (std::abs(actual - expected) > tol) {
        std::cerr << "[FAIL] " << label << ": got " << actual << ", expected " << expected << "\n";
        ++gFailures;
    }
}

void expectVecNear(const Vec3& a, const Vec3& b, Real tol, const char* label) {
    if ((a - b).length() > tol) {
        std::cerr << "[FAIL] " << label << ": got (" << a.x << ", " << a.y << ", " << a.z
                  << "), expected (" << b.x << ", " << b.y << ", " << b.z << ")\n";
        ++gFailures;
    }
}

void testCapsuleInertiaLimits() {
    // Pure sphere limit (L = 0): I = 2/5 m r^2 * I_3
    const Real m = 5.0f;
    const Real r = 0.2f;
    const auto sphere = computeCapsuleMassProperties(m, Vec3::zero(), Vec3::zero(), r);
    const Real expectedSphereI = 0.4f * m * r * r;
    expectNear(sphere.inertiaLocal(0, 0), expectedSphereI, 1e-5f, "Sphere Ixx");
    expectNear(sphere.inertiaLocal(1, 1), expectedSphereI, 1e-5f, "Sphere Iyy");
    expectNear(sphere.inertiaLocal(2, 2), expectedSphereI, 1e-5f, "Sphere Izz");

    // Thin rod along +Z (R -> tiny): I_perp ~ 1/12 m L^2
    const Real L = 1.0f;
    const auto rod = computeCapsuleMassProperties(m, {0.0f, 0.0f, -0.5f}, {0.0f, 0.0f, 0.5f}, 1e-3f);
    const Real expectedRodPerp = (1.0f / 12.0f) * m * L * L;
    expectNear(rod.inertiaLocal(0, 0), expectedRodPerp, 2e-3f, "Thin rod Ixx");
    expectNear(rod.inertiaLocal(1, 1), expectedRodPerp, 2e-3f, "Thin rod Iyy");
    expectTrue(rod.inertiaLocal(2, 2) < 1e-4f, "Thin rod Izz tiny");

    // Tilted capsule inverse identity check
    const auto tilted = computeCapsuleMassProperties(
        3.2f, {-0.1f, -0.2f, 0.05f}, {0.1f, 0.2f, -0.05f}, 0.06f);
    const Mat3 prod = tilted.inertiaLocal * tilted.invInertiaLocal;
    expectVecNear(prod * Vec3{1.0f, 2.0f, 3.0f}, Vec3{1.0f, 2.0f, 3.0f}, 1e-4f, "Tilted I * I^-1 == I");
}

void testHumanoidTopologyAndAnchors() {
    const HumanoidRig rig = HumanoidRig::createDefaultHumanoid({1.5f, 0.0f, -2.0f});

    expectTrue(kBodyCount == 21, "Exactly 21 bodies");
    expectTrue(kJointCount == 20, "Exactly 20 joints");
    expectTrue(rig.totalMass > 70.0f && rig.totalMass < 82.0f, "Realistic adult mass (~75.8 kg)");
    expectTrue(rig.standingHeight > 1.70f && rig.standingHeight < 1.85f, "Realistic adult height (~1.78 m)");

    // Feet capsules should touch ground Y = 0
    const Aabb lfBox = rig.bodies[toIndex(BodyId::LeftFoot)]
                           .worldCapsule(rig.bodyDescs[toIndex(BodyId::LeftFoot)])
                           .computeAabb();
    expectNear(lfBox.min.y, 0.0f, 1e-4f, "Left foot rests on Y=0");

    // Every joint's parent and child world anchors must coincide in reference pose
    for (std::size_t i = 0; i < kJointCount; ++i) {
        const auto& jd = rig.jointDescs[i];
        const Vec3 wp = rig.bodies[toIndex(jd.parentBody)].transform.transformPoint(jd.parentAnchor);
        const Vec3 wc = rig.bodies[toIndex(jd.childBody)].transform.transformPoint(jd.childAnchor);
        expectVecNear(wp, wc, 1e-5f, jd.name);
        expectTrue(rig.bodyDescs[toIndex(jd.childBody)].parentIndex == static_cast<std::int8_t>(jd.parentBody),
                   "Tree parent matches joint parent");
    }
}

void testSphericalAndHingeLimits() {
    HumanoidRig rig = HumanoidRig::createDefaultHumanoid();

    // Test spherical limit clamping on LeftHip
    const auto& hip = rig.jointDescs[toIndex(JointId::LeftHip)];
    const Quat overSwung = Quat::fromAxisAngle(hip.swing1Axis, degToRad(140.0f)) *
                           Quat::fromAxisAngle(hip.twistOrHingeAxis, degToRad(80.0f));
    bool wasClamped = false;
    const Quat clamped = clampSphericalRotation(hip, overSwung, &wasClamped);
    expectTrue(wasClamped, "Excessive hip rotation flagged as clamped");

    Quat sw, tw;
    clamped.decomposeSwingTwist(hip.twistOrHingeAxis, sw, tw);
    expectNear(dot(sw.toRotationVector(), hip.swing1Axis), hip.limits.swing1Limit, 1e-3f,
               "Clamped hip swing1 within limit");
    expectNear(dot(tw.toRotationVector(), hip.twistOrHingeAxis), hip.limits.twistMax, 1e-3f,
               "Clamped hip twist within limit");

    // Test hinge angle readout on LeftKnee (flexion around +X)
    rig.bodies[toIndex(BodyId::LeftShin)].transform.rotation =
        Quat::fromAxisAngle(Vec3::unitX(), degToRad(60.0f));
    expectNear(rig.getHingeAngle(JointId::LeftKnee), degToRad(60.0f), 1e-4f, "LeftKnee flexion 60 deg");
}

void testWholeBodyKinematics() {
    HumanoidRig rig = HumanoidRig::createDefaultHumanoid();
    rig.bodies[toIndex(BodyId::LeftFoot)].inContact = true;
    rig.bodies[toIndex(BodyId::RightFoot)].inContact = true;

    const auto kinStatic = computeWholeBodyKinematics(rig);
    expectNear(kinStatic.comPosition.x, 0.0f, 1e-4f, "Symmetric COM X == 0");
    expectTrue(kinStatic.comPosition.y > 0.9f && kinStatic.comPosition.y < 1.15f, "Standing COM height ~1.0 m");
    expectTrue(kinStatic.stabilityMargin > 0.0f, "Standing COM strictly inside foot support");
    expectNear(kinStatic.uprightness, 1.0f, 1e-4f, "Standing uprightness == 1");

    // Uniform forward velocity -> capture point shifts ahead of COM by v * sqrt(h / g)
    for (auto& body : rig.bodies) {
        body.linearVelocity = {0.0f, 0.0f, 2.0f};
    }
    const auto kinMoving = computeWholeBodyKinematics(rig, 9.81f);
    expectVecNear(kinMoving.comVelocity, {0.0f, 0.0f, 2.0f}, 1e-4f, "Uniform COM velocity");
    const Real expectedShift = 2.0f * std::sqrt(kinMoving.comPosition.y / 9.81f);
    expectNear(kinMoving.capturePoint.z - kinMoving.comPosition.z, expectedShift, 1e-3f,
               "Capture point forward shift matches sqrt(h/g)*v");
}

}  // namespace

int main() {
    testCapsuleInertiaLimits();
    testHumanoidTopologyAndAnchors();
    testSphericalAndHingeLimits();
    testWholeBodyKinematics();

    if (gFailures == 0) {
        std::cout << "All Kinesis rig & kinematics tests passed.\n";
        return 0;
    }
    std::cerr << gFailures << " test(s) failed.\n";
    return 1;
}
