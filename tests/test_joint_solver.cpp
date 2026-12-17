#include "kinesis/physics/joint_solver.hpp"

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

Real maxAnchorError(const HumanoidRig& rig) {
    Real maxErr = 0.0f;
    for (std::size_t i = 0; i < kJointCount; ++i) {
        const auto& jd = rig.jointDescs[i];
        const Vec3 wp = rig.bodies[toIndex(jd.parentBody)].transform.transformPoint(jd.parentAnchor);
        const Vec3 wc = rig.bodies[toIndex(jd.childBody)].transform.transformPoint(jd.childAnchor);
        maxErr = std::max(maxErr, (wc - wp).length());
    }
    return maxErr;
}

void testFreeFallAndAnchorIntegrity() {
    HumanoidRig rig = HumanoidRig::createDefaultHumanoid({0.0f, 10.0f, 0.0f});
    for (auto& act : rig.actuators) {
        act.muscleScale = 0.0f;  // Pure passive ragdoll
    }

    JointSolverConfig cfg{};
    cfg.linearDrag = 0.0f;
    JointSolver solver(cfg);

    const Real startComY = computeWholeBodyKinematics(rig).comPosition.y;
    const Real dt = 1.0f / 180.0f;
    const Real totalTime = 0.5f;
    const int steps = static_cast<int>(totalTime / dt);
    const Vec3 gravity{0.0f, -9.81f, 0.0f};

    for (int s = 0; s < steps; ++s) {
        solver.stepFreeSpace(rig, gravity, dt);
    }

    const Real endComY = computeWholeBodyKinematics(rig).comPosition.y;
    const Real expectedDrop = 0.5f * 9.81f * totalTime * totalTime;
    expectNear(startComY - endComY, expectedDrop, 0.05f, "Free-fall COM drop matches 0.5*g*t^2");
    expectTrue(maxAnchorError(rig) < 0.002f, "All 20 joint anchors stay within 2 mm in free fall");
}

void testActuatorTargetTracking() {
    HumanoidRig rig = HumanoidRig::createDefaultHumanoid({0.0f, 2.0f, 0.0f});
    const std::uint32_t pinPelvis = 1u << toIndex(BodyId::Pelvis);

    const Real targetKnee = degToRad(85.0f);
    const Real targetElbow = degToRad(105.0f);
    rig.actuators[toIndex(JointId::LeftKnee)].targetAngle = targetKnee;
    rig.actuators[toIndex(JointId::RightElbow)].targetAngle = targetElbow;

    JointSolver solver;
    const Real dt = 1.0f / 180.0f;
    for (int s = 0; s < 180; ++s) {  // 1.0 second
        solver.stepFreeSpace(rig, Vec3::zero(), dt, pinPelvis);
    }

    expectNear(rig.getHingeAngle(JointId::LeftKnee), targetKnee, degToRad(4.0f),
               "LeftKnee tracks 85 deg target");
    expectNear(rig.getHingeAngle(JointId::RightElbow), targetElbow, degToRad(4.0f),
               "RightElbow tracks 105 deg target");
    expectTrue(maxAnchorError(rig) < 0.002f, "Joint anchors stay tight under active PD actuation");
}

void testHingeAndSphericalLimitEnforcement() {
    HumanoidRig rig = HumanoidRig::createDefaultHumanoid({0.0f, 2.0f, 0.0f});
    for (auto& act : rig.actuators) {
        act.muscleScale = 0.0f;
        act.passiveStiffness = 0.0f;
    }

    const std::uint32_t pinPelvisAndUpper =
        (1u << toIndex(BodyId::Pelvis)) |
        (1u << toIndex(BodyId::LeftThigh)) |
        (1u << toIndex(BodyId::Spine3)) |
        (1u << toIndex(BodyId::LeftClavicle));

    // Violent impulse attempting to hyperextend LeftKnee backward (negative flexion angle)
    rig.bodies[toIndex(BodyId::LeftShin)].angularVelocity = {-25.0f, 0.0f, 0.0f};
    // Violent impulse attempting to over-swing LeftUpperArm past shoulder cone limit
    rig.bodies[toIndex(BodyId::LeftUpperArm)].angularVelocity = {0.0f, 0.0f, -25.0f};

    JointSolver solver;
    const Real dt = 1.0f / 180.0f;
    for (int s = 0; s < 90; ++s) {
        solver.stepFreeSpace(rig, Vec3::zero(), dt, pinPelvisAndUpper);
    }

    const Real kneeAngle = rig.getHingeAngle(JointId::LeftKnee);
    expectTrue(kneeAngle >= degToRad(-5.0f), "LeftKnee hyperextension blocked near 0 deg");

    const auto& shDesc = rig.jointDescs[toIndex(JointId::LeftShoulder)];
    Quat shSwing, shTwist;
    rig.getJointRelativeRotation(JointId::LeftShoulder)
        .decomposeSwingTwist(shDesc.twistOrHingeAxis, shSwing, shTwist);
    const Vec3 swVec = shSwing.toRotationVector();
    const Real norm = std::sqrt(
        std::pow(dot(swVec, shDesc.swing1Axis) / shDesc.limits.swing1Limit, 2.0f) +
        std::pow(dot(swVec, shDesc.swing2Axis) / shDesc.limits.swing2Limit, 2.0f));
    expectTrue(norm <= 1.12f, "LeftShoulder stays within elliptical cone limit");
    expectTrue(maxAnchorError(rig) < 0.004f, "Anchors survive violent rotational impulse");
}

void testExternalPhysicsTorqueExport() {
    HumanoidRig rig = HumanoidRig::createDefaultHumanoid();
    rig.actuators[toIndex(JointId::LeftKnee)].targetAngle = degToRad(70.0f);
    rig.actuators[toIndex(JointId::Spine0Joint)].setTargetSwingTwist(
        rig.jointDescs[toIndex(JointId::Spine0Joint)], degToRad(15.0f), 0.0f, 0.0f);

    const auto wrenches = computeExternalJointTorques(rig, 1.0f / 60.0f);

    // Sum of all internal torques across the entire ragdoll must be identically zero (Newton's 3rd law)
    Vec3 netTorque = Vec3::zero();
    for (const auto& w : wrenches) {
        netTorque += w.torque;
    }
    expectTrue(netTorque.length() < 1e-3f, "External joint torques sum to zero (Newton's 3rd law)");

    // LeftKnee actuator should push LeftShin in +X flexion
    expectTrue(wrenches[toIndex(BodyId::LeftShin)].torque.x > 10.0f,
               "External LeftKnee flexion torque is positive +X");

    // Disabled / zero muscleScale reduces torque to passive-only
    rig.actuators[toIndex(JointId::LeftKnee)].muscleScale = 0.0f;
    rig.actuators[toIndex(JointId::LeftKnee)].passiveStiffness = 0.0f;
    const auto relaxedWrenches = computeExternalJointTorques(rig, 1.0f / 60.0f);
    expectNear(relaxedWrenches[toIndex(BodyId::LeftShin)].torque.x, 0.0f, 1e-3f,
               "Zeroed knee actuator produces zero torque");
}

}  // namespace

int main() {
    testFreeFallAndAnchorIntegrity();
    testActuatorTargetTracking();
    testHingeAndSphericalLimitEnforcement();
    testExternalPhysicsTorqueExport();

    if (gFailures == 0) {
        std::cout << "All Kinesis joint actuator & solver tests passed.\n";
        return 0;
    }
    std::cerr << gFailures << " test(s) failed.\n";
    return 1;
}
