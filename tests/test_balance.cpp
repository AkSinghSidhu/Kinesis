#include "kinesis/behaviors/balance_behaviors.hpp"
#include "kinesis/sim/simulation_engine.hpp"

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

void testQuietStandingBalance() {
    CollisionWorld world;
    world.addPlane({Vec3::unitY(), 0.0f, static_cast<MaterialId>(DefaultMaterial::Concrete)});

    SimulationEngine engine({}, {0.0f, 0.0f, 0.0f});
    engine.setWorld(&world);
    auto* balance = engine.addBehavior<BalanceBehavior>();

    // Simulate 2.5 seconds of free-standing active balance under -9.81 m/s^2 gravity
    for (int f = 0; f < 150; ++f) {
        engine.advance(1.0f / 60.0f);
    }

    const auto& kin = engine.kinematics();
    if (kin.uprightness <= 0.85f || kin.comPosition.y <= 0.78f || balance->state() == BalanceState::Fallen) {
        std::cerr << "[DIAG] standing state=" << static_cast<int>(balance->state())
                  << " uprightness=" << kin.uprightness
                  << " com=(" << kin.comPosition.x << "," << kin.comPosition.y << "," << kin.comPosition.z << ")"
                  << " comVel=(" << kin.comVelocity.x << "," << kin.comVelocity.y << "," << kin.comVelocity.z << ")\n";
    }
    expectTrue(kin.uprightness > 0.85f, "Active character stays upright after 2.5s standing");
    expectTrue(kin.comPosition.y > 0.78f, "Standing COM height maintained above 0.78m");
    expectTrue(balance->state() != BalanceState::Fallen, "Standing character does not fall");

    // Contrast: zero-muscle ragdoll collapses under identical conditions
    SimulationEngine limpEngine({}, {0.0f, 0.0f, 0.0f});
    limpEngine.setWorld(&world);
    limpEngine.setGlobalMuscleScale(0.0f);
    for (int f = 0; f < 150; ++f) {
        limpEngine.advance(1.0f / 60.0f);
    }
    expectTrue(limpEngine.kinematics().comPosition.y < 0.45f, "Limp ragdoll collapses without BalanceBehavior");
}

void testPushTriggersSteppingAndStagger() {
    CollisionWorld world;
    world.addPlane({Vec3::unitY(), 0.0f, static_cast<MaterialId>(DefaultMaterial::Concrete)});

    SimulationEngine engine({}, {0.0f, 0.0f, 0.0f});
    engine.setWorld(&world);
    auto* balance = engine.addBehavior<BalanceBehavior>();

    // Settle into balanced stance for 0.5s
    for (int f = 0; f < 30; ++f) {
        engine.advance(1.0f / 60.0f);
    }

    // Apply a strong forward shove to the upper torso
    engine.rig().applyImpulseAtPoint(
        BodyId::Spine2,
        {0.0f, 0.0f, 110.0f},
        engine.rig().bodies[toIndex(BodyId::Spine2)].transform.position);

    bool sawStepStarted = false;
    bool sawStepOrStagger = false;
    for (int f = 0; f < 45; ++f) {
        engine.advance(1.0f / 60.0f);
        if (balance->state() == BalanceState::Stepping || balance->state() == BalanceState::Staggering) {
            sawStepOrStagger = true;
        }
        for (const auto& ev : engine.events().events()) {
            if (ev.type == EventType::StepStarted) {
                sawStepStarted = true;
            }
        }
    }

    expectTrue(sawStepOrStagger, "Forward shove transitions balance into Stepping/Staggering");
    expectTrue(sawStepStarted, "StepStarted event emitted on recovery step");

    // Verify clean ExternalPhysics forward-drift stepping on a fresh upright rig snapshot
    SimulationConfig extCfg{};
    extCfg.mode = SimulationMode::ExternalPhysics;
    SimulationEngine extEngine(extCfg);
    auto* extBal = extEngine.addBehavior<BalanceBehavior>();
    auto inputs = extEngine.captureBodyInputs();
    for (auto& inp : inputs) {
        inp.linearVelocity = {0.0f, 0.0f, 1.2f};
    }
    inputs[toIndex(BodyId::LeftFoot)].inContact = true;
    inputs[toIndex(BodyId::RightFoot)].inContact = true;

    const auto out = extEngine.stepExternal(inputs, 1.0f / 60.0f);
    expectTrue(extBal->state() == BalanceState::Stepping, "External mode enters Stepping on forward drift");
    const JointId swingHip = (extBal->swingLeg() == LegSide::Right) ? JointId::RightHip : JointId::LeftHip;
    const Vec3 swingRotVec = out.actuators[toIndex(swingHip)].targetRotation.toRotationVector();
    expectTrue(swingRotVec.x < -0.05f, "Swing hip targets forward flexion (-X) for +Z capture point");
}

void testFallDetectionAndLeanParameter() {
    SimulationEngine engine;
    auto* balance = engine.addBehavior<BalanceBehavior>();

    // Configure forward lean via string parameter API
    balance->setRealParameter("lean_forward", degToRad(15.0f));
    engine.stepFixed();
    const Vec3 spineTarget = engine.rig().actuators[toIndex(JointId::Spine0Joint)].targetRotation.toRotationVector();
    expectTrue(spineTarget.x > 0.02f, "Positive lean_forward pitches spine target forward (+X)");

    // Knock character flat onto the floor and confirm BalanceLost event fires
    const Quat flat = Quat::fromAxisAngle(Vec3::unitX(), degToRad(90.0f));
    for (auto& b : engine.rig().bodies) {
        b.transform.rotation = flat;
        b.transform.position.y = 0.20f;
    }
    engine.stepFixed();

    expectTrue(balance->state() == BalanceState::Fallen, "Horizontal low rig enters Fallen state");
    bool sawBalanceLost = false;
    for (const auto& ev : engine.events().events()) {
        if (ev.type == EventType::BalanceLost) {
            sawBalanceLost = true;
        }
    }
    expectTrue(sawBalanceLost, "BalanceLost event emitted on collapse");
    expectTrue(engine.rig().actuators[toIndex(JointId::LeftKnee)].muscleScale <= 0.30f,
               "Fallen state lowers muscle scale for fall reflexes");
}

}  // namespace

int main() {
    testQuietStandingBalance();
    testPushTriggersSteppingAndStagger();
    testFallDetectionAndLeanParameter();

    if (gFailures == 0) {
        std::cout << "All Kinesis balance & stepping tests passed.\n";
        return 0;
    }
    std::cerr << gFailures << " test(s) failed.\n";
    return 1;
}
