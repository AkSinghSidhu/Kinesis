#include "kinesis/sim/command_bus.hpp"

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

bool isFiniteVec(const Vec3& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

Real maxAnchorError(const HumanoidRig& rig) noexcept {
    Real maxErr = 0.0f;
    for (std::size_t i = 0; i < kJointCount; ++i) {
        const auto& jd = rig.jointDescs[i];
        const Vec3 wp = rig.bodies[toIndex(jd.parentBody)].transform.transformPoint(jd.parentAnchor);
        const Vec3 wc = rig.bodies[toIndex(jd.childBody)].transform.transformPoint(jd.childAnchor);
        maxErr = std::max(maxErr, (wc - wp).length());
    }
    return maxErr;
}

void testFallReflexStates() {
    CollisionWorld world;
    world.addPlane({Vec3::unitY(), 0.0f, static_cast<MaterialId>(DefaultMaterial::Concrete)});
    // Vertical wall at Z = +1.0 (normal pointing -Z toward character)
    world.addPlane({{0.0f, 0.0f, -1.0f}, -1.0f, static_cast<MaterialId>(DefaultMaterial::Concrete)});

    // 1. High-fall windmilling + landing event
    SimulationEngine airEngine({}, {0.0f, 4.0f, 0.0f});
    airEngine.setWorld(&world);
    auto set = TaskDispatcher::registerStandardBehaviors(airEngine);
    for (auto& b : airEngine.rig().bodies) {
        b.linearVelocity = {0.0f, -4.2f, 0.0f};
    }
    airEngine.stepFixed();
    expectTrue(set.fallReflex->state() == FallReflexState::HighFallWindmill,
               "Airborne high-speed drop triggers HighFallWindmill");

    // 2. Imminent wall brace
    SimulationEngine braceEngine({}, {0.0f, 0.0f, 0.25f});
    braceEngine.setWorld(&world);
    auto braceSet = TaskDispatcher::registerStandardBehaviors(braceEngine);
    for (auto& b : braceEngine.rig().bodies) {
        b.linearVelocity = {0.0f, 0.0f, 3.0f};
    }
    braceEngine.stepFixed();
    bool sawBraced = false;
    for (const auto& ev : braceEngine.events().events()) {
        if (ev.type == EventType::ImpactBraced) {
            sawBraced = true;
        }
    }
    expectTrue(braceSet.fallReflex->state() == FallReflexState::BraceImpact,
               "Wall velocity raycast triggers BraceImpact");
    expectTrue(sawBraced, "ImpactBraced event emitted before wall collision");

    // 3. Protective roll when torso grounded & sliding quickly
    braceEngine.reset({0.0f, 0.0f, 0.0f});
    for (auto& b : braceEngine.rig().bodies) {
        b.transform.position.y = 0.15f;
        b.transform.rotation = Quat::fromAxisAngle(Vec3::unitX(), degToRad(90.0f));
        b.linearVelocity = {0.0f, 0.0f, 2.8f};
    }
    braceEngine.rig().bodies[toIndex(BodyId::Pelvis)].inContact = true;
    braceEngine.rig().bodies[toIndex(BodyId::Spine2)].inContact = true;
    SimulationConfig extCfg{};
    extCfg.mode = SimulationMode::ExternalPhysics;
    SimulationEngine extRoll(extCfg);
    auto rollSet = TaskDispatcher::registerStandardBehaviors(extRoll);
    auto rollInputs = braceEngine.captureBodyInputs();
    extRoll.stepExternal(rollInputs, 1.0f / 60.0f);
    expectTrue(rollSet.fallReflex->state() == FallReflexState::Rolling,
               "Grounded high-speed slide triggers Rolling");

    // 4. Manual foetal curl via CommandBus
    BehaviorCommand curlCmd{};
    curlCmd.behaviorName = "FallReflex";
    curlCmd.setBool("foetal_curl", true);
    expectTrue(CommandBus::dispatch(extRoll, curlCmd), "CommandBus dispatches foetal_curl");
    const auto curlOut = extRoll.stepExternal(rollInputs, 1.0f / 60.0f);
    expectTrue(rollSet.fallReflex->state() == FallReflexState::FoetalCurl,
               "CommandBus triggers FoetalCurl");
    expectTrue(curlOut.actuators[toIndex(JointId::LeftKnee)].targetAngle > degToRad(110.0f),
               "FoetalCurl commands deep knee flexion");
}

void testShotMeleeAndBlastTasks() {
    CollisionWorld world;
    world.addPlane({Vec3::unitY(), 0.0f, static_cast<MaterialId>(DefaultMaterial::Concrete)});

    // Shot reaction task
    SimulationEngine shotEngine({}, {0.0f, 0.0f, 0.0f});
    shotEngine.setWorld(&world);
    auto shotSet = TaskDispatcher::registerStandardBehaviors(shotEngine);

    TaskDispatcher::dispatchShotReaction(
        shotEngine, BodyId::RightUpperArm, {0.0f, 0.0f, -55.0f},
        shotEngine.rig().bodies[toIndex(BodyId::RightUpperArm)].transform.position, 1.0f, 0.45f);

    bool sawFlinch = false;
    bool sawInjury = false;
    for (int f = 0; f < 45; ++f) {
        shotEngine.advance(1.0f / 60.0f);
        for (const auto& ev : shotEngine.events().events()) {
            if (ev.type == EventType::FlinchTriggered) sawFlinch = true;
            if (ev.type == EventType::InjuryChanged) sawInjury = true;
        }
    }
    expectTrue(sawFlinch, "Shot reaction emits FlinchTriggered");
    expectTrue(sawInjury, "Shot reaction emits InjuryChanged for struck limb");
    expectTrue(shotSet.injuryRelax->groupScale(BodyGroup::RightArm) < 0.6f,
               "RightArm muscle tone softened after shot");

    // Blast explosion task
    SimulationEngine blastEngine({}, {0.0f, 0.0f, 0.0f});
    blastEngine.setWorld(&world);
    TaskDispatcher::registerStandardBehaviors(blastEngine);

    TaskDispatcher::dispatchExplosion(blastEngine, {0.0f, 0.5f, 1.8f}, 280.0f, 6.0f);

    bool sawBlast = false;
    bool allFinite = true;
    for (int f = 0; f < 150; ++f) {
        blastEngine.advance(1.0f / 60.0f);
        for (const auto& ev : blastEngine.events().events()) {
            if (ev.type == EventType::BlastApplied) sawBlast = true;
        }
        for (const auto& b : blastEngine.rig().bodies) {
            if (!isFiniteVec(b.transform.position) || !isFiniteVec(b.linearVelocity)) {
                allFinite = false;
            }
        }
    }
    expectTrue(sawBlast, "Explosion emits BlastApplied");
    expectTrue(allFinite, "Blast response remains strictly finite over 2.5s");
    expectTrue(maxAnchorError(blastEngine.rig()) < 0.02f, "Joint anchors stay intact after explosion");
}

void testGrabPanicAndExternalDualMode() {
    SimulationConfig extCfg{};
    extCfg.mode = SimulationMode::ExternalPhysics;
    SimulationEngine engine(extCfg);
    auto set = TaskDispatcher::registerStandardBehaviors(engine);

    auto inputs = engine.captureBodyInputs();
    // Place grab target right at the left hand to confirm GrabAcquired fires, and far away for right hand.
    const Vec3 lhPos = engine.rig().bodies[toIndex(BodyId::LeftHand)].transform.position;
    set.grab->setGrabTarget(GrabHand::Left, lhPos + Vec3{0.0f, 0.02f, 0.08f}, true);
    set.grab->setGrabTarget(GrabHand::Right, {0.25f, 1.50f, 0.55f}, true);

    const auto grabOut = engine.stepExternal(inputs, 1.0f / 60.0f);
    bool sawGrabAcquired = false;
    for (const auto& ev : engine.events().events()) {
        if (ev.type == EventType::GrabAcquired) sawGrabAcquired = true;
    }
    expectTrue(sawGrabAcquired, "GrabBehavior emits GrabAcquired when hand is within range");
    expectTrue(grabOut.actuators[toIndex(JointId::RightShoulder)].targetRotation.toRotationVector().length() > 0.3f,
               "RightShoulder reaches toward elevated overhead/forward grab anchor");

    // Panic/fire oscillation + all behaviors simultaneously in external mode
    BehaviorCommand fireCmd{};
    fireCmd.behaviorId = static_cast<std::uint32_t>(BehaviorId::PanicFire);
    fireCmd.setActive(true).setReal("intensity", 1.0f);
    CommandBus::dispatch(engine, fireCmd);

    const auto panicOut = engine.stepExternal(inputs, 1.0f / 60.0f);
    Vec3 netTorque = Vec3::zero();
    bool wrenchesFinite = true;
    for (const auto& w : panicOut.wrenches) {
        if (!isFiniteVec(w.torque)) wrenchesFinite = false;
        netTorque += w.torque;
    }
    expectTrue(wrenchesFinite, "All-behavior external torques are strictly finite");
    expectTrue(netTorque.length() < 1e-3f, "All-behavior external torques satisfy Newton's 3rd law");
}

}  // namespace

int main() {
    testFallReflexStates();
    testShotMeleeAndBlastTasks();
    testGrabPanicAndExternalDualMode();

    if (gFailures == 0) {
        std::cout << "All Kinesis behavior & integration tests passed.\n";
        return 0;
    }
    std::cerr << gFailures << " test(s) failed.\n";
    return 1;
}
