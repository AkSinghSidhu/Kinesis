#include "kinesis/sim/simulation_engine.hpp"

#include <cmath>
#include <iostream>
#include <vector>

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

class MockPoseBehavior final : public Behavior {
public:
    MockPoseBehavior(std::uint32_t id, const char* name, int priority)
        : id_(id), name_(name), priority_(priority) {}

    std::uint32_t id() const noexcept override { return id_; }
    const char* name() const noexcept override { return name_; }
    int priority() const noexcept override { return priority_; }
    bool isActive() const noexcept override { return active_; }
    void setActive(bool active) noexcept override { active_ = active; }
    void reset() noexcept override { emitCounter_ = 0; }

    void setTargetHinge(JointId j, Real angleRad, Real weight = 1.0f) {
        for (auto& entry : hingeTargets_) {
            if (entry.id == j) {
                entry.angleRad = angleRad;
                entry.weight = weight;
                return;
            }
        }
        hingeTargets_.push_back({j, angleRad, weight});
    }

    void setTargetSpherical(JointId j, const Quat& q, Real weight = 1.0f) {
        sphId_ = j;
        sphTarget_ = q;
        sphWeight_ = weight;
        useSph_ = true;
    }

    void setMuscleFactor(JointId j, Real factor) {
        scaleJoint_ = j;
        muscleFactor_ = factor;
        useScale_ = true;
    }

    void setEmitStateEvent(bool enabled) { emitEvent_ = enabled; }

    void update(const BehaviorContext& ctx, BehaviorWriteBuffer& out) override {
        for (const auto& entry : hingeTargets_) {
            out.joint(entry.id).setHingeTarget(entry.angleRad, entry.weight);
        }
        if (useSph_) {
            out.joint(sphId_).setSphericalTarget(sphTarget_, sphWeight_);
        }
        if (useScale_) {
            out.scaleMuscle(scaleJoint_, muscleFactor_);
        }
        if (emitEvent_) {
            ctx.events.emit(EventType::StateChanged, id_, ctx.simTime, BodyId::Pelvis,
                            static_cast<Real>(++emitCounter_), ctx.kinematics.comPosition, name_);
        }
    }

private:
    struct HingeTarget {
        JointId id{JointId::LeftKnee};
        Real angleRad{0.0f};
        Real weight{1.0f};
    };

    std::uint32_t id_{0};
    const char* name_{""};
    int priority_{0};
    bool active_{true};

    std::vector<HingeTarget> hingeTargets_{};

    bool useSph_{false};
    JointId sphId_{JointId::LeftShoulder};
    Quat sphTarget_{Quat::identity()};
    Real sphWeight_{1.0f};

    bool useScale_{false};
    JointId scaleJoint_{JointId::LeftKnee};
    Real muscleFactor_{1.0f};

    bool emitEvent_{false};
    int emitCounter_{0};
};

void testFixedRateAccumulatorAndBoundedDt() {
    SimulationConfig cfg{};
    cfg.fixedRateHz = 60.0f;
    cfg.maxFrameDt = 0.1f;
    SimulationEngine engine(cfg);

    expectTrue(engine.advance(1.0f / 60.0f) == 1, "Single 60 Hz frame executes 1 step");
    expectTrue(engine.advance(0.008f) == 0, "Sub-step frame accumulates without stepping");
    expectTrue(engine.advance(0.009f) == 1, "Accumulated frames trigger 1 step");

    // Large spike should clamp to maxFrameDt = 0.1s (6 steps at 60 Hz)
    const int spikeSteps = engine.advance(5.0f);
    expectTrue(spikeSteps == 6, "Huge frame dt clamped to maxFrameDt (6 steps)");
    expectNear(engine.simTime(), 8.0f / 60.0f, 1e-4f, "Simulation clock matches 8 fixed steps");
}

void testActuatorPriorityBlendingAndEvents() {
    SimulationEngine engine;

    auto* posture = engine.addBehavior<MockPoseBehavior>(
        1u, "Posture", static_cast<int>(BehaviorPriority::Posture));
    auto* reflex = engine.addBehavior<MockPoseBehavior>(
        2u, "Reflex", static_cast<int>(BehaviorPriority::Reflex));
    auto* relax = engine.addBehavior<MockPoseBehavior>(
        3u, "Relax", static_cast<int>(BehaviorPriority::Override));

    posture->setTargetHinge(JointId::LeftKnee, degToRad(40.0f), 1.0f);
    reflex->setTargetHinge(JointId::LeftKnee, degToRad(100.0f), 0.5f);
    reflex->setEmitStateEvent(true);

    const auto& shDesc = engine.rig().jointDescs[toIndex(JointId::LeftShoulder)];
    const Quat shTarget = Quat::fromAxisAngle(shDesc.swing1Axis, degToRad(60.0f));
    reflex->setTargetSpherical(JointId::LeftShoulder, shTarget, 0.5f);

    relax->setMuscleFactor(JointId::LeftKnee, 0.4f);
    engine.setGlobalMuscleScale(0.5f);

    engine.stepFixed();

    // Knee target blends from 40 deg toward 100 deg at weight 0.5 => 70 deg
    expectNear(engine.rig().actuators[toIndex(JointId::LeftKnee)].targetAngle,
               degToRad(70.0f), 1e-4f, "Priority layer blend produces 70 deg knee target");
    // Muscle scale stacks multiplicatively: 0.4 * 0.5 = 0.2
    expectNear(engine.rig().actuators[toIndex(JointId::LeftKnee)].muscleScale,
               0.2f, 1e-4f, "Multiplicative muscle scaling == 0.2");
    // Spherical shoulder blends halfway from identity to 60 deg => 30 deg
    const Real shAngle = engine.rig().actuators[toIndex(JointId::LeftShoulder)].targetRotation.toRotationVector().length();
    expectNear(shAngle, degToRad(30.0f), 1e-3f, "Spherical slerp blend produces 30 deg shoulder target");

    // Feedback queue contains exactly 1 event from reflex
    expectTrue(engine.events().size() == 1, "Event queue captured 1 transition event");
    expectTrue(engine.events().events()[0].behaviorId == 2u, "Event came from Reflex behavior");

    // Deactivating clears on next step and emits deactivation event
    expectTrue(engine.setBehaviorActive(2u, false), "Deactivating Reflex succeeds");
    expectTrue(engine.events().size() == 2, "Deactivation appended before next clear");
    expectTrue(engine.events().events()[1].type == EventType::BehaviorDeactivated, "Event type is BehaviorDeactivated");

    engine.stepFixed();
    expectTrue(engine.events().empty(), "Event queue cleared cleanly on next step");
    // Without Reflex, knee target reverts to Posture's 40 deg
    expectNear(engine.rig().actuators[toIndex(JointId::LeftKnee)].targetAngle,
               degToRad(40.0f), 1e-4f, "Deactivated Reflex yields back to Posture target");
}

void testSelfOwnedPhysicsLoop() {
    CollisionWorld world;
    world.addPlane({Vec3::unitY(), 0.0f, static_cast<MaterialId>(DefaultMaterial::Concrete)});

    SimulationConfig cfg{};
    cfg.fixedRateHz = 60.0f;
    cfg.physicsSubsteps = 3;
    cfg.gravity = Vec3::zero();

    SimulationEngine engine(cfg, {0.0f, 1.0f, 0.0f});
    engine.setWorld(&world);
    engine.setKinematicBodyMask(1u << toIndex(BodyId::Pelvis));

    auto* pose = engine.addBehavior<MockPoseBehavior>(
        10u, "TestPose", static_cast<int>(BehaviorPriority::Posture));
    pose->setTargetHinge(JointId::LeftElbow, degToRad(90.0f), 1.0f);
    pose->setTargetHinge(JointId::RightKnee, degToRad(60.0f), 1.0f);

    for (int f = 0; f < 60; ++f) {
        engine.advance(1.0f / 60.0f);
    }

    expectNear(engine.rig().getHingeAngle(JointId::LeftElbow), degToRad(90.0f), degToRad(5.0f),
               "Self-owned loop drives LeftElbow to 90 deg");
    expectNear(engine.rig().getHingeAngle(JointId::RightKnee), degToRad(60.0f), degToRad(5.0f),
               "Self-owned loop drives RightKnee to 60 deg");

    // Unpinned gravity drop onto ground plane should settle with contacts and no tunneling
    engine.reset({0.0f, 0.6f, 0.0f});
    engine.setKinematicBodyMask(0u);
    auto newCfg = engine.config();
    newCfg.gravity = {0.0f, -9.81f, 0.0f};
    SimulationEngine dropEngine(newCfg, {0.0f, 0.6f, 0.0f});
    dropEngine.setWorld(&world);
    for (int f = 0; f < 90; ++f) {
        dropEngine.advance(1.0f / 60.0f);
    }
    expectTrue(!dropEngine.lastContacts().empty(), "Unpinned drop generates world contacts");
    expectTrue(dropEngine.kinematics().comPosition.y > 0.05f, "Unpinned drop settles above floor plane");
}

void testExternalPhysicsDualMode() {
    SimulationConfig cfg{};
    cfg.mode = SimulationMode::ExternalPhysics;
    SimulationEngine engine(cfg, {0.0f, 0.0f, 0.0f});

    auto* pose = engine.addBehavior<MockPoseBehavior>(
        20u, "ExternalPose", static_cast<int>(BehaviorPriority::Reflex));
    pose->setTargetHinge(JointId::RightKnee, degToRad(80.0f), 1.0f);

    auto hostInputs = engine.captureBodyInputs();
    // Shift pelvis slightly in host snapshot to verify engine preserves host transforms verbatim
    hostInputs[toIndex(BodyId::Pelvis)].transform.position.x = 3.25f;

    const ExternalStepOutput out = engine.stepExternal(hostInputs, 1.0f / 60.0f);

    expectNear(engine.rig().bodies[toIndex(BodyId::Pelvis)].transform.position.x,
               3.25f, 1e-5f, "External mode preserves host Pelvis X transform");
    expectTrue(engine.advance(1.0f / 60.0f) == 0, "External mode skips self-owned advance()");

    Vec3 netTorque = Vec3::zero();
    for (const auto& w : out.wrenches) {
        netTorque += w.torque;
    }
    expectTrue(netTorque.length() < 1e-3f, "External mode torques satisfy Newton's 3rd law");
    expectTrue(out.wrenches[toIndex(BodyId::RightShin)].torque.x > 10.0f,
               "External mode applies positive +X flexion torque to RightShin");
    expectTrue(out.wrenches[toIndex(BodyId::RightThigh)].torque.x < -10.0f,
               "External mode applies equal opposite -X torque to RightThigh");
    expectNear(out.actuators[toIndex(JointId::RightKnee)].targetAngle, degToRad(80.0f), 1e-4f,
               "External mode exports blended actuator target angle");
}

}  // namespace

int main() {
    testFixedRateAccumulatorAndBoundedDt();
    testActuatorPriorityBlendingAndEvents();
    testSelfOwnedPhysicsLoop();
    testExternalPhysicsDualMode();

    if (gFailures == 0) {
        std::cout << "All Kinesis simulation loop & dual-mode tests passed.\n";
        return 0;
    }
    std::cerr << gFailures << " test(s) failed.\n";
    return 1;
}
