#include "kinesis/sim/simulation_engine.hpp"

#include <algorithm>
#include <cmath>

namespace kinesis {

SimulationEngine::SimulationEngine(const SimulationConfig& config, const Vec3& worldOrigin)
    : config_(config),
      rig_(HumanoidRig::createDefaultHumanoid(worldOrigin)),
      jointSolver_(config.jointSolverConfig),
      contactSolver_(config.contactSolverConfig) {
    kinematics_ = computeWholeBodyKinematics(rig_, config_.gravity.length());
}

void SimulationEngine::registerBehavior(std::unique_ptr<Behavior> behavior) {
    behaviors_.push_back(std::move(behavior));
    std::stable_sort(
        behaviors_.begin(),
        behaviors_.end(),
        [](const std::unique_ptr<Behavior>& a, const std::unique_ptr<Behavior>& b) {
            return a->priority() < b->priority();
        });
    layerBuffers_.resize(behaviors_.size());
}

Behavior* SimulationEngine::findBehavior(std::uint32_t id) noexcept {
    for (auto& b : behaviors_) {
        if (b->id() == id) {
            return b.get();
        }
    }
    return nullptr;
}

const Behavior* SimulationEngine::findBehavior(std::uint32_t id) const noexcept {
    for (const auto& b : behaviors_) {
        if (b->id() == id) {
            return b.get();
        }
    }
    return nullptr;
}

Behavior* SimulationEngine::findBehaviorByName(std::string_view name) noexcept {
    for (auto& b : behaviors_) {
        if (std::string_view{b->name()} == name) {
            return b.get();
        }
    }
    return nullptr;
}

const Behavior* SimulationEngine::findBehaviorByName(std::string_view name) const noexcept {
    for (const auto& b : behaviors_) {
        if (std::string_view{b->name()} == name) {
            return b.get();
        }
    }
    return nullptr;
}

bool SimulationEngine::setBehaviorActive(std::uint32_t id, bool active) {
    Behavior* b = findBehavior(id);
    if (b == nullptr) {
        return false;
    }
    const bool wasActive = b->isActive();
    b->setActive(active);
    if (wasActive != active) {
        events_.emit(
            active ? EventType::BehaviorActivated : EventType::BehaviorDeactivated,
            id,
            simTime_,
            BodyId::Pelvis,
            active ? 1.0f : 0.0f,
            kinematics_.comPosition,
            b->name());
    }
    return true;
}

void SimulationEngine::reset(const Vec3& worldOrigin, const Quat& worldHeading) {
    rig_.resetPose(worldOrigin, worldHeading);
    rig_.resetActuators();
    for (auto& b : behaviors_) {
        b->reset();
    }
    events_.clear();
    lastContacts_.clear();
    accumulator_ = 0.0f;
    simTime_ = 0.0f;
    dead_ = false;
    globalMuscleScale_ = 1.0f;
    kinematics_ = computeWholeBodyKinematics(rig_, config_.gravity.length());
}

void SimulationEngine::runBehaviorsAndMix(Real dt) {
    if (dead_) {
        rig_.resetActuators();
        for (auto& actuator : rig_.actuators) {
            actuator.enabled = false;
            actuator.muscleScale = 0.0f;
            actuator.passiveStiffness = 0.0f;
            // Resist relative spin without pulling the joint back to its bind pose.
            actuator.passiveDamping = 0.6f * actuator.damping;
        }
        return;
    }
    const BehaviorContext ctx{
        rig_,
        kinematics_,
        world_,
        events_,
        dt,
        simTime_,
        config_.gravity
    };

    layerBuffers_.resize(behaviors_.size());
    std::size_t activeCount = 0;

    for (const auto& behavior : behaviors_) {
        if (!behavior->isActive()) {
            continue;
        }
        auto& buf = layerBuffers_[activeCount++];
        buf.clear(behavior->priority());
        behavior->update(ctx, buf);
    }

    // ActuatorMixer expects only active layers; temporarily shrink via local copy if sparse.
    if (activeCount == layerBuffers_.size()) {
        ActuatorMixer::blend(rig_, layerBuffers_, globalMuscleScale_);
    } else {
        std::vector<BehaviorWriteBuffer> activeLayers(
            layerBuffers_.begin(),
            layerBuffers_.begin() + static_cast<std::ptrdiff_t>(activeCount));
        ActuatorMixer::blend(rig_, activeLayers, globalMuscleScale_);
    }
}

void SimulationEngine::executeFixedStep(bool clearEvents) {
    if (clearEvents) {
        events_.clear();
    }

    const Real stepDt = fixedDt();
    const Real gMag = config_.gravity.length();
    kinematics_ = computeWholeBodyKinematics(rig_, gMag);

    runBehaviorsAndMix(stepDt);

    const int substeps = std::max(1, config_.physicsSubsteps);
    const Real subDt = stepDt / static_cast<Real>(substeps);

    for (int s = 0; s < substeps; ++s) {
        static const CollisionWorld emptyWorld;
        contactSolver_.stepWorld(rig_, world_ ? *world_ : emptyWorld, jointSolver_,
                                 config_.gravity, subDt, lastContacts_, kinematicBodyMask_);
    }

    simTime_ += stepDt;
    kinematics_ = computeWholeBodyKinematics(rig_, gMag);
}

void SimulationEngine::stepFixed() {
    if (config_.mode != SimulationMode::SelfOwnedPhysics) {
        return;
    }
    executeFixedStep(true);
}

int SimulationEngine::advance(Real frameDt) {
    if (config_.mode != SimulationMode::SelfOwnedPhysics) {
        return 0;
    }

    events_.clear();
    const Real clampedDt = std::clamp(frameDt, 0.0f, std::max(0.0f, config_.maxFrameDt));
    accumulator_ += clampedDt;

    const Real stepDt = fixedDt();
    int stepsRun = 0;
    const int maxSteps = std::max(1, static_cast<int>(std::ceil(config_.maxFrameDt / stepDt)) + 1);

    while (accumulator_ + 1.0e-6f >= stepDt && stepsRun < maxSteps) {
        accumulator_ = std::max(0.0f, accumulator_ - stepDt);
        executeFixedStep(false);
        ++stepsRun;
    }

    return stepsRun;
}

void SimulationEngine::syncExternalState(
    const std::array<ExternalBodyInput, kBodyCount>& inputs) noexcept {
    for (std::size_t i = 0; i < kBodyCount; ++i) {
        auto& body = rig_.bodies[i];
        body.transform = inputs[i].transform;
        body.linearVelocity = inputs[i].linearVelocity;
        body.angularVelocity = inputs[i].angularVelocity;
        body.inContact = inputs[i].inContact;
        body.contactNormal = inputs[i].contactNormal;
        body.contactPoint = inputs[i].contactPoint;
        body.forceAccum = Vec3::zero();
        body.torqueAccum = Vec3::zero();
        body.updateWorldInertia(rig_.bodyDescs[i]);
    }
    kinematics_ = computeWholeBodyKinematics(rig_, config_.gravity.length());
}

ExternalStepOutput SimulationEngine::stepExternal(
    const std::array<ExternalBodyInput, kBodyCount>& inputs,
    Real dt) {
    events_.clear();
    const Real clampedDt = std::clamp(dt, 0.0f, std::max(0.0f, config_.maxFrameDt));
    syncExternalState(inputs);

    const Real evalDt = (clampedDt > 1.0e-5f) ? clampedDt : fixedDt();
    runBehaviorsAndMix(evalDt);

    ExternalStepOutput output{};
    output.wrenches = computeExternalJointTorques(rig_, evalDt);
    output.actuators = rig_.actuators;

    simTime_ += clampedDt;
    return output;
}

std::array<ExternalBodyInput, kBodyCount> SimulationEngine::captureBodyInputs() const noexcept {
    std::array<ExternalBodyInput, kBodyCount> out{};
    for (std::size_t i = 0; i < kBodyCount; ++i) {
        const auto& b = rig_.bodies[i];
        out[i] = {
            b.transform,
            b.linearVelocity,
            b.angularVelocity,
            b.inContact,
            b.contactNormal,
            b.contactPoint
        };
    }
    return out;
}

}  // namespace kinesis
