#include "kinesis/sim/command_bus.hpp"

#include <algorithm>
#include <cmath>

namespace kinesis {

bool CommandBus::dispatch(SimulationEngine& engine, const BehaviorCommand& cmd) {
    Behavior* target = nullptr;
    if (cmd.behaviorId != 0u) {
        target = engine.findBehavior(cmd.behaviorId);
    } else if (!cmd.behaviorName.empty()) {
        target = engine.findBehaviorByName(cmd.behaviorName);
    }
    if (target == nullptr) {
        return false;
    }

    if (cmd.hasActivate) {
        engine.setBehaviorActive(target->id(), cmd.activate);
    }
    for (const auto& [k, v] : cmd.realParams) {
        target->setRealParameter(k, v);
    }
    for (const auto& [k, v] : cmd.vec3Params) {
        target->setVec3Parameter(k, v);
    }
    for (const auto& [k, v] : cmd.boolParams) {
        target->setBoolParameter(k, v);
    }
    return true;
}

StandardBehaviorSet TaskDispatcher::registerStandardBehaviors(SimulationEngine& engine) {
    StandardBehaviorSet set{};
    set.balance = engine.addBehavior<BalanceBehavior>();
    set.fallReflex = engine.addBehavior<FallReflexBehavior>();
    set.hitReaction = engine.addBehavior<HitReactionBehavior>();
    set.blastResponse = engine.addBehavior<BlastResponseBehavior>();
    set.grab = engine.addBehavior<GrabBehavior>();
    set.panicFire = engine.addBehavior<PanicFireBehavior>();
    set.injuryRelax = engine.addBehavior<InjuryRelaxBehavior>();
    return set;
}

void TaskDispatcher::dispatchShotReaction(
    SimulationEngine& engine,
    BodyId hitBody,
    const Vec3& worldImpulse,
    const Vec3& worldHitPoint,
    Real flinchIntensity,
    Real limbInjuryScale) {
    if (engine.mode() == SimulationMode::SelfOwnedPhysics) {
        engine.rig().applyImpulseAtPoint(hitBody, worldImpulse, worldHitPoint);
    }

    if (auto* hit = dynamic_cast<HitReactionBehavior*>(
            engine.findBehavior(static_cast<std::uint32_t>(BehaviorId::HitReaction)))) {
        hit->triggerHit(hitBody, worldImpulse, flinchIntensity, 0.55f);
    }

    const BodyGroup grp = engine.rig().bodyDescs[toIndex(hitBody)].group;
    if (grp == BodyGroup::LeftArm || grp == BodyGroup::RightArm ||
        grp == BodyGroup::LeftLeg || grp == BodyGroup::RightLeg) {
        if (auto* inj = dynamic_cast<InjuryRelaxBehavior*>(
                engine.findBehavior(static_cast<std::uint32_t>(BehaviorId::InjuryRelax)))) {
            inj->setGroupScale(grp, limbInjuryScale);
        }
    }
}

void TaskDispatcher::dispatchMeleeHit(
    SimulationEngine& engine,
    BodyId hitBody,
    const Vec3& worldImpulse,
    const Vec3& worldHitPoint,
    Real stunIntensity) {
    if (engine.mode() == SimulationMode::SelfOwnedPhysics) {
        engine.rig().applyImpulseAtPoint(hitBody, worldImpulse, worldHitPoint);
    }

    if (auto* hit = dynamic_cast<HitReactionBehavior*>(
            engine.findBehavior(static_cast<std::uint32_t>(BehaviorId::HitReaction)))) {
        hit->triggerHit(hitBody, worldImpulse, stunIntensity, 0.85f);
    }

    BehaviorCommand relaxCmd{};
    relaxCmd.behaviorId = static_cast<std::uint32_t>(BehaviorId::InjuryRelax);
    relaxCmd.setReal("global_scale", 0.55f);
    CommandBus::dispatch(engine, relaxCmd);
}

void TaskDispatcher::dispatchExplosion(
    SimulationEngine& engine,
    const Vec3& blastOrigin,
    Real peakTotalImpulse,
    Real blastRadius) {
    const Real safeRadius = std::max(0.5f, blastRadius);

    if (engine.mode() == SimulationMode::SelfOwnedPhysics) {
        const Real invMassSum = 1.0f / std::max(engine.rig().totalMass, 1.0f);
        for (std::size_t i = 0; i < kBodyCount; ++i) {
            const Vec3 pos = engine.rig().bodies[i].transform.position;
            const Vec3 diff = pos - blastOrigin;
            const Real dist = diff.length();
            if (dist > safeRadius) {
                continue;
            }
            const Real atten = 1.0f - (dist / safeRadius);
            const Vec3 dir = diff.normalized({0.0f, 1.0f, 0.0f});
            // Add slight upward loft so radial blasts clear friction smoothly.
            const Vec3 loftDir = (dir + Vec3{0.0f, 0.35f, 0.0f}).normalized();
            const Real massFrac = engine.rig().bodyDescs[i].mass * invMassSum;
            engine.rig().applyImpulseAtPoint(
                static_cast<BodyId>(i),
                loftDir * (peakTotalImpulse * atten * massFrac),
                pos);
        }
    }

    if (auto* blast = dynamic_cast<BlastResponseBehavior*>(
            engine.findBehavior(static_cast<std::uint32_t>(BehaviorId::BlastResponse)))) {
        blast->triggerBlast(blastOrigin, 1.25f, safeRadius, 1.3f);
    }

    BehaviorCommand relaxCmd{};
    relaxCmd.behaviorId = static_cast<std::uint32_t>(BehaviorId::InjuryRelax);
    relaxCmd.setReal("global_scale", 0.45f);
    CommandBus::dispatch(engine, relaxCmd);
}

}  // namespace kinesis
