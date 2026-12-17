#pragma once

#include "kinesis/behaviors/balance_behaviors.hpp"
#include "kinesis/behaviors/fall_reflex_behaviors.hpp"
#include "kinesis/behaviors/perturbation_behaviors.hpp"
#include "kinesis/sim/simulation_engine.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace kinesis {

/// Parameterized message used to activate, deactivate, or configure any behavior.
struct BehaviorCommand {
    std::uint32_t behaviorId{0};   ///< Non-zero ID takes precedence over behaviorName
    std::string behaviorName{};
    bool hasActivate{false};
    bool activate{true};

    std::vector<std::pair<std::string, Real>> realParams{};
    std::vector<std::pair<std::string, Vec3>> vec3Params{};
    std::vector<std::pair<std::string, bool>> boolParams{};

    BehaviorCommand& setActive(bool value) {
        hasActivate = true;
        activate = value;
        return *this;
    }

    BehaviorCommand& setReal(std::string key, Real value) {
        realParams.emplace_back(std::move(key), value);
        return *this;
    }

    BehaviorCommand& setVec3(std::string key, const Vec3& value) {
        vec3Params.emplace_back(std::move(key), value);
        return *this;
    }

    BehaviorCommand& setBool(std::string key, bool value) {
        boolParams.emplace_back(std::move(key), value);
        return *this;
    }
};

/// Dispatches parameterized BehaviorCommands onto a SimulationEngine.
class CommandBus {
public:
    static bool dispatch(SimulationEngine& engine, const BehaviorCommand& cmd);
};

/// Pointers to the complete default behavior suite installed on a character engine.
struct StandardBehaviorSet {
    BalanceBehavior* balance{nullptr};
    FallReflexBehavior* fallReflex{nullptr};
    HitReactionBehavior* hitReaction{nullptr};
    BlastResponseBehavior* blastResponse{nullptr};
    GrabBehavior* grab{nullptr};
    PanicFireBehavior* panicFire{nullptr};
    InjuryRelaxBehavior* injuryRelax{nullptr};
};

/// High-level composite game tasks built exclusively over rig impulses and BehaviorCommands.
class TaskDispatcher {
public:
    /// Installs all 7 original Kinesis behaviors (Balance, FallReflex, InjuryRelax active on start).
    static StandardBehaviorSet registerStandardBehaviors(SimulationEngine& engine);

    /// Bullet/shot reaction: localized impulse + directional flinch + optional injured-limb softening.
    static void dispatchShotReaction(
        SimulationEngine& engine,
        BodyId hitBody,
        const Vec3& worldImpulse,
        const Vec3& worldHitPoint,
        Real flinchIntensity = 1.0f,
        Real limbInjuryScale = 0.65f);

    /// Heavy melee hit: strong localized impulse + extended flinch + brief global shock softening.
    static void dispatchMeleeHit(
        SimulationEngine& engine,
        BodyId hitBody,
        const Vec3& worldImpulse,
        const Vec3& worldHitPoint,
        Real stunIntensity = 1.35f);

    /// Explosion blast: distance-attenuated radial impulses + shielding reflex + post-blast softening.
    static void dispatchExplosion(
        SimulationEngine& engine,
        const Vec3& blastOrigin,
        Real peakTotalImpulse = 260.0f,
        Real blastRadius = 6.0f);
};

}  // namespace kinesis
