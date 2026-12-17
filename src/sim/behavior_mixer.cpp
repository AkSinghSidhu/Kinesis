#include "kinesis/sim/behavior.hpp"

#include <algorithm>

namespace kinesis {

void ActuatorMixer::blend(
    HumanoidRig& rig,
    const std::vector<BehaviorWriteBuffer>& sortedLayers,
    Real globalMuscleScale) noexcept {
    const Real safeGlobal = std::clamp(globalMuscleScale, 0.0f, 1.0f);

    for (std::size_t j = 0; j < kJointCount; ++j) {
        const auto& jd = rig.jointDescs[j];
        auto& act = rig.actuators[j];
        act.resetToDefault(jd);

        Real muscleScale = safeGlobal;

        for (const auto& layer : sortedLayers) {
            const auto& cmd = layer.joints[j];
            const Real w = std::clamp(cmd.weight, 0.0f, 1.0f);

            if (w > kEpsilon) {
                if (cmd.hasTargetRotation && jd.type == JointType::Spherical) {
                    act.targetRotation = Quat::slerp(act.targetRotation, cmd.targetRotation, w);
                }
                if (cmd.hasTargetAngle && jd.type == JointType::Hinge) {
                    act.targetAngle += (cmd.targetAngle - act.targetAngle) * w;
                }
                if (cmd.hasStiffness) {
                    act.stiffness += (cmd.stiffness - act.stiffness) * w;
                }
                if (cmd.hasDamping) {
                    act.damping += (cmd.damping - act.damping) * w;
                }
                if (cmd.hasPassiveStiffness) {
                    act.passiveStiffness += (cmd.passiveStiffness - act.passiveStiffness) * w;
                }
                if (cmd.hasMaxTorque) {
                    act.maxTorque += (cmd.maxTorque - act.maxTorque) * w;
                }
            }

            muscleScale *= std::clamp(layer.muscleScaleFactors[j], 0.0f, 1.0f);
        }

        if (jd.type == JointType::Hinge) {
            act.targetAngle = std::clamp(act.targetAngle, jd.limits.hingeMin, jd.limits.hingeMax);
        } else {
            act.targetRotation = clampSphericalRotation(jd, act.targetRotation);
        }

        act.muscleScale = std::clamp(muscleScale, 0.0f, 1.0f);
        act.enabled = (act.muscleScale > kEpsilon);
    }
}

}  // namespace kinesis
