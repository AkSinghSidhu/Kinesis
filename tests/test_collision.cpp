#include "kinesis/physics/contact_solver.hpp"
#include "kinesis/world/collision.hpp"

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

TriangleMeshBvh buildFloorAndStairMesh(MaterialId matId) {
    std::vector<Triangle> tris;
    // Large tiled ground plane at Y = 0 spanning [-8, 8] x [-8, 8] (64 quads = 128 triangles)
    const int grid = 8;
    const Real step = 2.0f;
    for (int ix = -grid / 2; ix < grid / 2; ++ix) {
        for (int iz = -grid / 2; iz < grid / 2; ++iz) {
            const Real x0 = static_cast<Real>(ix) * step;
            const Real x1 = x0 + step;
            const Real z0 = static_cast<Real>(iz) * step;
            const Real z1 = z0 + step;
            tris.push_back(Triangle::create({x0, 0.0f, z0}, {x0, 0.0f, z1}, {x1, 0.0f, z1}, matId));
            tris.push_back(Triangle::create({x0, 0.0f, z0}, {x1, 0.0f, z1}, {x1, 0.0f, z0}, matId));
        }
    }

    // Add a raised platform step at Z in [2, 4], Y = 0.25
    tris.push_back(Triangle::create({-2.0f, 0.25f, 2.0f}, {-2.0f, 0.25f, 4.0f}, {2.0f, 0.25f, 4.0f}, matId));
    tris.push_back(Triangle::create({-2.0f, 0.25f, 2.0f}, { 2.0f, 0.25f, 4.0f}, {2.0f, 0.25f, 2.0f}, matId));

    TriangleMeshBvh bvh;
    bvh.build(std::move(tris));
    return bvh;
}

void testBvhQueryAndRaycast() {
    const auto concrete = static_cast<MaterialId>(DefaultMaterial::Concrete);
    CollisionWorld world;
    world.addMesh(buildFloorAndStairMesh(concrete));
    world.addBox({{{0.0f, 0.5f, -3.0f}, Quat::identity()}, {0.5f, 0.5f, 0.5f},
                  static_cast<MaterialId>(DefaultMaterial::Wood)});
    world.addSphere({{3.0f, 1.0f, 0.0f}, 0.5f, static_cast<MaterialId>(DefaultMaterial::Metal)});

    // Ray down onto ground mesh
    RaycastHit hit{};
    expectTrue(world.raycast({0.25f, 2.0f, 0.25f}, {0.0f, -1.0f, 0.0f}, 5.0f, hit), "Raycast hits BVH floor");
    expectNear(hit.distance, 2.0f, 1e-4f, "BVH floor raycast distance == 2.0");
    expectNear(hit.normal.y, 1.0f, 1e-4f, "BVH floor normal +Y");

    // Ray down onto raised stair mesh
    expectTrue(world.raycast({0.0f, 2.0f, 3.0f}, {0.0f, -1.0f, 0.0f}, 5.0f, hit), "Raycast hits raised stair");
    expectNear(hit.distance, 1.75f, 1e-4f, "Raised stair distance == 1.75");

    // Ray horizontally into box obstacle
    expectTrue(world.raycast({0.0f, 0.5f, 0.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, hit), "Raycast hits OBB");
    expectNear(hit.distance, 2.5f, 1e-4f, "OBB raycast distance == 2.5");
    expectNear(hit.normal.z, 1.0f, 1e-4f, "OBB front normal +Z");

    // Ray into sphere obstacle
    expectTrue(world.raycast({0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, 10.0f, hit), "Raycast hits sphere");
    expectNear(hit.distance, 2.5f, 1e-4f, "Sphere raycast distance == 2.5");
}

void testRagdollDropOntoBvhMeshFloor() {
    CollisionWorld world;
    world.addMesh(buildFloorAndStairMesh(static_cast<MaterialId>(DefaultMaterial::Concrete)));

    HumanoidRig rig = HumanoidRig::createDefaultHumanoid({0.0f, 1.2f, 0.0f});
    for (auto& act : rig.actuators) {
        act.muscleScale = 0.0f;  // Relaxed ragdoll drop
    }

    JointSolver jointSolver;
    ContactSolver contactSolver;
    std::vector<ContactPoint> contacts;

    const Real dt = 1.0f / 180.0f;
    const Vec3 gravity{0.0f, -9.81f, 0.0f};
    for (int s = 0; s < 360; ++s) {  // 2.0 seconds
        contactSolver.stepWorld(rig, world, jointSolver, gravity, dt, contacts);
    }

    // No capsule bottom should tunnel below Y = -0.02 m
    Real minCapsuleY = 100.0f;
    int groundedCount = 0;
    for (std::size_t i = 0; i < kBodyCount; ++i) {
        const Aabb box = rig.bodies[i].worldCapsule(rig.bodyDescs[i]).computeAabb();
        minCapsuleY = std::min(minCapsuleY, box.min.y);
        if (rig.bodies[i].inContact) {
            ++groundedCount;
        }
    }

    expectTrue(minCapsuleY > -0.025f, "No body tunnels through BVH mesh floor");
    expectTrue(groundedCount >= 2, "Multiple body parts report ground contact after collapse");

    const auto kin = computeWholeBodyKinematics(rig);
    expectTrue(kin.comPosition.y > 0.04f && kin.comPosition.y < 0.7f, "Collapsed COM settles above floor");
    expectTrue(kin.comVelocity.length() < 0.5f, "Collapsed ragdoll settles to low velocity");
}

void testSurfaceFrictionAndRestitution() {
    auto simulateSlide = [](DefaultMaterial mat) -> Real {
        CollisionWorld world;
        world.addPlane({Vec3::unitY(), 0.0f, static_cast<MaterialId>(mat)});

        HumanoidRig rig = HumanoidRig::createDefaultHumanoid({0.0f, 0.02f, 0.0f});
        // Give entire rig horizontal forward velocity + slightly flexed posture
        for (auto& b : rig.bodies) {
            b.linearVelocity = {0.0f, 0.0f, 4.0f};
        }

        JointSolver jointSolver;
        ContactSolver contactSolver;
        std::vector<ContactPoint> contacts;

        const Real dt = 1.0f / 180.0f;
        for (int s = 0; s < 180; ++s) {  // 1.0 second
            contactSolver.stepWorld(rig, world, jointSolver, {0.0f, -9.81f, 0.0f}, dt, contacts);
        }
        return computeWholeBodyKinematics(rig).comPosition.z;
    };

    const Real concreteDist = simulateSlide(DefaultMaterial::Concrete);
    const Real iceDist = simulateSlide(DefaultMaterial::Ice);
    expectTrue(iceDist > concreteDist + 0.8f, "Ragdoll slides significantly farther on Ice than Concrete");

    // Restitution test: single-frame rebound velocity on Rubber vs Concrete
    auto simulateBounceSpeed = [](DefaultMaterial mat) -> Real {
        CollisionWorld world;
        world.addPlane({Vec3::unitY(), 0.0f, static_cast<MaterialId>(mat)});
        HumanoidRig rig = HumanoidRig::createDefaultHumanoid({0.0f, 0.0f, 0.0f});
        for (auto& b : rig.bodies) {
            b.linearVelocity = {0.0f, -5.0f, 0.0f};
        }
        std::vector<ContactPoint> contacts;
        world.generateRigContacts(rig, contacts);
        // Push feet slightly into plane to trigger contact
        rig.bodies[toIndex(BodyId::LeftFoot)].transform.position.y -= 0.005f;
        rig.bodies[toIndex(BodyId::RightFoot)].transform.position.y -= 0.005f;
        world.generateRigContacts(rig, contacts);

        ContactSolver contactSolver;
        contactSolver.solveContactVelocities(rig, contacts, 1.0f / 180.0f);
        return rig.bodies[toIndex(BodyId::LeftFoot)].linearVelocity.y;
    };

    const Real rubberBounce = simulateBounceSpeed(DefaultMaterial::Rubber);
    const Real concreteBounce = simulateBounceSpeed(DefaultMaterial::Concrete);
    expectTrue(rubberBounce > concreteBounce + 1.5f, "Rubber produces stronger rebound than Concrete");
}

}  // namespace

int main() {
    testBvhQueryAndRaycast();
    testRagdollDropOntoBvhMeshFloor();
    testSurfaceFrictionAndRestitution();

    if (gFailures == 0) {
        std::cout << "All Kinesis collision & world contact tests passed.\n";
        return 0;
    }
    std::cerr << gFailures << " test(s) failed.\n";
    return 1;
}
