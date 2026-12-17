#pragma once

#include "kinesis/math/types.hpp"
#include "kinesis/rig/rig_types.hpp"

#include <cstdint>
#include <vector>

namespace kinesis {

using MaterialId = std::uint16_t;

enum class DefaultMaterial : MaterialId {
    Concrete = 0,
    Wood     = 1,
    Metal    = 2,
    Grass    = 3,
    Ice      = 4,
    Rubber   = 5,
    Skin     = 6
};

struct SurfaceMaterial {
    Real friction{0.7f};
    Real restitution{0.1f};
};

class SurfaceMaterialTable {
public:
    SurfaceMaterialTable();

    MaterialId addMaterial(const SurfaceMaterial& mat);
    void setMaterial(MaterialId id, const SurfaceMaterial& mat);
    SurfaceMaterial get(MaterialId id) const noexcept;

    /// Combines character limb material with a world surface material.
    static SurfaceMaterial combine(const SurfaceMaterial& a, const SurfaceMaterial& b) noexcept;

private:
    std::vector<SurfaceMaterial> materials_;
};

struct Triangle {
    Vec3 v0{Vec3::zero()};
    Vec3 v1{Vec3::zero()};
    Vec3 v2{Vec3::zero()};
    Vec3 normal{Vec3::unitY()};
    MaterialId materialId{static_cast<MaterialId>(DefaultMaterial::Concrete)};

    static Triangle create(
        const Vec3& a,
        const Vec3& b,
        const Vec3& c,
        MaterialId matId = static_cast<MaterialId>(DefaultMaterial::Concrete)) noexcept;

    Aabb computeAabb() const noexcept;
    Vec3 centroid() const noexcept { return (v0 + v1 + v2) * (1.0f / 3.0f); }
};

struct RaycastHit {
    bool hit{false};
    Real distance{0.0f};
    Vec3 point{Vec3::zero()};
    Vec3 normal{Vec3::unitY()};
    MaterialId materialId{static_cast<MaterialId>(DefaultMaterial::Concrete)};
};

/// Static triangle mesh accelerated with a flat binary BVH.
class TriangleMeshBvh {
public:
    void clear();
    void build(std::vector<Triangle> triangles);

    bool empty() const noexcept { return triangles_.empty(); }
    std::size_t triangleCount() const noexcept { return triangles_.size(); }
    const std::vector<Triangle>& triangles() const noexcept { return triangles_; }

    /// Appends indices of triangles whose AABBs overlap queryBox.
    void queryAabb(const Aabb& queryBox, std::vector<std::uint32_t>& outTriIndices) const;

    /// Finds the closest ray hit within [0, maxDist].
    bool raycast(const Vec3& origin, const Vec3& unitDir, Real maxDist, RaycastHit& outHit) const noexcept;

private:
    struct Node {
        Aabb bounds{};
        std::uint32_t leftFirst{0};   ///< Leaf: start index in triIndices_; Internal: left child index
        std::uint32_t rightChild{0};  ///< Internal: right child index
        std::uint32_t triCount{0};    ///< > 0 indicates leaf node
    };

    std::uint32_t buildRecursive(std::uint32_t start, std::uint32_t count);

    std::vector<Triangle> triangles_;
    std::vector<std::uint32_t> triIndices_;
    std::vector<Node> nodes_;
};

/// Half-space plane: points p with dot(normal, p) <= offset are solid.
struct PlaneObstacle {
    Vec3 normal{Vec3::unitY()};
    Real offset{0.0f};
    MaterialId materialId{static_cast<MaterialId>(DefaultMaterial::Concrete)};
};

struct SphereObstacle {
    Vec3 center{Vec3::zero()};
    Real radius{0.5f};
    MaterialId materialId{static_cast<MaterialId>(DefaultMaterial::Concrete)};
};

struct BoxObstacle {
    Transform transform{Transform::identity()};
    Vec3 halfExtents{0.5f, 0.5f, 0.5f};
    MaterialId materialId{static_cast<MaterialId>(DefaultMaterial::Concrete)};
};

struct ContactPoint {
    BodyId body{BodyId::Pelvis};
    Vec3 position{Vec3::zero()};  ///< World-space contact point on body surface
    Vec3 normal{Vec3::unitY()};   ///< Unit normal pointing from world obstacle toward body
    Real penetration{0.0f};       ///< Positive overlap depth (meters)
    Real friction{0.7f};
    Real restitution{0.1f};
    BodyId other{BodyId::Count};  ///< Count denotes static world geometry.
};

class CollisionWorld {
public:
    CollisionWorld() = default;

    SurfaceMaterialTable& materials() noexcept { return materials_; }
    const SurfaceMaterialTable& materials() const noexcept { return materials_; }

    void setCharacterMaterial(MaterialId id) noexcept { characterMaterial_ = id; }
    MaterialId characterMaterial() const noexcept { return characterMaterial_; }

    void addPlane(const PlaneObstacle& plane) { planes_.push_back(plane); }
    void addSphere(const SphereObstacle& sphere) { spheres_.push_back(sphere); }
    void addBox(const BoxObstacle& box) { boxes_.push_back(box); }
    void addMesh(TriangleMeshBvh mesh) { meshes_.push_back(std::move(mesh)); }

    void clearObstacles();

    /// Generates world and non-adjacent body contacts for a humanoid rig.
    void generateRigContacts(const HumanoidRig& rig, std::vector<ContactPoint>& outContacts) const;

    /// Raycasts against all planes, spheres, boxes, and BVH triangle meshes in the world.
    bool raycast(const Vec3& origin, const Vec3& direction, Real maxDist, RaycastHit& outHit) const noexcept;

private:
    void addContactDeduplicated(const ContactPoint& candidate, std::vector<ContactPoint>& outContacts) const;

    void testCapsuleAgainstPlane(
        BodyId bodyId,
        const CapsuleSegment& cap,
        const PlaneObstacle& plane,
        std::vector<ContactPoint>& outContacts) const;

    void testCapsuleAgainstSphere(
        BodyId bodyId,
        const CapsuleSegment& cap,
        const SphereObstacle& sphere,
        std::vector<ContactPoint>& outContacts) const;

    void testCapsuleAgainstBox(
        BodyId bodyId,
        const CapsuleSegment& cap,
        const BoxObstacle& box,
        std::vector<ContactPoint>& outContacts) const;

    void testCapsuleAgainstMesh(
        BodyId bodyId,
        const CapsuleSegment& cap,
        const TriangleMeshBvh& mesh,
        std::vector<ContactPoint>& outContacts,
        std::vector<std::uint32_t>& scratchIndices) const;

    SurfaceMaterialTable materials_{};
    MaterialId characterMaterial_{static_cast<MaterialId>(DefaultMaterial::Skin)};

    std::vector<PlaneObstacle> planes_;
    std::vector<SphereObstacle> spheres_;
    std::vector<BoxObstacle> boxes_;
    std::vector<TriangleMeshBvh> meshes_;
};

}  // namespace kinesis
