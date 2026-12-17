#include "kinesis/world/collision.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace kinesis {

SurfaceMaterialTable::SurfaceMaterialTable() {
    materials_.resize(7);
    materials_[static_cast<std::size_t>(DefaultMaterial::Concrete)] = {0.85f, 0.08f};
    materials_[static_cast<std::size_t>(DefaultMaterial::Wood)]     = {0.65f, 0.15f};
    materials_[static_cast<std::size_t>(DefaultMaterial::Metal)]    = {0.45f, 0.20f};
    materials_[static_cast<std::size_t>(DefaultMaterial::Grass)]    = {0.75f, 0.04f};
    materials_[static_cast<std::size_t>(DefaultMaterial::Ice)]      = {0.06f, 0.05f};
    materials_[static_cast<std::size_t>(DefaultMaterial::Rubber)]   = {1.05f, 0.65f};
    materials_[static_cast<std::size_t>(DefaultMaterial::Skin)]     = {0.75f, 0.05f};
}

MaterialId SurfaceMaterialTable::addMaterial(const SurfaceMaterial& mat) {
    const auto id = static_cast<MaterialId>(materials_.size());
    materials_.push_back(mat);
    return id;
}

void SurfaceMaterialTable::setMaterial(MaterialId id, const SurfaceMaterial& mat) {
    if (id >= materials_.size()) {
        materials_.resize(static_cast<std::size_t>(id) + 1u);
    }
    materials_[id] = mat;
}

SurfaceMaterial SurfaceMaterialTable::get(MaterialId id) const noexcept {
    if (id < materials_.size()) {
        return materials_[id];
    }
    return {0.7f, 0.1f};
}

SurfaceMaterial SurfaceMaterialTable::combine(const SurfaceMaterial& a, const SurfaceMaterial& b) noexcept {
    return {
        std::sqrt(std::max(0.0f, a.friction) * std::max(0.0f, b.friction)),
        std::max(a.restitution, b.restitution)
    };
}

Triangle Triangle::create(const Vec3& a, const Vec3& b, const Vec3& c, MaterialId matId) noexcept {
    Triangle t{};
    t.v0 = a;
    t.v1 = b;
    t.v2 = c;
    t.normal = cross(b - a, c - a).normalized(Vec3::unitY());
    t.materialId = matId;
    return t;
}

Aabb Triangle::computeAabb() const noexcept {
    Aabb box{};
    box.expand(v0);
    box.expand(v1);
    box.expand(v2);
    return box;
}

namespace {

constexpr std::uint32_t kBvhLeafThreshold = 4;

Vec3 safeInvDir(const Vec3& dir) noexcept {
    auto inv = [](Real v) noexcept -> Real {
        if (std::abs(v) < 1.0e-8f) {
            return (v >= 0.0f) ? 1.0e30f : -1.0e30f;
        }
        return 1.0f / v;
    };
    return {inv(dir.x), inv(dir.y), inv(dir.z)};
}

bool rayIntersectsAabb(
    const Vec3& origin,
    const Vec3& invDir,
    const Aabb& box,
    Real maxDist,
    Real& outTMin) noexcept {
    Real tmin = 0.0f;
    Real tmax = maxDist;

    for (int axis = 0; axis < 3; ++axis) {
        Real t0 = (box.min[axis] - origin[axis]) * invDir[axis];
        Real t1 = (box.max[axis] - origin[axis]) * invDir[axis];
        if (t0 > t1) {
            std::swap(t0, t1);
        }
        tmin = std::max(tmin, t0);
        tmax = std::min(tmax, t1);
        if (tmax < tmin) {
            return false;
        }
    }
    outTMin = tmin;
    return true;
}

bool rayIntersectsTriangle(
    const Vec3& origin,
    const Vec3& dir,
    const Triangle& tri,
    Real maxDist,
    Real& outT) noexcept {
    const Vec3 e1 = tri.v1 - tri.v0;
    const Vec3 e2 = tri.v2 - tri.v0;
    const Vec3 pvec = cross(dir, e2);
    const Real det = dot(e1, pvec);
    if (std::abs(det) < 1.0e-7f) {
        return false;
    }
    const Real invDet = 1.0f / det;
    const Vec3 tvec = origin - tri.v0;
    const Real u = dot(tvec, pvec) * invDet;
    if (u < 0.0f || u > 1.0f) {
        return false;
    }
    const Vec3 qvec = cross(tvec, e1);
    const Real v = dot(dir, qvec) * invDet;
    if (v < 0.0f || (u + v) > 1.0f) {
        return false;
    }
    const Real t = dot(e2, qvec) * invDet;
    if (t >= 0.0f && t <= maxDist) {
        outT = t;
        return true;
    }
    return false;
}

struct PointBoxResult {
    bool hit{false};
    Vec3 localNormal{Vec3::unitY()};
    Vec3 localPoint{Vec3::zero()};
    Real penetration{0.0f};
};

PointBoxResult testPointAgainstLocalBox(
    const Vec3& p,
    Real radius,
    const Vec3& halfExtents) noexcept {
    PointBoxResult res{};
    const Vec3 clamped{
        std::clamp(p.x, -halfExtents.x, halfExtents.x),
        std::clamp(p.y, -halfExtents.y, halfExtents.y),
        std::clamp(p.z, -halfExtents.z, halfExtents.z)
    };
    const Vec3 diff = p - clamped;
    const Real distSq = diff.lengthSq();

    if (distSq > kEpsilon * kEpsilon) {
        if (distSq >= radius * radius) {
            return res;
        }
        const Real dist = std::sqrt(distSq);
        res.hit = true;
        res.localNormal = diff / dist;
        res.penetration = radius - dist;
        res.localPoint = p - res.localNormal * radius;
        return res;
    }

    const Real dx = halfExtents.x - std::abs(p.x);
    const Real dy = halfExtents.y - std::abs(p.y);
    const Real dz = halfExtents.z - std::abs(p.z);

    res.hit = true;
    if (dx <= dy && dx <= dz) {
        const Real s = (p.x >= 0.0f) ? 1.0f : -1.0f;
        res.localNormal = {s, 0.0f, 0.0f};
        res.penetration = dx + radius;
        res.localPoint = {s * halfExtents.x, p.y, p.z};
    } else if (dy <= dz) {
        const Real s = (p.y >= 0.0f) ? 1.0f : -1.0f;
        res.localNormal = {0.0f, s, 0.0f};
        res.penetration = dy + radius;
        res.localPoint = {p.x, s * halfExtents.y, p.z};
    } else {
        const Real s = (p.z >= 0.0f) ? 1.0f : -1.0f;
        res.localNormal = {0.0f, 0.0f, s};
        res.penetration = dz + radius;
        res.localPoint = {p.x, p.y, s * halfExtents.z};
    }
    return res;
}

Real pointBoxDistSq(const Vec3& p, const Vec3& halfExtents) noexcept {
    const Vec3 q{
        std::clamp(p.x, -halfExtents.x, halfExtents.x),
        std::clamp(p.y, -halfExtents.y, halfExtents.y),
        std::clamp(p.z, -halfExtents.z, halfExtents.z)
    };
    return (p - q).lengthSq();
}

}  // namespace

void TriangleMeshBvh::clear() {
    triangles_.clear();
    triIndices_.clear();
    nodes_.clear();
}

void TriangleMeshBvh::build(std::vector<Triangle> triangles) {
    clear();
    triangles_ = std::move(triangles);
    if (triangles_.empty()) {
        return;
    }

    triIndices_.resize(triangles_.size());
    for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(triangles_.size()); ++i) {
        triIndices_[i] = i;
    }

    nodes_.reserve(triangles_.size() * 2u);
    buildRecursive(0u, static_cast<std::uint32_t>(triangles_.size()));
}

std::uint32_t TriangleMeshBvh::buildRecursive(std::uint32_t start, std::uint32_t count) {
    const auto nodeIdx = static_cast<std::uint32_t>(nodes_.size());
    nodes_.push_back(Node{});

    Aabb nodeBounds{};
    Aabb centroidBounds{};
    for (std::uint32_t i = 0; i < count; ++i) {
        const Triangle& tri = triangles_[triIndices_[start + i]];
        nodeBounds.expand(tri.computeAabb());
        centroidBounds.expand(tri.centroid());
    }
    nodes_[nodeIdx].bounds = nodeBounds;

    if (count <= kBvhLeafThreshold) {
        nodes_[nodeIdx].leftFirst = start;
        nodes_[nodeIdx].rightChild = 0u;
        nodes_[nodeIdx].triCount = count;
        return nodeIdx;
    }

    const Vec3 extent = centroidBounds.max - centroidBounds.min;
    int splitAxis = 0;
    if (extent.y > extent.x && extent.y >= extent.z) {
        splitAxis = 1;
    } else if (extent.z > extent.x && extent.z > extent.y) {
        splitAxis = 2;
    }

    if (extent[splitAxis] <= kEpsilon) {
        nodes_[nodeIdx].leftFirst = start;
        nodes_[nodeIdx].rightChild = 0u;
        nodes_[nodeIdx].triCount = count;
        return nodeIdx;
    }

    const std::uint32_t mid = start + count / 2u;
    std::nth_element(
        triIndices_.begin() + start,
        triIndices_.begin() + mid,
        triIndices_.begin() + start + count,
        [&](std::uint32_t lhs, std::uint32_t rhs) {
            return triangles_[lhs].centroid()[splitAxis] < triangles_[rhs].centroid()[splitAxis];
        });

    const std::uint32_t leftIdx = buildRecursive(start, mid - start);
    const std::uint32_t rightIdx = buildRecursive(mid, start + count - mid);

    nodes_[nodeIdx].leftFirst = leftIdx;
    nodes_[nodeIdx].rightChild = rightIdx;
    nodes_[nodeIdx].triCount = 0u;
    return nodeIdx;
}

void TriangleMeshBvh::queryAabb(const Aabb& queryBox, std::vector<std::uint32_t>& outTriIndices) const {
    if (nodes_.empty()) {
        return;
    }

    std::uint32_t stack[64];
    int stackPtr = 0;
    stack[stackPtr++] = 0u;

    while (stackPtr > 0) {
        const Node& node = nodes_[stack[--stackPtr]];
        if (!node.bounds.overlaps(queryBox)) {
            continue;
        }
        if (node.triCount > 0u) {
            for (std::uint32_t i = 0; i < node.triCount; ++i) {
                outTriIndices.push_back(triIndices_[node.leftFirst + i]);
            }
        } else if (stackPtr + 2 <= 64) {
            stack[stackPtr++] = node.rightChild;
            stack[stackPtr++] = node.leftFirst;
        }
    }
}

bool TriangleMeshBvh::raycast(
    const Vec3& origin,
    const Vec3& unitDir,
    Real maxDist,
    RaycastHit& outHit) const noexcept {
    if (nodes_.empty()) {
        return false;
    }

    const Vec3 invDir = safeInvDir(unitDir);
    Real closestT = maxDist;
    bool found = false;

    std::uint32_t stack[64];
    int stackPtr = 0;
    stack[stackPtr++] = 0u;

    while (stackPtr > 0) {
        const Node& node = nodes_[stack[--stackPtr]];
        Real boxT = 0.0f;
        if (!rayIntersectsAabb(origin, invDir, node.bounds, closestT, boxT)) {
            continue;
        }
        if (node.triCount > 0u) {
            for (std::uint32_t i = 0; i < node.triCount; ++i) {
                const Triangle& tri = triangles_[triIndices_[node.leftFirst + i]];
                Real t = 0.0f;
                if (rayIntersectsTriangle(origin, unitDir, tri, closestT, t)) {
                    closestT = t;
                    found = true;
                    outHit.hit = true;
                    outHit.distance = t;
                    outHit.point = origin + unitDir * t;
                    outHit.normal = (dot(tri.normal, unitDir) <= 0.0f) ? tri.normal : -tri.normal;
                    outHit.materialId = tri.materialId;
                }
            }
        } else if (stackPtr + 2 <= 64) {
            Real leftT = 0.0f;
            Real rightT = 0.0f;
            const bool hitLeft = rayIntersectsAabb(origin, invDir, nodes_[node.leftFirst].bounds, closestT, leftT);
            const bool hitRight = rayIntersectsAabb(origin, invDir, nodes_[node.rightChild].bounds, closestT, rightT);
            if (hitLeft && hitRight) {
                if (leftT < rightT) {
                    stack[stackPtr++] = node.rightChild;
                    stack[stackPtr++] = node.leftFirst;
                } else {
                    stack[stackPtr++] = node.leftFirst;
                    stack[stackPtr++] = node.rightChild;
                }
            } else if (hitLeft) {
                stack[stackPtr++] = node.leftFirst;
            } else if (hitRight) {
                stack[stackPtr++] = node.rightChild;
            }
        }
    }

    return found;
}

void CollisionWorld::clearObstacles() {
    planes_.clear();
    spheres_.clear();
    boxes_.clear();
    meshes_.clear();
}

void CollisionWorld::addContactDeduplicated(
    const ContactPoint& candidate,
    std::vector<ContactPoint>& outContacts) const {
    if (candidate.penetration <= 0.0f) {
        return;
    }
    constexpr Real kMergeDistSq = 0.015f * 0.015f;
    for (auto& existing : outContacts) {
        if (existing.body == candidate.body &&
            (existing.position - candidate.position).lengthSq() < kMergeDistSq &&
            dot(existing.normal, candidate.normal) > 0.94f) {
            if (candidate.penetration > existing.penetration) {
                existing = candidate;
            }
            return;
        }
    }
    outContacts.push_back(candidate);
}

void CollisionWorld::testCapsuleAgainstPlane(
    BodyId bodyId,
    const CapsuleSegment& cap,
    const PlaneObstacle& plane,
    std::vector<ContactPoint>& outContacts) const {
    const Vec3 n = plane.normal.normalized(Vec3::unitY());
    const SurfaceMaterial mat = SurfaceMaterialTable::combine(
        materials_.get(characterMaterial_), materials_.get(plane.materialId));

    const Vec3 endpoints[2]{cap.a, cap.b};
    for (const Vec3& p : endpoints) {
        const Real signedDist = dot(n, p) - plane.offset;
        const Real pen = cap.radius - signedDist;
        if (pen > 0.0f) {
            ContactPoint cp{};
            cp.body = bodyId;
            cp.normal = n;
            cp.penetration = pen;
            cp.position = p - n * cap.radius;
            cp.friction = mat.friction;
            cp.restitution = mat.restitution;
            addContactDeduplicated(cp, outContacts);
        }
    }
}

void CollisionWorld::testCapsuleAgainstSphere(
    BodyId bodyId,
    const CapsuleSegment& cap,
    const SphereObstacle& sphere,
    std::vector<ContactPoint>& outContacts) const {
    const Vec3 closest = closestPointOnSegment(sphere.center, cap.a, cap.b);
    const Vec3 diff = closest - sphere.center;
    const Real sumR = cap.radius + sphere.radius;
    const Real distSq = diff.lengthSq();
    if (distSq >= sumR * sumR) {
        return;
    }

    const Real dist = std::sqrt(distSq);
    const Vec3 n = (dist > kEpsilon) ? (diff / dist) : Vec3::unitY();
    const SurfaceMaterial mat = SurfaceMaterialTable::combine(
        materials_.get(characterMaterial_), materials_.get(sphere.materialId));

    ContactPoint cp{};
    cp.body = bodyId;
    cp.normal = n;
    cp.penetration = sumR - dist;
    cp.position = closest - n * cap.radius;
    cp.friction = mat.friction;
    cp.restitution = mat.restitution;
    addContactDeduplicated(cp, outContacts);
}

void CollisionWorld::testCapsuleAgainstBox(
    BodyId bodyId,
    const CapsuleSegment& cap,
    const BoxObstacle& box,
    std::vector<ContactPoint>& outContacts) const {
    const Vec3 localA = box.transform.inverseTransformPoint(cap.a);
    const Vec3 localB = box.transform.inverseTransformPoint(cap.b);
    const SurfaceMaterial mat = SurfaceMaterialTable::combine(
        materials_.get(characterMaterial_), materials_.get(box.materialId));

    auto emitLocal = [&](const PointBoxResult& res) {
        if (!res.hit || res.penetration <= 0.0f) {
            return;
        }
        ContactPoint cp{};
        cp.body = bodyId;
        cp.normal = box.transform.transformVector(res.localNormal).normalized();
        cp.position = box.transform.transformPoint(res.localPoint);
        cp.penetration = res.penetration;
        cp.friction = mat.friction;
        cp.restitution = mat.restitution;
        addContactDeduplicated(cp, outContacts);
    };

    // Test both endpoints for flat-resting stability on box tops/steps.
    emitLocal(testPointAgainstLocalBox(localA, cap.radius, box.halfExtents));
    emitLocal(testPointAgainstLocalBox(localB, cap.radius, box.halfExtents));

    // Golden-section minimization for mid-segment vs box edge/corner contact.
    if ((localB - localA).lengthSq() > kEpsilon * kEpsilon) {
        Real lo = 0.0f;
        Real hi = 1.0f;
        constexpr Real kPhi = 0.61803398875f;
        for (int iter = 0; iter < 12; ++iter) {
            const Real m1 = hi - kPhi * (hi - lo);
            const Real m2 = lo + kPhi * (hi - lo);
            const Real d1 = pointBoxDistSq(lerp(localA, localB, m1), box.halfExtents);
            const Real d2 = pointBoxDistSq(lerp(localA, localB, m2), box.halfExtents);
            if (d1 < d2) {
                hi = m2;
            } else {
                lo = m1;
            }
        }
        const Real tBest = 0.5f * (lo + hi);
        if (tBest > 0.04f && tBest < 0.96f) {
            emitLocal(testPointAgainstLocalBox(lerp(localA, localB, tBest), cap.radius, box.halfExtents));
        }
    }
}

void CollisionWorld::testCapsuleAgainstMesh(
    BodyId bodyId,
    const CapsuleSegment& cap,
    const TriangleMeshBvh& mesh,
    std::vector<ContactPoint>& outContacts,
    std::vector<std::uint32_t>& scratchIndices) const {
    if (mesh.empty()) {
        return;
    }

    scratchIndices.clear();
    mesh.queryAabb(cap.computeAabb(), scratchIndices);
    if (scratchIndices.empty()) {
        return;
    }

    const Vec3 capMid = (cap.a + cap.b) * 0.5f;
    const Real rSq = cap.radius * cap.radius;
    const SurfaceMaterial charMat = materials_.get(characterMaterial_);
    const auto& tris = mesh.triangles();

    auto emitPointTri = [&](const Vec3& segPt, const Vec3& triPt, const Triangle& tri) {
        const Vec3 diff = segPt - triPt;
        const Real distSq = diff.lengthSq();
        if (distSq >= rSq) {
            return;
        }

        Vec3 n = tri.normal;
        Real pen = 0.0f;
        if (distSq > 1.0e-10f) {
            const Real dist = std::sqrt(distSq);
            n = diff / dist;
            pen = cap.radius - dist;
        } else {
            pen = cap.radius;
        }

        // Keep thin single-sided mesh floors pushing outward along +tri.normal when capsule approaches from front.
        if (dot(n, tri.normal) < 0.0f && dot(capMid - tri.v0, tri.normal) >= -cap.radius * 0.5f) {
            n = tri.normal;
            const Real planeDist = dot(segPt - tri.v0, tri.normal);
            pen = cap.radius - planeDist;
        }

        if (pen <= 0.0f) {
            return;
        }

        const SurfaceMaterial mat = SurfaceMaterialTable::combine(charMat, materials_.get(tri.materialId));
        ContactPoint cp{};
        cp.body = bodyId;
        cp.normal = n;
        cp.penetration = pen;
        cp.position = segPt - n * cap.radius;
        cp.friction = mat.friction;
        cp.restitution = mat.restitution;
        addContactDeduplicated(cp, outContacts);
    };

    for (std::uint32_t triIdx : scratchIndices) {
        const Triangle& tri = tris[triIdx];

        // 1. Endpoint contacts (ensures stable dual-point support on floors/ramps).
        emitPointTri(cap.a, closestPointOnTriangle(cap.a, tri.v0, tri.v1, tri.v2), tri);
        emitPointTri(cap.b, closestPointOnTriangle(cap.b, tri.v0, tri.v1, tri.v2), tri);

        // 2. Mid-segment vs triangle plane intersection.
        const Real dA = dot(cap.a - tri.v0, tri.normal);
        const Real dB = dot(cap.b - tri.v0, tri.normal);
        if (dA * dB <= 0.0f && std::abs(dA - dB) > kEpsilon) {
            const Real t = dA / (dA - dB);
            if (t > 0.03f && t < 0.97f) {
                const Vec3 planeHit = lerp(cap.a, cap.b, t);
                const Vec3 triPt = closestPointOnTriangle(planeHit, tri.v0, tri.v1, tri.v2);
                if ((planeHit - triPt).lengthSq() < rSq) {
                    emitPointTri(planeHit, triPt, tri);
                }
            }
        }

        // 3. Mid-segment vs triangle edges (handles stair nosings & ridges).
        const Vec3 edges[3][2]{{tri.v0, tri.v1}, {tri.v1, tri.v2}, {tri.v2, tri.v0}};
        for (const auto& edge : edges) {
            const SegmentClosestResult sr = closestPointsSegmentSegment(cap.a, cap.b, edge[0], edge[1]);
            if (sr.paramS > 0.03f && sr.paramS < 0.97f && sr.distanceSq < rSq) {
                emitPointTri(sr.pointOnA, sr.pointOnB, tri);
            }
        }
    }
}

void CollisionWorld::generateRigContacts(
    const HumanoidRig& rig,
    std::vector<ContactPoint>& outContacts) const {
    outContacts.clear();
    std::vector<std::uint32_t> scratchIndices;
    scratchIndices.reserve(32);

    for (std::size_t i = 0; i < kBodyCount; ++i) {
        const auto bodyId = static_cast<BodyId>(i);
        const CapsuleSegment cap = rig.bodies[i].worldCapsule(rig.bodyDescs[i]);

        for (const auto& plane : planes_) {
            testCapsuleAgainstPlane(bodyId, cap, plane, outContacts);
        }
        for (const auto& sphere : spheres_) {
            testCapsuleAgainstSphere(bodyId, cap, sphere, outContacts);
        }
        for (const auto& box : boxes_) {
            testCapsuleAgainstBox(bodyId, cap, box, outContacts);
        }
        for (const auto& mesh : meshes_) {
            testCapsuleAgainstMesh(bodyId, cap, mesh, outContacts, scratchIndices);
        }
    }

    // Append pairs separately so world contact deduplication cannot merge them.
    std::array<CapsuleSegment, kBodyCount> caps;
    std::array<Aabb, kBodyCount> bounds;
    for (std::size_t i = 0; i < kBodyCount; ++i) {
        const auto& a = rig.bodyDescs[i];
        caps[i] = rig.bodies[i].worldCapsule(a);
        bounds[i] = caps[i].computeAabb();
        for (std::size_t j = 0; j < i; ++j) {
            const auto& b = rig.bodyDescs[j];
            if (a.parentIndex == int(j) || b.parentIndex == int(i) || !bounds[i].overlaps(bounds[j]))
                continue;
            const auto hit = closestPointsSegmentSegment(caps[i].a, caps[i].b, caps[j].a, caps[j].b);
            const Real radius = a.radius + b.radius;
            if (hit.distanceSq >= radius * radius) continue;

            // Overlapping volumes in the authored torso must not push the rest pose apart.
            const auto rest = closestPointsSegmentSegment(
                a.refWorldTransform.transformPoint(a.capsuleLocalA),
                a.refWorldTransform.transformPoint(a.capsuleLocalB),
                b.refWorldTransform.transformPoint(b.capsuleLocalA),
                b.refWorldTransform.transformPoint(b.capsuleLocalB));
            if (rest.distanceSq < radius * radius) continue;
            const Vec3 fallback = (rig.bodies[i].transform.position -
                                   rig.bodies[j].transform.position).normalized(Vec3::unitX());
            const Vec3 normal = (hit.pointOnA - hit.pointOnB).normalized(fallback);
            const Vec3 point = (hit.pointOnA + hit.pointOnB + normal * (b.radius - a.radius)) * 0.5f;
            outContacts.push_back({a.id, point, normal, radius - std::sqrt(hit.distanceSq),
                                   0.3f, 0.0f, b.id});
        }
    }
}

bool CollisionWorld::raycast(
    const Vec3& origin,
    const Vec3& direction,
    Real maxDist,
    RaycastHit& outHit) const noexcept {
    const Vec3 unitDir = direction.normalized();
    if (unitDir.lengthSq() <= kEpsilon * kEpsilon || maxDist <= 0.0f) {
        outHit = RaycastHit{};
        return false;
    }

    Real bestT = maxDist;
    bool hitAny = false;
    RaycastHit best{};

    // Planes
    for (const auto& plane : planes_) {
        const Vec3 n = plane.normal.normalized(Vec3::unitY());
        const Real denom = dot(n, unitDir);
        if (denom < -kEpsilon) {
            const Real t = (plane.offset - dot(n, origin)) / denom;
            if (t >= 0.0f && t <= bestT) {
                bestT = t;
                hitAny = true;
                best.hit = true;
                best.distance = t;
                best.point = origin + unitDir * t;
                best.normal = n;
                best.materialId = plane.materialId;
            }
        }
    }

    // Spheres
    for (const auto& sphere : spheres_) {
        const Vec3 oc = origin - sphere.center;
        const Real b = dot(oc, unitDir);
        const Real c = oc.lengthSq() - sphere.radius * sphere.radius;
        const Real disc = b * b - c;
        if (disc >= 0.0f) {
            const Real t = -b - std::sqrt(disc);
            if (t >= 0.0f && t <= bestT) {
                bestT = t;
                hitAny = true;
                best.hit = true;
                best.distance = t;
                best.point = origin + unitDir * t;
                best.normal = (best.point - sphere.center).normalized(Vec3::unitY());
                best.materialId = sphere.materialId;
            }
        }
    }

    // Oriented Boxes
    for (const auto& box : boxes_) {
        const Vec3 localO = box.transform.inverseTransformPoint(origin);
        const Vec3 localD = box.transform.inverseTransformVector(unitDir);
        const Vec3 invD = safeInvDir(localD);

        Real tmin = 0.0f;
        Real tmax = bestT;
        int hitAxis = -1;
        Real hitSign = 1.0f;

        bool valid = true;
        for (int axis = 0; axis < 3; ++axis) {
            Real t0 = (-box.halfExtents[axis] - localO[axis]) * invD[axis];
            Real t1 = ( box.halfExtents[axis] - localO[axis]) * invD[axis];
            Real sign0 = -1.0f;
            if (t0 > t1) {
                std::swap(t0, t1);
                sign0 = 1.0f;
            }
            if (t0 > tmin) {
                tmin = t0;
                hitAxis = axis;
                hitSign = sign0;
            }
            tmax = std::min(tmax, t1);
            if (tmax < tmin) {
                valid = false;
                break;
            }
        }

        if (valid && hitAxis >= 0 && tmin >= 0.0f && tmin <= bestT) {
            bestT = tmin;
            hitAny = true;
            Vec3 localNormal = Vec3::zero();
            localNormal[hitAxis] = hitSign;
            best.hit = true;
            best.distance = tmin;
            best.point = origin + unitDir * tmin;
            best.normal = box.transform.transformVector(localNormal).normalized();
            best.materialId = box.materialId;
        }
    }

    // BVH Triangle Meshes
    for (const auto& mesh : meshes_) {
        RaycastHit meshHit{};
        if (mesh.raycast(origin, unitDir, bestT, meshHit)) {
            bestT = meshHit.distance;
            best = meshHit;
            hitAny = true;
        }
    }

    outHit = hitAny ? best : RaycastHit{};
    return hitAny;
}

}  // namespace kinesis
