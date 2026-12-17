#include "kinesis/math/types.hpp"

#include <cmath>
#include <iostream>

using namespace kinesis;

namespace {

int gFailures = 0;

void expectNear(Real actual, Real expected, Real tol, const char* label) {
    if (std::abs(actual - expected) > tol) {
        std::cerr << "[FAIL] " << label << ": got " << actual << ", expected " << expected << "\n";
        ++gFailures;
    }
}

void expectVecNear(const Vec3& a, const Vec3& b, Real tol, const char* label) {
    if ((a - b).length() > tol) {
        std::cerr << "[FAIL] " << label << ": got (" << a.x << ", " << a.y << ", " << a.z
                  << "), expected (" << b.x << ", " << b.y << ", " << b.z << ")\n";
        ++gFailures;
    }
}

void testMatrixAndQuatRoundTrip() {
    const Quat q = Quat::fromAxisAngle(Vec3{1.0f, 2.0f, -0.5f}, degToRad(113.0f));
    const Mat3 m = Mat3::fromQuat(q);
    const Vec3 sample{3.0f, -1.5f, 2.25f};

    expectVecNear(m * sample, q.rotate(sample), 1e-4f, "Mat3*v matches Quat::rotate");
    expectNear(m.determinant(), 1.0f, 1e-4f, "Rotation Mat3 det == 1");

    const Mat3 inv = m.inverse();
    const Mat3 prod = m * inv;
    expectVecNear(prod * sample, sample, 1e-4f, "Mat3 * inverse == I");

    const Quat qBack = m.toQuat();
    expectVecNear(qBack.rotate(sample), q.rotate(sample), 1e-4f, "Mat3::toQuat round-trip");
}

void testSwingTwistDecomposition() {
    const Vec3 twistAxis = Vec3{0.0f, 1.0f, 0.0f};
    const Quat trueSwing = Quat::fromAxisAngle(Vec3{1.0f, 0.0f, 0.4f}, degToRad(42.0f));
    const Quat trueTwist = Quat::fromAxisAngle(twistAxis, degToRad(-65.0f));
    const Quat combined = (trueSwing * trueTwist).normalized();

    Quat outSwing, outTwist;
    combined.decomposeSwingTwist(twistAxis, outSwing, outTwist);

    const Quat recomposed = (outSwing * outTwist).normalized();
    const Vec3 probe{0.7f, -0.4f, 1.2f};
    expectVecNear(recomposed.rotate(probe), combined.rotate(probe), 1e-4f, "swing * twist == q");

    // Swing rotation axis must be orthogonal to twistAxis.
    const Vec3 swingRotVec = outSwing.toRotationVector();
    expectNear(dot(swingRotVec, twistAxis), 0.0f, 1e-4f, "swing axis orthogonal to twist axis");

    // Twist angle should recover -65 deg around +Y.
    const Vec3 twistRotVec = outTwist.toRotationVector();
    expectNear(dot(twistRotVec, twistAxis), degToRad(-65.0f), 1e-4f, "twist angle recovered");

    // 180-degree antiparallel fromTwoVectors edge case.
    const Quat flip = Quat::fromTwoVectors(Vec3::unitY(), -Vec3::unitY());
    expectVecNear(flip.rotate(Vec3::unitY()), -Vec3::unitY(), 1e-4f, "fromTwoVectors antiparallel");
}

void testTransformAndIntegration() {
    const Transform parent{{1.0f, 2.0f, -3.0f}, Quat::fromAxisAngle(Vec3::unitY(), degToRad(90.0f))};
    const Transform child{{0.5f, -0.25f, 1.0f}, Quat::fromAxisAngle(Vec3::unitX(), degToRad(30.0f))};
    const Transform world = parent * child;
    const Transform invWorld = world.inverse();

    const Vec3 p{4.0f, -2.0f, 0.5f};
    expectVecNear((world * invWorld).transformPoint(p), p, 1e-4f, "Transform * inverse == I");

    Quat q = Quat::identity();
    const Vec3 omega{0.0f, kPi, 0.0f};  // 180 deg/s around Y
    for (int i = 0; i < 60; ++i) {
        q = Quat::integrateAngularVelocity(q, omega, 1.0f / 60.0f);
    }
    expectVecNear(q.rotate(Vec3::unitX()), -Vec3::unitX(), 1e-3f, "Angular velocity integration 180 deg");
}

void testClosestGeometry() {
    // Skewed segments crossing vertically at (0.5, y, 0.5)
    const SegmentClosestResult seg = closestPointsSegmentSegment(
        {0.0f, 0.0f, 0.5f}, {1.0f, 0.0f, 0.5f},
        {0.5f, 2.0f, 0.0f}, {0.5f, 2.0f, 1.0f});
    expectVecNear(seg.pointOnA, {0.5f, 0.0f, 0.5f}, 1e-4f, "Segment closest A");
    expectVecNear(seg.pointOnB, {0.5f, 2.0f, 0.5f}, 1e-4f, "Segment closest B");
    expectNear(seg.distanceSq, 4.0f, 1e-4f, "Segment distanceSq == 4");

    // Triangle interior & vertex closest points
    const Vec3 a{0.0f, 0.0f, 0.0f};
    const Vec3 b{2.0f, 0.0f, 0.0f};
    const Vec3 c{0.0f, 0.0f, 2.0f};
    expectVecNear(closestPointOnTriangle({0.5f, 3.0f, 0.5f}, a, b, c), {0.5f, 0.0f, 0.5f}, 1e-4f,
                  "Triangle interior projection");
    expectVecNear(closestPointOnTriangle({-1.0f, 1.0f, -1.0f}, a, b, c), a, 1e-4f,
                  "Triangle vertex region A");
    expectVecNear(closestPointOnTriangle({1.5f, 0.0f, 1.5f}, a, b, c), {1.0f, 0.0f, 1.0f}, 1e-4f,
                  "Triangle hypotenuse edge");
}

}  // namespace

int main() {
    testMatrixAndQuatRoundTrip();
    testSwingTwistDecomposition();
    testTransformAndIntegration();
    testClosestGeometry();

    if (gFailures == 0) {
        std::cout << "All Kinesis math & geometry tests passed.\n";
        return 0;
    }
    std::cerr << gFailures << " test(s) failed.\n";
    return 1;
}
