#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace kinesis {

using Real = float;

inline constexpr Real kPi = 3.14159265358979323846f;
inline constexpr Real kTwoPi = 2.0f * kPi;
inline constexpr Real kHalfPi = 0.5f * kPi;
inline constexpr Real kEpsilon = 1.0e-6f;

constexpr Real degToRad(Real deg) noexcept { return deg * (kPi / 180.0f); }
constexpr Real radToDeg(Real rad) noexcept { return rad * (180.0f / kPi); }

struct Vec3 {
    Real x{0.0f};
    Real y{0.0f};
    Real z{0.0f};

    constexpr Vec3() noexcept = default;
    constexpr Vec3(Real x_, Real y_, Real z_) noexcept : x(x_), y(y_), z(z_) {}
    static constexpr Vec3 zero() noexcept { return {0.0f, 0.0f, 0.0f}; }
    static constexpr Vec3 unitX() noexcept { return {1.0f, 0.0f, 0.0f}; }
    static constexpr Vec3 unitY() noexcept { return {0.0f, 1.0f, 0.0f}; }
    static constexpr Vec3 unitZ() noexcept { return {0.0f, 0.0f, 1.0f}; }

    constexpr Real& operator[](int i) noexcept { return i == 0 ? x : (i == 1 ? y : z); }
    constexpr Real operator[](int i) const noexcept { return i == 0 ? x : (i == 1 ? y : z); }

    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator+(const Vec3& r) const noexcept { return {x + r.x, y + r.y, z + r.z}; }
    constexpr Vec3 operator-(const Vec3& r) const noexcept { return {x - r.x, y - r.y, z - r.z}; }
    constexpr Vec3 operator*(Real s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(Real s) const noexcept { return {x / s, y / s, z / s}; }

    constexpr Vec3& operator+=(const Vec3& r) noexcept { x += r.x; y += r.y; z += r.z; return *this; }
    constexpr Vec3& operator-=(const Vec3& r) noexcept { x -= r.x; y -= r.y; z -= r.z; return *this; }
    constexpr Vec3& operator*=(Real s) noexcept { x *= s; y *= s; z *= s; return *this; }
    constexpr Vec3& operator/=(Real s) noexcept { x /= s; y /= s; z /= s; return *this; }

    constexpr Real dot(const Vec3& r) const noexcept { return x * r.x + y * r.y + z * r.z; }
    constexpr Vec3 cross(const Vec3& r) const noexcept {
        return {
            y * r.z - z * r.y,
            z * r.x - x * r.z,
            x * r.y - y * r.x
        };
    }

    constexpr Real lengthSq() const noexcept { return dot(*this); }
    Real length() const noexcept { return std::sqrt(lengthSq()); }

    Vec3 normalized(const Vec3& fallback = Vec3::zero()) const noexcept {
        const Real lenSq = lengthSq();
        if (lenSq <= kEpsilon * kEpsilon) {
            return fallback;
        }
        return (*this) * (1.0f / std::sqrt(lenSq));
    }

    Vec3 clampedMagnitude(Real maxLen) const noexcept {
        const Real lenSq = lengthSq();
        if (lenSq <= maxLen * maxLen) {
            return *this;
        }
        return (*this) * (maxLen / std::sqrt(lenSq));
    }
};

constexpr Vec3 operator*(Real s, const Vec3& v) noexcept { return v * s; }
constexpr Real dot(const Vec3& a, const Vec3& b) noexcept { return a.dot(b); }
constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept { return a.cross(b); }
constexpr Vec3 lerp(const Vec3& a, const Vec3& b, Real t) noexcept { return a + (b - a) * t; }

inline Vec3 componentMin(const Vec3& a, const Vec3& b) noexcept {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

inline Vec3 componentMax(const Vec3& a, const Vec3& b) noexcept {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
}

struct Quat;

/// Column-major 3x3 matrix. Element (row, col) is cols[col][row].
struct Mat3 {
    Vec3 cols[3]{
        Vec3::unitX(),
        Vec3::unitY(),
        Vec3::unitZ()
    };

    constexpr Mat3() noexcept = default;
    constexpr Mat3(const Vec3& c0, const Vec3& c1, const Vec3& c2) noexcept : cols{c0, c1, c2} {}

    static constexpr Mat3 identity() noexcept {
        return {Vec3::unitX(), Vec3::unitY(), Vec3::unitZ()};
    }

    static constexpr Mat3 zero() noexcept {
        return {Vec3::zero(), Vec3::zero(), Vec3::zero()};
    }

    static constexpr Mat3 diagonal(const Vec3& d) noexcept {
        return {
            {d.x, 0.0f, 0.0f},
            {0.0f, d.y, 0.0f},
            {0.0f, 0.0f, d.z}
        };
    }

    /// Skew-symmetric cross-product matrix [v]_x such that [v]_x * u == cross(v, u).
    static constexpr Mat3 skewSymmetric(const Vec3& v) noexcept {
        return {
            {0.0f,  v.z, -v.y},
            {-v.z, 0.0f,  v.x},
            { v.y, -v.x, 0.0f}
        };
    }

    static Mat3 fromQuat(const Quat& q) noexcept;

    constexpr Real& operator()(int row, int col) noexcept { return cols[col][row]; }
    constexpr Real operator()(int row, int col) const noexcept { return cols[col][row]; }

    constexpr Vec3 operator*(const Vec3& v) const noexcept {
        return cols[0] * v.x + cols[1] * v.y + cols[2] * v.z;
    }

    constexpr Mat3 operator*(const Mat3& r) const noexcept {
        return {
            (*this) * r.cols[0],
            (*this) * r.cols[1],
            (*this) * r.cols[2]
        };
    }

    constexpr Mat3 operator+(const Mat3& r) const noexcept {
        return {cols[0] + r.cols[0], cols[1] + r.cols[1], cols[2] + r.cols[2]};
    }

    constexpr Mat3 operator-(const Mat3& r) const noexcept {
        return {cols[0] - r.cols[0], cols[1] - r.cols[1], cols[2] - r.cols[2]};
    }

    constexpr Mat3 operator*(Real s) const noexcept {
        return {cols[0] * s, cols[1] * s, cols[2] * s};
    }

    constexpr Mat3 transposed() const noexcept {
        return {
            {cols[0].x, cols[1].x, cols[2].x},
            {cols[0].y, cols[1].y, cols[2].y},
            {cols[0].z, cols[1].z, cols[2].z}
        };
    }

    constexpr Real determinant() const noexcept {
        return dot(cols[0], cross(cols[1], cols[2]));
    }

    Mat3 inverse() const noexcept;
    Quat toQuat() const noexcept;
};

/// Hamilton unit quaternion (x, y, z, w).
struct Quat {
    Real x{0.0f};
    Real y{0.0f};
    Real z{0.0f};
    Real w{1.0f};

    constexpr Quat() noexcept = default;
    constexpr Quat(Real x_, Real y_, Real z_, Real w_) noexcept : x(x_), y(y_), z(z_), w(w_) {}

    static constexpr Quat identity() noexcept { return {0.0f, 0.0f, 0.0f, 1.0f}; }

    static Quat fromAxisAngle(const Vec3& axis, Real angleRad) noexcept {
        const Vec3 n = axis.normalized();
        if (n.lengthSq() <= kEpsilon * kEpsilon) {
            return identity();
        }
        const Real half = 0.5f * angleRad;
        const Real s = std::sin(half);
        const Real c = std::cos(half);
        return {n.x * s, n.y * s, n.z * s, c};
    }

    static Quat fromTwoVectors(const Vec3& from, const Vec3& to) noexcept;
    static Quat slerp(const Quat& a, const Quat& b, Real t) noexcept;

    constexpr Quat conjugate() const noexcept { return {-x, -y, -z, w}; }
    constexpr Quat operator-() const noexcept { return {-x, -y, -z, -w}; }

    constexpr Quat operator*(const Quat& r) const noexcept {
        return {
            w * r.x + x * r.w + y * r.z - z * r.y,
            w * r.y - x * r.z + y * r.w + z * r.x,
            w * r.z + x * r.y - y * r.x + z * r.w,
            w * r.w - x * r.x - y * r.y - z * r.z
        };
    }

    constexpr Real dot(const Quat& r) const noexcept {
        return x * r.x + y * r.y + z * r.z + w * r.w;
    }

    Real lengthSq() const noexcept { return dot(*this); }
    Real length() const noexcept { return std::sqrt(lengthSq()); }

    Quat normalized() const noexcept {
        const Real lenSq = lengthSq();
        if (lenSq <= kEpsilon * kEpsilon) {
            return identity();
        }
        const Real inv = 1.0f / std::sqrt(lenSq);
        return {x * inv, y * inv, z * inv, w * inv};
    }

    Vec3 rotate(const Vec3& v) const noexcept {
        const Vec3 qv{x, y, z};
        const Vec3 t = 2.0f * cross(qv, v);
        return v + w * t + cross(qv, t);
    }

    Vec3 inverseRotate(const Vec3& v) const noexcept {
        return conjugate().rotate(v);
    }

    /// Returns shortest-arc rotation vector (axis * angle in radians, angle in [0, pi]).
    Vec3 toRotationVector() const noexcept;

    /// Integrates orientation by world-space angular velocity over dt: q' = exp(0.5 * omega * dt) * q.
    static Quat integrateAngularVelocity(const Quat& q, const Vec3& worldOmega, Real dt) noexcept;

    /// Decomposes q = outSwing * outTwist where outTwist rotates solely around unitTwistAxis
    /// and outSwing rotates around an axis strictly orthogonal to unitTwistAxis.
    void decomposeSwingTwist(const Vec3& unitTwistAxis, Quat& outSwing, Quat& outTwist) const noexcept;
};

struct Transform {
    Vec3 position{Vec3::zero()};
    Quat rotation{Quat::identity()};

    constexpr Transform() noexcept = default;
    constexpr Transform(const Vec3& p, const Quat& r) noexcept : position(p), rotation(r) {}

    static constexpr Transform identity() noexcept { return {}; }

    Vec3 transformPoint(const Vec3& localPoint) const noexcept {
        return position + rotation.rotate(localPoint);
    }

    Vec3 inverseTransformPoint(const Vec3& worldPoint) const noexcept {
        return rotation.inverseRotate(worldPoint - position);
    }

    Vec3 transformVector(const Vec3& localVec) const noexcept {
        return rotation.rotate(localVec);
    }

    Vec3 inverseTransformVector(const Vec3& worldVec) const noexcept {
        return rotation.inverseRotate(worldVec);
    }

    Transform inverse() const noexcept {
        const Quat invR = rotation.conjugate();
        return {invR.rotate(-position), invR};
    }

    Transform operator*(const Transform& child) const noexcept {
        return {
            transformPoint(child.position),
            (rotation * child.rotation).normalized()
        };
    }
};

struct Aabb {
    Vec3 min{
        std::numeric_limits<Real>::max(),
        std::numeric_limits<Real>::max(),
        std::numeric_limits<Real>::max()
    };
    Vec3 max{
        std::numeric_limits<Real>::lowest(),
        std::numeric_limits<Real>::lowest(),
        std::numeric_limits<Real>::lowest()
    };

    void expand(const Vec3& p) noexcept {
        min = componentMin(min, p);
        max = componentMax(max, p);
    }

    void expand(const Aabb& other) noexcept {
        min = componentMin(min, other.min);
        max = componentMax(max, other.max);
    }

    bool overlaps(const Aabb& o) const noexcept {
        return (min.x <= o.max.x && max.x >= o.min.x) &&
               (min.y <= o.max.y && max.y >= o.min.y) &&
               (min.z <= o.max.z && max.z >= o.min.z);
    }

    Vec3 centroid() const noexcept { return (min + max) * 0.5f; }

    Real surfaceArea() const noexcept {
        const Vec3 e = max - min;
        return 2.0f * (e.x * e.y + e.y * e.z + e.z * e.x);
    }
};

/// Capsule defined by local/world line segment [a, b] and radius.
struct CapsuleSegment {
    Vec3 a{Vec3::zero()};
    Vec3 b{Vec3::zero()};
    Real radius{0.05f};

    Aabb computeAabb() const noexcept {
        const Vec3 r{radius, radius, radius};
        return {componentMin(a, b) - r, componentMax(a, b) + r};
    }
};

struct SegmentClosestResult {
    Vec3 pointOnA{Vec3::zero()};
    Vec3 pointOnB{Vec3::zero()};
    Real paramS{0.0f};
    Real paramT{0.0f};
    Real distanceSq{0.0f};
};

Vec3 closestPointOnSegment(const Vec3& p, const Vec3& a, const Vec3& b, Real* outT = nullptr) noexcept;

SegmentClosestResult closestPointsSegmentSegment(
    const Vec3& p1, const Vec3& q1,
    const Vec3& p2, const Vec3& q2) noexcept;

Vec3 closestPointOnTriangle(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) noexcept;

}  // namespace kinesis
