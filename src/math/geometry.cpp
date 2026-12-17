#include "kinesis/math/types.hpp"

#include <algorithm>
#include <cmath>

namespace kinesis {

Mat3 Mat3::fromQuat(const Quat& q) noexcept {
    const Quat u = q.normalized();
    const Real xx = u.x * u.x;
    const Real yy = u.y * u.y;
    const Real zz = u.z * u.z;
    const Real xy = u.x * u.y;
    const Real xz = u.x * u.z;
    const Real yz = u.y * u.z;
    const Real wx = u.w * u.x;
    const Real wy = u.w * u.y;
    const Real wz = u.w * u.z;

    return {
        {1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz),        2.0f * (xz - wy)},
        {2.0f * (xy - wz),        1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx)},
        {2.0f * (xz + wy),        2.0f * (yz - wx),        1.0f - 2.0f * (xx + yy)}
    };
}

Mat3 Mat3::inverse() const noexcept {
    const Vec3 c0 = cross(cols[1], cols[2]);
    const Vec3 c1 = cross(cols[2], cols[0]);
    const Vec3 c2 = cross(cols[0], cols[1]);
    const Real det = dot(cols[0], c0);
    if (std::abs(det) <= kEpsilon * kEpsilon) {
        return Mat3::zero();
    }
    const Real invDet = 1.0f / det;
    // Adjugate transpose: rows of inverse are c0/det, c1/det, c2/det.
    return Mat3{c0 * invDet, c1 * invDet, c2 * invDet}.transposed();
}

Quat Mat3::toQuat() const noexcept {
    const Mat3& m = *this;
    const Real trace = m(0, 0) + m(1, 1) + m(2, 2);
    Quat q;
    if (trace > 0.0f) {
        const Real s = std::sqrt(trace + 1.0f) * 2.0f;
        const Real invS = 1.0f / s;
        q.w = 0.25f * s;
        q.x = (m(2, 1) - m(1, 2)) * invS;
        q.y = (m(0, 2) - m(2, 0)) * invS;
        q.z = (m(1, 0) - m(0, 1)) * invS;
    } else if (m(0, 0) > m(1, 1) && m(0, 0) > m(2, 2)) {
        const Real s = std::sqrt(1.0f + m(0, 0) - m(1, 1) - m(2, 2)) * 2.0f;
        const Real invS = 1.0f / s;
        q.w = (m(2, 1) - m(1, 2)) * invS;
        q.x = 0.25f * s;
        q.y = (m(0, 1) + m(1, 0)) * invS;
        q.z = (m(0, 2) + m(2, 0)) * invS;
    } else if (m(1, 1) > m(2, 2)) {
        const Real s = std::sqrt(1.0f + m(1, 1) - m(0, 0) - m(2, 2)) * 2.0f;
        const Real invS = 1.0f / s;
        q.w = (m(0, 2) - m(2, 0)) * invS;
        q.x = (m(0, 1) + m(1, 0)) * invS;
        q.y = 0.25f * s;
        q.z = (m(1, 2) + m(2, 1)) * invS;
    } else {
        const Real s = std::sqrt(1.0f + m(2, 2) - m(0, 0) - m(1, 1)) * 2.0f;
        const Real invS = 1.0f / s;
        q.w = (m(1, 0) - m(0, 1)) * invS;
        q.x = (m(0, 2) + m(2, 0)) * invS;
        q.y = (m(1, 2) + m(2, 1)) * invS;
        q.z = 0.25f * s;
    }
    return q.normalized();
}

Quat Quat::fromTwoVectors(const Vec3& from, const Vec3& to) noexcept {
    const Vec3 u = from.normalized();
    const Vec3 v = to.normalized();
    if (u.lengthSq() <= kEpsilon * kEpsilon || v.lengthSq() <= kEpsilon * kEpsilon) {
        return identity();
    }

    const Real d = std::clamp(kinesis::dot(u, v), -1.0f, 1.0f);
    if (d > 1.0f - 1.0e-6f) {
        return identity();
    }
    if (d < -1.0f + 1.0e-6f) {
        Vec3 ortho = cross(Vec3::unitX(), u);
        if (ortho.lengthSq() < 1.0e-6f) {
            ortho = cross(Vec3::unitY(), u);
        }
        ortho = ortho.normalized();
        return {ortho.x, ortho.y, ortho.z, 0.0f};
    }

    const Vec3 c = cross(u, v);
    const Real s = std::sqrt((1.0f + d) * 2.0f);
    const Real invS = 1.0f / s;
    return Quat{c.x * invS, c.y * invS, c.z * invS, 0.5f * s}.normalized();
}

Quat Quat::slerp(const Quat& a, const Quat& b, Real t) noexcept {
    Quat q0 = a.normalized();
    Quat q1 = b.normalized();
    Real cosTheta = q0.dot(q1);
    if (cosTheta < 0.0f) {
        q1 = -q1;
        cosTheta = -cosTheta;
    }
    if (cosTheta > 0.9995f) {
        return Quat{
            q0.x + t * (q1.x - q0.x),
            q0.y + t * (q1.y - q0.y),
            q0.z + t * (q1.z - q0.z),
            q0.w + t * (q1.w - q0.w)
        }.normalized();
    }
    const Real theta = std::acos(std::clamp(cosTheta, -1.0f, 1.0f));
    const Real sinTheta = std::sin(theta);
    const Real w0 = std::sin((1.0f - t) * theta) / sinTheta;
    const Real w1 = std::sin(t * theta) / sinTheta;
    return Quat{
        w0 * q0.x + w1 * q1.x,
        w0 * q0.y + w1 * q1.y,
        w0 * q0.z + w1 * q1.z,
        w0 * q0.w + w1 * q1.w
    }.normalized();
}

Vec3 Quat::toRotationVector() const noexcept {
    Quat q = normalized();
    if (q.w < 0.0f) {
        q = -q;
    }
    const Vec3 v{q.x, q.y, q.z};
    const Real sinHalf = v.length();
    if (sinHalf <= kEpsilon) {
        return 2.0f * v;
    }
    const Real angle = 2.0f * std::atan2(sinHalf, q.w);
    return v * (angle / sinHalf);
}

Quat Quat::integrateAngularVelocity(const Quat& q, const Vec3& worldOmega, Real dt) noexcept {
    const Real speed = worldOmega.length();
    const Real angle = speed * dt;
    if (angle <= kEpsilon) {
        const Vec3 halfTheta = worldOmega * (0.5f * dt);
        const Quat dq{halfTheta.x, halfTheta.y, halfTheta.z, 1.0f};
        return (dq * q).normalized();
    }
    const Quat dq = fromAxisAngle(worldOmega / speed, angle);
    return (dq * q).normalized();
}

void Quat::decomposeSwingTwist(const Vec3& unitTwistAxis, Quat& outSwing, Quat& outTwist) const noexcept {
    const Quat q = normalized();
    const Vec3 axis = unitTwistAxis.normalized(Vec3::unitY());
    const Vec3 v{q.x, q.y, q.z};
    const Vec3 proj = axis * kinesis::dot(v, axis);
    const Real twistNormSq = proj.lengthSq() + q.w * q.w;

    if (twistNormSq <= kEpsilon * kEpsilon) {
        // Pure 180-degree swing orthogonal to twist axis.
        outTwist = Quat::identity();
        outSwing = q;
        return;
    }

    const Real invNorm = 1.0f / std::sqrt(twistNormSq);
    outTwist = Quat{proj.x * invNorm, proj.y * invNorm, proj.z * invNorm, q.w * invNorm};
    if (outTwist.w < 0.0f) {
        outTwist = -outTwist;
    }
    outSwing = (q * outTwist.conjugate()).normalized();
    if (outSwing.w < 0.0f) {
        outSwing = -outSwing;
    }
}

Vec3 closestPointOnSegment(const Vec3& p, const Vec3& a, const Vec3& b, Real* outT) noexcept {
    const Vec3 ab = b - a;
    const Real denom = ab.lengthSq();
    Real t = 0.0f;
    if (denom > kEpsilon * kEpsilon) {
        t = std::clamp(dot(p - a, ab) / denom, 0.0f, 1.0f);
    }
    if (outT != nullptr) {
        *outT = t;
    }
    return a + ab * t;
}

SegmentClosestResult closestPointsSegmentSegment(
    const Vec3& p1, const Vec3& q1,
    const Vec3& p2, const Vec3& q2) noexcept {
    const Vec3 d1 = q1 - p1;
    const Vec3 d2 = q2 - p2;
    const Vec3 r = p1 - p2;
    const Real a = d1.lengthSq();
    const Real e = d2.lengthSq();
    const Real f = dot(d2, r);

    Real s = 0.0f;
    Real t = 0.0f;

    if (a <= kEpsilon * kEpsilon && e <= kEpsilon * kEpsilon) {
        s = 0.0f;
        t = 0.0f;
    } else if (a <= kEpsilon * kEpsilon) {
        s = 0.0f;
        t = std::clamp(f / e, 0.0f, 1.0f);
    } else {
        const Real c = dot(d1, r);
        if (e <= kEpsilon * kEpsilon) {
            t = 0.0f;
            s = std::clamp(-c / a, 0.0f, 1.0f);
        } else {
            const Real b = dot(d1, d2);
            const Real denom = a * e - b * b;

            if (denom > kEpsilon * kEpsilon) {
                s = std::clamp((b * f - c * e) / denom, 0.0f, 1.0f);
            } else {
                s = 0.0f;
            }

            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = std::clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = std::clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }

    const Vec3 c1 = p1 + d1 * s;
    const Vec3 c2 = p2 + d2 * t;
    return {c1, c2, s, t, (c1 - c2).lengthSq()};
}

Vec3 closestPointOnTriangle(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) noexcept {
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;

    const Real d1 = dot(ab, ap);
    const Real d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        return a;
    }

    const Vec3 bp = p - b;
    const Real d3 = dot(ab, bp);
    const Real d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        return b;
    }

    const Real vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const Real v = d1 / (d1 - d3);
        return a + ab * v;
    }

    const Vec3 cp = p - c;
    const Real d5 = dot(ab, cp);
    const Real d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        return c;
    }

    const Real vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const Real w = d2 / (d2 - d6);
        return a + ac * w;
    }

    const Real va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const Real w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    const Real denom = 1.0f / (va + vb + vc);
    const Real v = vb * denom;
    const Real w = vc * denom;
    return a + ab * v + ac * w;
}

}  // namespace kinesis
