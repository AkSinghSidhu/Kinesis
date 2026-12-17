#pragma once
#include "kinesis/rig/rig_types.hpp"
#include <GL/gl.h>
#include <fstream>
#include <vector>

namespace kinesis {
class Character {
    struct Vertex {
        Vec3 position, normal;
        float u, v;
    };
    static_assert(sizeof(Vertex) == 32);
    struct Part {
        Vec3 pivot;
        Transform pose;
        std::vector<Vertex> vertices;
        float radius{};
        GLuint geometry{};
    };
    std::array<Part, kBodyCount> parts;
    GLuint texture{};
    Vec3 rest;

    static void drawGeometry(const Part &part) {
        glBegin(GL_TRIANGLES);
        for (const auto &v : part.vertices) {
            glNormal3f(v.normal.x, v.normal.y, v.normal.z);
            glTexCoord2f(v.u, v.v);
            glVertex3f(v.position.x, v.position.y, v.position.z);
        }
        glEnd();
    }

  public:
    void release() {
        for (auto &part : parts)
            if (part.geometry) glDeleteLists(part.geometry, 1);
        if (texture) glDeleteTextures(1, &texture);
    }
    bool load(const char *path, const HumanoidRig &rig) {
        std::ifstream f(path, std::ios::binary);
        auto read = [&](void *dest, size_t bytes) { return bool(f.read(static_cast<char *>(dest), bytes)); };
        uint32_t magic, w, h;
        if (!read(&magic, 4) || magic != 0x314e494b || !read(&w, 4) || !read(&h, 4) || !w || !h || w > 4096 ||
            h > 4096)
            return false;
        std::vector<unsigned char> pixels(w * h * 4);
        if (!read(pixels.data(), pixels.size()))
            return false;
        size_t total = 0;
        for (auto &part : parts) {
            uint32_t n;
            if (!read(&part.pivot, 12) || !read(&n, 4) || n % 3 || (total += n) > 1000000)
                return false;
            part.vertices.resize(n);
            if (n && !read(part.vertices.data(), n * sizeof(Vertex)))
                return false;
        }
        // Rigid parts share one set of immutable geometry across the crowd.
        for (auto &part : parts) {
            if (part.vertices.empty()) continue;
            for (const auto &v : part.vertices)
                part.radius = std::max(part.radius, v.position.length());
            part.geometry = glGenLists(1);
            if (part.geometry) {
                glNewList(part.geometry, GL_COMPILE);
                drawGeometry(part);
                glEndList();
            }
        }
        glGenTextures(1, &texture);
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
        rest = rig.bodies[0].transform.position;
        update(rig);
        return true;
    }
    void update(const HumanoidRig &rig) {
        // Preserve authored lengths while borrowing world rotations from physics.
        for (size_t i = 0; i < parts.size(); ++i) {
            auto &p = parts[i];
            p.pose.rotation = rig.bodies[i].transform.rotation;
            if (i == 0)
                p.pose.position = p.pivot + (rig.bodies[0].transform.position - rest);
            else {
                auto &parent = parts[rig.bodyDescs[i].parentIndex];
                p.pose.position = parent.pose.transformPoint(p.pivot - parent.pivot);
            }
        }
        float floor = 0;
        for (const auto &p : parts) {
            if (p.pose.position.y - p.radius >= floor) continue;
            const Vec3 up = p.pose.rotation.inverseRotate(Vec3::unitY());
            for (const auto &v : p.vertices)
                floor = std::min(floor, p.pose.position.y + dot(up, v.position));
        }
        for (auto &p : parts)
            p.pose.position.y -= floor;
    }
    int pick(Vec3 eye, Vec3 dir, float &nearest) const {
        int hit = -1;
        for (size_t i = 0; i < parts.size(); ++i) {
            auto &part = parts[i];
            auto &vs = part.vertices;
            auto d = part.pose.rotation.inverseRotate(dir), o = part.pose.inverseTransformPoint(eye);
            const Vec3 closest = o + d * std::clamp(-dot(o, d), 0.f, nearest);
            if (closest.lengthSq() > part.radius * part.radius) continue;
            for (size_t j = 0; j < vs.size(); j += 3) {
                auto a = vs[j].position, e = vs[j + 1].position - a, f = vs[j + 2].position - a;
                auto p = cross(d, f), q = cross(o - a, e);
                float det = dot(e, p);
                if (std::abs(det) < 1e-9f)
                    continue;
                float u = dot(o - a, p) / det, v = dot(d, q) / det, t = dot(f, q) / det;
                if (u >= 0 && v >= 0 && u + v <= 1 && t > 0 && t < nearest) {
                    nearest = t;
                    hit = int(i);
                }
            }
        }
        return hit;
    }
    void draw(int hover, int flash) const {
        glEnable(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, texture);
        glEnable(GL_ALPHA_TEST);
        glAlphaFunc(GL_GREATER, .4f);
        for (int i = 0; i < int(parts.size()); ++i) {
            auto &p = parts[i];
            if (p.vertices.empty()) continue;
            if (i == flash)
                glColor3f(1, .35, .2);
            else if (i == hover)
                glColor3f(.5, 1, .87);
            else
                glColor3f(1, 1, 1);
            const Mat3 r = Mat3::fromQuat(p.pose.rotation);
            const Vec3 t = p.pose.position;
            const GLfloat transform[] = {
                r(0,0), r(1,0), r(2,0), 0,
                r(0,1), r(1,1), r(2,1), 0,
                r(0,2), r(1,2), r(2,2), 0,
                t.x, t.y, t.z, 1
            };
            glPushMatrix();
            glMultMatrixf(transform);
            if (p.geometry) glCallList(p.geometry);
            else drawGeometry(p);
            glPopMatrix();
        }
        glDisable(GL_TEXTURE_2D);
        glDisable(GL_ALPHA_TEST);
    }
};
} // namespace kinesis
