#include "kinesis/sim/command_bus.hpp"

#include <GL/gl.h>
#include <GL/glu.h>
#include <GLFW/glfw3.h>

#ifdef HAVE_CAIRO
#include <cairo.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <string>

#include "character.hpp"
using namespace kinesis;

namespace {

struct Camera {
    float yaw{0.55f};
    float pitch{0.32f};
    float distance{3.65f};
    Vec3 target{0.0f, 0.7f, 0.0f};

    Vec3 eye() const noexcept {
        const float cp = std::cos(pitch);
        return {target.x + distance * cp * std::sin(yaw), target.y + distance * std::sin(pitch),
                target.z + distance * cp * std::cos(yaw)};
    }
};

struct Actor {
    SimulationEngine engine;
    StandardBehaviorSet behaviors;
    explicit Actor(CollisionWorld *world) {
        engine.setWorld(world);
        behaviors = TaskDispatcher::registerStandardBehaviors(engine);
    }
};

struct AppState {
    std::vector<std::unique_ptr<Actor>> actors;
    int pointed{}, selected{};
    bool editing{}, physicsOnly{};
    std::string digits, stats;
    double pending{}, sampleStart{}, physicsTime{};
    int frames{}, ticks{};
    void stepCrowd() {
        const int count = static_cast<int>(actors.size());
        // Each engine owns its solver and behavior state. The static world is read-only.
#ifdef _OPENMP
        const int workers = std::min(count, omp_get_max_threads());
#pragma omp parallel for if(count > 1) num_threads(workers) schedule(dynamic, 1)
#endif
        for (int i = 0; i < count; ++i)
            actors[i]->engine.stepFixed();
    }

    void populate(int count) {
        actors.clear();
        const int columns = int(std::ceil(std::sqrt(count)));
        const int rows = (count + columns - 1) / columns;
        for (int i = 0; i < count; ++i) {
            auto &actor = *actors.emplace_back(std::make_unique<Actor>(world));
            const int row = i / columns;
            const int span = std::min(columns, count - row * columns);
            actor.engine.reset({(i % columns - (span - 1) * .5f) * 2.6f, 0, (row - (rows - 1) * .5f) * 2.6f});
        }
        pointed = selected = 0;
        engine = &actors.front()->engine;
        behaviors = actors.front()->behaviors;
        grabbed = hovered = hit = -1;
        cam = Camera{};
        follow = count == 1;
        if (!follow) {
            cam.pitch = .72f;
            cam.yaw = .2f;
            cam.distance = 4.1f * columns + 1.f;
            cam.target.z = .125f * cam.distance;
        }
        editing = paused = foetalCurl = panicFire = relaxed = grabActive = false;
        leanFwd = leanRight = 0;
        pending = physicsTime = 0;
        frames = ticks = 0;
        sampleStart = glfwGetTime();
        stats.clear();
    }
    Character character;
    bool loaded{}, showModel{};
    Camera cam{};
    bool paused{}, ready{true}, slow{};
    enum Tool { Poke, Drag, Shoot } tool{Poke};
    int grabbed{-1};
    float depth{};
    Vec3 grabOffset{}, dragTarget{};
    int hovered{-1}, hit{-1};
    double flashUntil{};
    std::string feedback{"Click a limb to begin"};
    bool foetalCurl{false};
    bool panicFire{false};
    bool relaxed{false};
    bool grabActive{false};
    float leanFwd{0.0f};
    float leanRight{0.0f};

    bool orbiting{false};
    bool panning{false}, follow{true};
    double lastMouseX{0.0};
    double lastMouseY{0.0};

    SimulationEngine *engine{nullptr};
    CollisionWorld *world{nullptr};
    StandardBehaviorSet behaviors{};
};

void drawCapsule(const CapsuleSegment &cap, float r, float g, float b) {
    const Vec3 d = cap.b - cap.a;
    const float len = d.length();
    const Vec3 mid = (cap.a + cap.b) * 0.5f;

    GLUquadric *quad = gluNewQuadric();
    glColor3f(r, g, b);

    // End spheres
    glPushMatrix();
    glTranslatef(cap.a.x, cap.a.y, cap.a.z);
    gluSphere(quad, cap.radius, 24, 16);
    glPopMatrix();

    glPushMatrix();
    glTranslatef(cap.b.x, cap.b.y, cap.b.z);
    gluSphere(quad, cap.radius, 24, 16);
    glPopMatrix();

    // Connecting cylinder along (b - a)
    if (len > 1.0e-4f) {
        const Vec3 dir = d / len;
        const Quat q = Quat::fromTwoVectors(Vec3::unitZ(), dir);
        const Vec3 rotVec = q.toRotationVector();
        const float angleDeg = radToDeg(rotVec.length());

        glPushMatrix();
        glTranslatef(cap.a.x, cap.a.y, cap.a.z);
        if (angleDeg > 1.0e-3f) {
            const Vec3 axis = rotVec.normalized();
            glRotatef(angleDeg, axis.x, axis.y, axis.z);
        }
        gluCylinder(quad, cap.radius, cap.radius, len, 24, 1);
        glPopMatrix();
    }

    (void)mid;
    gluDeleteQuadric(quad);
}

void drawGroundGrid() {
    glDisable(GL_LIGHTING);
    glColor3f(.115f, .145f, .18f);
    glBegin(GL_QUADS);
    glVertex3f(-32, 0, -32);
    glVertex3f(32, 0, -32);
    glVertex3f(32, 0, 32);
    glVertex3f(-32, 0, 32);
    glEnd();
    glBegin(GL_LINES);
    for (int i = -32; i <= 32; ++i) {
        const float f = static_cast<float>(i);
        if (i == 0) {
            glColor3f(0.45f, 0.45f, 0.50f);
        } else {
            glColor3f(0.18f, 0.22f, 0.26f);
        }
        glVertex3f(f, 0.001f, -32.0f);
        glVertex3f(f, 0.001f, 32.0f);
        glVertex3f(-32.0f, 0.001f, f);
        glVertex3f(32.0f, 0.001f, f);
    }
    glEnd();
    glEnable(GL_LIGHTING);
}

void drawBox(const Vec3 &center, const Vec3 &halfExtents, float r, float g, float b) {
    glColor3f(r, g, b);
    glPushMatrix();
    glTranslatef(center.x, center.y, center.z);
    glScalef(halfExtents.x * 2.0f, halfExtents.y * 2.0f, halfExtents.z * 2.0f);

    glBegin(GL_QUADS);
    // +Y
    glNormal3f(0, 1, 0);
    glVertex3f(-0.5f, 0.5f, -0.5f);
    glVertex3f(-0.5f, 0.5f, 0.5f);
    glVertex3f(0.5f, 0.5f, 0.5f);
    glVertex3f(0.5f, 0.5f, -0.5f);
    // -Y
    glNormal3f(0, -1, 0);
    glVertex3f(-0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f, -0.5f, 0.5f);
    glVertex3f(-0.5f, -0.5f, 0.5f);
    // +X
    glNormal3f(1, 0, 0);
    glVertex3f(0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f, 0.5f, -0.5f);
    glVertex3f(0.5f, 0.5f, 0.5f);
    glVertex3f(0.5f, -0.5f, 0.5f);
    // -X
    glNormal3f(-1, 0, 0);
    glVertex3f(-0.5f, -0.5f, -0.5f);
    glVertex3f(-0.5f, -0.5f, 0.5f);
    glVertex3f(-0.5f, 0.5f, 0.5f);
    glVertex3f(-0.5f, 0.5f, -0.5f);
    // +Z
    glNormal3f(0, 0, 1);
    glVertex3f(-0.5f, -0.5f, 0.5f);
    glVertex3f(0.5f, -0.5f, 0.5f);
    glVertex3f(0.5f, 0.5f, 0.5f);
    glVertex3f(-0.5f, 0.5f, 0.5f);
    // -Z
    glNormal3f(0, 0, -1);
    glVertex3f(-0.5f, -0.5f, -0.5f);
    glVertex3f(-0.5f, 0.5f, -0.5f);
    glVertex3f(0.5f, 0.5f, -0.5f);
    glVertex3f(0.5f, -0.5f, -0.5f);
    glEnd();
    glPopMatrix();
}

void pickAndPokeBody(AppState &app, double mouseX, double mouseY, int winW, int winH, bool fire, bool shot) {
    app.hovered = -1;
    if (winW <= 0 || winH <= 0)
        return;

    const float ndcX = static_cast<float>((2.0 * mouseX) / winW - 1.0);
    const float ndcY = static_cast<float>(1.0 - (2.0 * mouseY) / winH);

    const Vec3 eye = app.cam.eye();
    const Vec3 fwd = (app.cam.target - eye).normalized();
    const Vec3 right = cross(fwd, Vec3::unitY()).normalized();
    const Vec3 up = cross(right, fwd).normalized();

    const float aspect = static_cast<float>(winW) / static_cast<float>(winH);
    const float tanHalfFov = std::tan(degToRad(45.0f) * 0.5f);
    const Vec3 rayDir = (fwd + right * (ndcX * aspect * tanHalfFov) + up * (ndcY * tanHalfFov)).normalized();

    // Project the cursor onto the camera-facing plane through the original hit.
    if (app.grabbed >= 0) {
        app.hovered = app.grabbed;
        app.dragTarget = eye + rayDir * (app.depth / dot(rayDir, fwd)) + app.grabOffset;
        return;
    }
    if (app.physicsOnly)
        return;
    RaycastHit obstacle;
    float nearest = app.world->raycast(eye, rayDir, 100, obstacle) ? obstacle.distance : 100;
    for (int index = 0; index < int(app.actors.size()); ++index) {
        const auto &rig = app.actors[index]->engine.rig();
        const float previous = nearest;
        if (app.showModel) {
            Vec3 center = rig.bodies[0].transform.position - eye;
            if ((center - rayDir * dot(center, rayDir)).lengthSq() > 6.25f)
                continue;
            app.character.update(rig);
            int part = app.character.pick(eye, rayDir, nearest);
            if (part >= 0)
                app.hovered = part;
        } else
            // The capsule is the union of the axial cylinder and two endpoint spheres.
            for (size_t i = 0; i < kBodyCount; ++i) {

                const auto cap = rig.bodies[i].worldCapsule(rig.bodyDescs[i]);
                const Vec3 axis = (cap.b - cap.a).normalized();
                auto intersect = [&](Vec3 offset, Vec3 direction, bool cylinder) {
                    float a = direction.lengthSq(), b = dot(offset, direction);
                    float disc = b * b - a * (offset.lengthSq() - cap.radius * cap.radius);
                    if (a < 1e-7f || disc < 0)
                        return;
                    float t = (-b - std::sqrt(disc)) / a;
                    if (t <= 0 || t >= nearest)
                        return;
                    if (cylinder) {
                        float along = dot(eye + rayDir * t - cap.a, axis);
                        if (along < 0 || along > (cap.b - cap.a).length())
                            return;
                    }
                    nearest = t;
                    app.hovered = int(i);
                };
                Vec3 delta = eye - cap.a;
                intersect(delta, rayDir, false);
                intersect(eye - cap.b, rayDir, false);
                intersect(delta - axis * dot(delta, axis), rayDir - axis * dot(rayDir, axis), true);
            }
        if (nearest < previous)
            app.pointed = index;
    }
    if (!fire || app.hovered < 0)
        return;
    app.ready = false;
    app.selected = app.pointed;
    app.engine = &app.actors[app.selected]->engine;
    app.behaviors = app.actors[app.selected]->behaviors;
    app.hit = app.hovered;
    app.flashUntil = glfwGetTime() + .18;
    auto id = static_cast<BodyId>(app.hit);
    Vec3 point = eye + rayDir * nearest;
    if (!shot && app.tool == AppState::Drag) {
        app.grabbed = app.hit;
        app.depth = dot(point - eye, fwd);
        app.dragTarget = app.engine->rig().bodies[app.hit].transform.position;
        app.grabOffset = app.dragTarget - point;
        app.feedback = std::string("Dragging   /   ") + app.engine->rig().bodyDescs[app.hit].name;
        return;
    }
    if (app.showModel) {
        auto &rig = app.engine->rig();
        auto cap = rig.bodies[app.hit].worldCapsule(rig.bodyDescs[app.hit]);
        auto axis = closestPointOnSegment(point, cap.a, cap.b);
        point = axis + (point - axis).normalized() * cap.radius;
    }
    if (shot)
        TaskDispatcher::dispatchShotReaction(*app.engine, id, rayDir * 75.f, point, 1.1f, .75f);
    else
        app.engine->rig().applyImpulseAtPoint(id, rayDir * 14.f, point);
    app.feedback =
        std::string(shot ? "Shot   /   " : "Poke   /   ") + app.engine->rig().bodyDescs[app.hit].name;
}

constexpr int keys[] = {GLFW_KEY_P,     GLFW_KEY_D, GLFW_KEY_S, GLFW_KEY_3,
                        GLFW_KEY_SPACE, GLFW_KEY_T, GLFW_KEY_K, GLFW_KEY_R};
constexpr int barWidth = 656;
int buttonAt(double x, double y, int width, int height) {
    x -= (width - barWidth) / 2;
    y -= height - 72;
    if (x < 0 || x >= barWidth || y < 0 || y >= 40 || std::fmod(x, 82.) >= 76)
        return -1;
    return int(x / 82);
}

#ifdef HAVE_CAIRO
void toolbar(const AppState &app, int width, int height, int hovered) {
    constexpr int H = 144;
    auto surface = cairo_image_surface_create(CAIRO_FORMAT_ARGB32, barWidth, H);
    auto c = cairo_create(surface);
    auto label = [&](int x, int y, const char *text, int size, bool dark = false) {
        cairo_select_font_face(c, "sans", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_BOLD);
        cairo_set_font_size(c, size);
        cairo_set_source_rgb(c, dark ? .04 : .9, dark ? .12 : .95, dark ? .15 : 1);
        cairo_move_to(c, x, y);
        cairo_show_text(c, text);
    };
    cairo_set_source_rgba(c, .035, .06, .09, .96);
    cairo_paint(c);
    label(12, 27, "Models  N", 13);
    cairo_set_source_rgb(c, .35, .91, .79);
    cairo_rectangle(c, 92, 6, 65, 31);
    cairo_fill(c);
    label(103, 27, (app.editing ? app.digits + "|" : std::to_string(app.actors.size())).c_str(), 15, true);
    label(170, 27, app.editing ? "1–256    Enter to run    Esc to cancel" : app.stats.c_str(), 13);
    cairo_translate(c, 0, 44);
    label(12, 19, "K I N E S I S", 13);
    label(138, 19, app.feedback.c_str(), 13);
    const char *states[] = {"Balanced", "Stepping", "Staggering", "Fallen"};
    label(548, 19,
          app.engine->isDead() ? "Dead"
          : app.ready          ? "Ready"
          : app.paused         ? "Paused"
                               : states[int(app.behaviors.balance->state())],
          13);
    const char *labels[] = {"Poke   P",
                            "Drag   D",
                            "Shoot   S",
                            "Blast   3",
                            app.ready ? "Play" : app.paused ? "Resume" : "Pause",
                            "0.25x   T",
                            "Dead   K",
                            "Reset   R"};
    for (int i = 0; i < 8; i++) {
        bool active = i == int(app.tool) || (i == 5 && app.slow) || (i == 6 && app.engine->isDead());
        if (active)
            cairo_set_source_rgb(c, .35, .91, .79);
        else if (i == hovered)
            cairo_set_source_rgb(c, .27, .36, .44);
        else
            cairo_set_source_rgb(c, .13, .19, .25);
        cairo_rectangle(c, i * 82, 28, 76, 40);
        cairo_fill(c);
        label(i * 82 + 7, 53, labels[i], 13, active);
    }
    label(12, 89,
          "Shift + click   Shoot        Right drag   Orbit        Shift + right drag   Pan        Wheel   "
          "Zoom    M   Rig",
          13);
    cairo_surface_flush(surface);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_LIGHTING);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, width, 0, height, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    GLint viewport[4];
    glGetIntegerv(GL_VIEWPORT, viewport);
    glRasterPos2i((width - barWidth) / 2, H);
    glPixelZoom(float(viewport[2]) / width, -float(viewport[3]) / height);
    glDrawPixels(barWidth, H, GL_BGRA, GL_UNSIGNED_BYTE, cairo_image_surface_get_data(surface));
    glPixelZoom(1, 1);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_LIGHTING);
    cairo_destroy(c);
    cairo_surface_destroy(surface);
}
#endif

void keyCallback(GLFWwindow *window, int key, int, int action, int) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT)
        return;
    auto *app = static_cast<AppState *>(glfwGetWindowUserPointer(window));
    if (!app)
        return;

    if (app->editing) {
        int digit = key >= GLFW_KEY_KP_0 && key <= GLFW_KEY_KP_9 ? key - GLFW_KEY_KP_0 : key - GLFW_KEY_0;
        if (digit >= 0 && digit <= 9 && app->digits.size() < 3)
            app->digits += char('0' + digit);
        if (key == GLFW_KEY_BACKSPACE && !app->digits.empty())
            app->digits.pop_back();
        if (key == GLFW_KEY_ESCAPE)
            app->editing = false;
        if (key == GLFW_KEY_ENTER || key == GLFW_KEY_KP_ENTER) {
            int count = app->digits.empty() ? 0 : std::stoi(app->digits);
            if (count >= 1 && count <= 256) {
                app->populate(count);
                app->ready = false;
                app->feedback = "Simulating " + std::to_string(count) + " models";
            } else
                app->digits.clear();
        }
        return;
    }
    if (key == GLFW_KEY_N && action == GLFW_PRESS) {
        app->editing = true;
        app->digits.clear();
        app->grabbed = -1;
        return;
    }
    if (key == GLFW_KEY_B && action == GLFW_PRESS) {
        app->physicsOnly = !app->physicsOnly;
        app->grabbed = -1;
        app->feedback = app->physicsOnly ? "Physics only / B to show" : "Rendering enabled";
    }
    if ((key >= GLFW_KEY_1 && key <= GLFW_KEY_7) || (key >= GLFW_KEY_RIGHT && key <= GLFW_KEY_UP))
        app->ready = false;
    if (key == GLFW_KEY_M && action == GLFW_PRESS && app->loaded)
        app->showModel = !app->showModel;
    if (key == GLFW_KEY_P || key == GLFW_KEY_D || key == GLFW_KEY_S || key == GLFW_KEY_R)
        app->grabbed = -1;
    if (key == GLFW_KEY_P || key == GLFW_KEY_D || key == GLFW_KEY_S) {
        app->tool = key == GLFW_KEY_D ? AppState::Drag : key == GLFW_KEY_S ? AppState::Shoot : AppState::Poke;
        app->feedback = key == GLFW_KEY_D ? "Hold left mouse to drag" : key == GLFW_KEY_S ? "Shoot" : "Poke";
    }
    if (key == GLFW_KEY_K && action == GLFW_PRESS) {
        app->engine->setDead(!app->engine->isDead());
        app->ready = false;
        app->feedback = app->engine->isDead() ? "Dead / passive ragdoll" : "Alive";
    }
    if (key == GLFW_KEY_T && action == GLFW_PRESS)
        app->slow = !app->slow;
    if (key == GLFW_KEY_ESCAPE) {
        glfwSetWindowShouldClose(window, GLFW_TRUE);
    } else if (key == GLFW_KEY_SPACE && action == GLFW_PRESS) {
        if (app->ready)
            app->ready = false;
        else
            app->paused = !app->paused;
    } else if (key == GLFW_KEY_R && action == GLFW_PRESS) {
        app->follow = true;
        app->ready = true;
        app->paused = false;
        app->cam = Camera{};
        app->feedback = "Click a limb to begin";
        app->hit = -1;
        app->populate(int(app->actors.size()));
        app->foetalCurl = false;
        app->panicFire = false;
        app->relaxed = false;
        app->grabActive = false;
        app->leanFwd = 0.0f;
        app->leanRight = 0.0f;
    } else if (key == GLFW_KEY_1 && action == GLFW_PRESS) {
        const Vec3 chestPos = app->engine->rig().bodies[toIndex(BodyId::Spine2)].transform.position;
        TaskDispatcher::dispatchShotReaction(*app->engine, BodyId::Spine2, {0.0f, 0.0f, -85.0f}, chestPos,
                                             1.2f, 0.65f);
    } else if (key == GLFW_KEY_2 && action == GLFW_PRESS) {
        const Vec3 headPos = app->engine->rig().bodies[toIndex(BodyId::Head)].transform.position;
        TaskDispatcher::dispatchMeleeHit(*app->engine, BodyId::Head, {60.0f, 15.0f, -60.0f}, headPos, 1.4f);
    } else if (key == GLFW_KEY_3 && action == GLFW_PRESS) {
        const Vec3 com = app->engine->kinematics().comPosition;
        TaskDispatcher::dispatchExplosion(*app->engine, com + Vec3{0.0f, -0.3f, 1.4f}, 260.0f, 6.0f);
    } else if (key == GLFW_KEY_4 && action == GLFW_PRESS) {
        app->foetalCurl = !app->foetalCurl;
        BehaviorCommand cmd;
        cmd.behaviorName = "FallReflex";
        cmd.setBool("foetal_curl", app->foetalCurl);
        CommandBus::dispatch(*app->engine, cmd);
    } else if (key == GLFW_KEY_5 && action == GLFW_PRESS) {
        app->panicFire = !app->panicFire;
        BehaviorCommand cmd;
        cmd.behaviorName = "PanicFire";
        cmd.setActive(app->panicFire);
        CommandBus::dispatch(*app->engine, cmd);
    } else if (key == GLFW_KEY_6 && action == GLFW_PRESS) {
        app->relaxed = !app->relaxed;
        BehaviorCommand cmd;
        cmd.behaviorName = "InjuryRelax";
        cmd.setBool("relaxed", app->relaxed);
        CommandBus::dispatch(*app->engine, cmd);
    } else if (key == GLFW_KEY_7 && action == GLFW_PRESS) {
        app->grabActive = !app->grabActive;
        if (app->grabActive) {
            const Vec3 com = app->engine->kinematics().comPosition;
            app->behaviors.grab->setGrabTarget(GrabHand::Left, com + Vec3{-0.25f, 0.55f, 0.45f}, true);
            app->behaviors.grab->setGrabTarget(GrabHand::Right, com + Vec3{0.25f, 0.55f, 0.45f}, true);
        } else {
            app->behaviors.grab->setGrabTarget(GrabHand::Left, Vec3::zero(), false);
            app->behaviors.grab->setGrabTarget(GrabHand::Right, Vec3::zero(), false);
        }
    } else if (key == GLFW_KEY_UP) {
        app->leanFwd = std::clamp(app->leanFwd + degToRad(3.0f), degToRad(-20.0f), degToRad(20.0f));
        app->behaviors.balance->setLeanOffset(app->leanFwd, app->leanRight);
    } else if (key == GLFW_KEY_DOWN) {
        app->leanFwd = std::clamp(app->leanFwd - degToRad(3.0f), degToRad(-20.0f), degToRad(20.0f));
        app->behaviors.balance->setLeanOffset(app->leanFwd, app->leanRight);
    } else if (key == GLFW_KEY_RIGHT) {
        app->leanRight = std::clamp(app->leanRight + degToRad(3.0f), degToRad(-18.0f), degToRad(18.0f));
        app->behaviors.balance->setLeanOffset(app->leanFwd, app->leanRight);
    } else if (key == GLFW_KEY_LEFT) {
        app->leanRight = std::clamp(app->leanRight - degToRad(3.0f), degToRad(-18.0f), degToRad(18.0f));
        app->behaviors.balance->setLeanOffset(app->leanFwd, app->leanRight);
    }
}

void mouseButtonCallback(GLFWwindow *window, int button, int action, int mods) {
    auto *app = static_cast<AppState *>(glfwGetWindowUserPointer(window));
    if (!app)
        return;

    double mx = 0.0, my = 0.0;
    glfwGetCursorPos(window, &mx, &my);
    app->lastMouseX = mx;
    app->lastMouseY = my;

    if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_RELEASE && app->grabbed >= 0) {
        app->grabbed = -1;
        app->feedback = "Hold left mouse to drag";
    }
    if (button == GLFW_MOUSE_BUTTON_RIGHT) {
        if (action == GLFW_PRESS) {
            if (mods & GLFW_MOD_SHIFT) {
                app->panning = true;
                app->follow = false;
            } else {
                app->orbiting = true;
            }
        } else if (action == GLFW_RELEASE) {
            app->orbiting = false;
            app->panning = false;
        }
    } else if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS) {
        int w = 0, h = 0;
        glfwGetWindowSize(window, &w, &h);
#ifdef HAVE_CAIRO
        if (my >= h - 144 && my < h - 100 && std::abs(mx - w / 2) <= barWidth / 2) {
            if (mx < (w - barWidth) / 2 + 160 && !app->editing)
                keyCallback(window, GLFW_KEY_N, 0, GLFW_PRESS, 0);
            return;
        }
        if (my >= h - 100 && std::abs(mx - w / 2) <= barWidth / 2) {
            int i = buttonAt(mx, my, w, h);
            if (i >= 0)
                keyCallback(window, keys[i], 0, GLFW_PRESS, 0);
            return;
        }
#endif
        if (app->editing)
            return;
        pickAndPokeBody(*app, mx, my, w, h, true, app->tool == AppState::Shoot || (mods & GLFW_MOD_SHIFT));
    }
}

void cursorPosCallback(GLFWwindow *window, double xpos, double ypos) {
    auto *app = static_cast<AppState *>(glfwGetWindowUserPointer(window));
    if (!app)
        return;

    const float dx = static_cast<float>(xpos - app->lastMouseX);
    const float dy = static_cast<float>(ypos - app->lastMouseY);
    app->lastMouseX = xpos;
    app->lastMouseY = ypos;

    if (app->orbiting) {
        app->cam.yaw -= dx * 0.006f;
        app->cam.pitch = std::clamp(app->cam.pitch + dy * 0.006f, -0.04f, 1.3f);
    } else if (app->panning) {
        const Vec3 eye = app->cam.eye();
        const Vec3 fwd = (app->cam.target - eye).normalized();
        const Vec3 right = cross(fwd, Vec3::unitY()).normalized();
        const Vec3 up = cross(right, fwd).normalized();
        app->cam.target -= right * (dx * 0.004f * app->cam.distance);
        app->cam.target += up * (dy * 0.004f * app->cam.distance);
    }
}

void scrollCallback(GLFWwindow *window, double, double yoffset) {
    auto *app = static_cast<AppState *>(glfwGetWindowUserPointer(window));
    if (!app)
        return;
    app->cam.distance = std::clamp(app->cam.distance - static_cast<float>(yoffset) * 0.35f, 1.2f, 90.0f);
}

} // namespace

int main() {
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW.\n";
        return 1;
    }

    GLFWwindow *window = glfwCreateWindow(1280, 720, "Kinesis Playroom", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create GLFW window.\n";
        glfwTerminate();
        return 1;
    }
    glfwSetWindowSizeLimits(window, 700, 520, GLFW_DONT_CARE, GLFW_DONT_CARE);
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    CollisionWorld world;
    world.addPlane({Vec3::unitY(), 0.0f, static_cast<MaterialId>(DefaultMaterial::Concrete)});
    const BoxObstacle stepBox{{{0.0f, 0.12f, 1.6f}, Quat::identity()},
                              {0.8f, 0.12f, 0.4f},
                              static_cast<MaterialId>(DefaultMaterial::Wood)};
    world.addBox(stepBox);

    AppState app{};
    app.world = &world;
    app.populate(1);
    app.loaded = app.showModel = app.character.load(ROWAN_FILE, app.engine->rig());
    if (!app.loaded)
        std::cerr << "Character unavailable, using capsules\n";
    std::cout << "N: enter model count (1-256), Enter: run, B: physics only\n";

    glfwSetWindowUserPointer(window, &app);
    glfwSetKeyCallback(window, keyCallback);
    glfwSetMouseButtonCallback(window, mouseButtonCallback);
    glfwSetCursorPosCallback(window, cursorPosCallback);
    glfwSetScrollCallback(window, scrollCallback);

    std::cout << "=== Kinesis Playroom Controls ===\n"
              << "  Left-Click Body : Poke (Shift: shoot), P/D/S select poke/drag/shoot, T slow motion\n"
              << "  Right-Drag      : Orbit camera (Shift+Right-Drag: Pan, Scroll: Zoom)\n"
              << "  1 / 2 / 3       : Shot / Melee / Explosion\n"
              << "  4 / 5 / 6 / 7   : Toggle FoetalCurl / PanicFire / Relax / Grab\n"
              << "  Arrow Keys      : Lean forward/back/left/right\n"
              << "  Space / R       : Pause / Reset\n";

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_NORMALIZE);
    glEnable(GL_COLOR_MATERIAL);
    glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);

    const float lightPos[4]{4.0f, 8.0f, 5.0f, 1.0f};
    glLightfv(GL_LIGHT0, GL_POSITION, lightPos);

    double lastTime = glfwGetTime();
    while (!glfwWindowShouldClose(window)) {
        const double now = glfwGetTime();
        const float dt = static_cast<float>(now - lastTime);
        lastTime = now;
        auto &engine = *app.engine;
        auto &pending = app.pending;

        if (!app.paused && !app.ready) {
            if (app.grabbed >= 0) {
                int width, height;
                double x, y;
                glfwGetWindowSize(window, &width, &height);
                glfwGetCursorPos(window, &x, &y);
                pickAndPokeBody(app, x, y, width, height, false, false);
            }
            pending += std::min(dt, .05f) * (app.slow ? .25f : 1.f);
            // Bound catch-up work when the crowd exceeds the frame budget.
            if (app.actors.size() > 1)
                pending = std::min(pending, double(engine.fixedDt()) * 1.999);
            while (pending >= engine.fixedDt()) {
                if (app.grabbed >= 0) {
                    auto &rig = engine.rig();
                    const auto &body = rig.bodies[app.grabbed];
                    // Damped, bounded pull at the segment center avoids twisting small limbs.
                    const float mass = rig.bodyDescs[app.grabbed].mass;
                    const Vec3 error = app.dragTarget - body.transform.position;
                    // Implicit spring integration keeps the light hands stable.
                    const float h = engine.fixedDt();
                    const float damping = 1.6f * std::sqrt(6500.f * mass) + h * 6500.f;
                    Vec3 force =
                        (error * 6500.f - body.linearVelocity * damping) / (1.f + h * damping / mass);
                    force *= std::min(1.f, std::min(2400.f, 700.f * mass) / std::max(.001f, force.length()));
                    rig.applyImpulseAtPoint(static_cast<BodyId>(app.grabbed), force * engine.fixedDt(),
                                            body.transform.position);
                }
                double begin = glfwGetTime();
                app.stepCrowd();
                app.physicsTime += glfwGetTime() - begin;
                ++app.ticks;
                pending -= engine.fixedDt();
            }
            auto center = engine.kinematics().comPosition;
            if (app.follow && app.grabbed < 0) {
                app.cam.target.x += (center.x - app.cam.target.x) * std::min(1.f, dt * 5);
                app.cam.target.z += (center.z - app.cam.target.z) * std::min(1.f, dt * 5);
            }
        }

        ++app.frames;
        double elapsed = now - app.sampleStart;
        if (elapsed >= .5) {
            char line[160];
            std::snprintf(line, sizeof(line), "%.1f fps    %.1f ticks/s    %.2f ms/tick    B %s",
                          app.frames / elapsed, app.ticks / elapsed,
                          app.ticks ? 1000 * app.physicsTime / app.ticks : 0,
                          app.physicsOnly ? "Show" : "Hide");
            app.stats = line;
            app.sampleStart = now;
            app.ticks = app.frames = 0;
            app.physicsTime = 0;
        }
        auto title = app.editing ? "Models (1-256)   " + app.digits + "|   Enter to run"
                                 : "Kinesis Playroom | " + std::to_string(app.actors.size()) + " models | " +
                                       app.stats + " | " + app.feedback;
        glfwSetWindowTitle(window, title.c_str());

        int w = 0, h = 0;
        glfwGetFramebufferSize(window, &w, &h);
        glViewport(0, 0, w, h);
        glClearColor(0.11f, 0.12f, 0.15f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        gluPerspective(45.0, (h > 0) ? static_cast<double>(w) / static_cast<double>(h) : 1.0, 0.05, 150.0);

        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        const Vec3 eye = app.cam.eye();
        gluLookAt(eye.x, eye.y, eye.z, app.cam.target.x, app.cam.target.y, app.cam.target.z, 0.0, 1.0, 0.0);

        int width, height;
        double x, y;
        glfwGetWindowSize(window, &width, &height);
        glfwGetCursorPos(window, &x, &y);
        if (width <= 0 || height <= 0 || !w || !h) {
            glfwWaitEvents();
            continue;
        }

        pickAndPokeBody(app, x, y, width, height, false, false);
        drawGroundGrid();
        drawBox(stepBox.transform.position, stepBox.halfExtents, 0.48f, 0.36f, 0.24f);

        if (!app.physicsOnly)
            for (int index = 0; index < int(app.actors.size()); ++index) {
                auto &engine = app.actors[index]->engine;
                const int hover = index == app.pointed ? app.hovered : -1;
                const int flash = index == app.selected && now < app.flashUntil ? app.hit : -1;
                if (app.showModel) {
                    app.character.update(engine.rig());
                    app.character.draw(hover, flash);
                } else
                    // Draw all 21 character capsules
                    for (std::size_t i = 0; i < kBodyCount; ++i) {
                        const CapsuleSegment cap =
                            engine.rig().bodies[i].worldCapsule(engine.rig().bodyDescs[i]);
                        const bool contact = engine.rig().bodies[i].inContact;
                        const BodyGroup grp = engine.rig().bodyDescs[i].group;

                        float r = 0.72f, g = 0.75f, b = 0.80f;
                        if (contact) {
                            r = 0.95f;
                            g = 0.65f;
                            b = 0.25f;
                        } else if (grp == BodyGroup::Spine || grp == BodyGroup::Pelvis) {
                            r = 0.35f;
                            g = 0.62f;
                            b = 0.88f;
                        } else if (grp == BodyGroup::HeadNeck) {
                            r = 0.92f;
                            g = 0.82f;
                            b = 0.68f;
                        } else if (grp == BodyGroup::LeftArm || grp == BodyGroup::RightArm) {
                            r = 0.45f;
                            g = 0.78f;
                            b = 0.58f;
                        }
                        if (int(i) == flash)
                            drawCapsule(cap, 1, .25, .08);
                        else if (int(i) == hover)
                            drawCapsule(cap, .32, 1, .88);
                        else
                            drawCapsule(cap, r, g, b);
                    }
            }
#ifdef HAVE_CAIRO
        toolbar(app, width, height, buttonAt(x, y, width, height));
#endif
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    app.character.release();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
