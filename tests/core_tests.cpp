#include "../src/camera.h"
#include "../src/mat4.h"
#include <cassert>
#include <cmath>
#include <cstdio>

static bool finiteVec(const Vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
static bool near(float a, float b, float eps = 1e-4f) {
    return std::abs(a - b) <= eps;
}

int main() {
    Camera camera;
    Vec3 u, v, w;
    camera.basis(u, v, w);
    assert(finiteVec(u) && finiteVec(v) && finiteVec(w));
    assert(near(u.length(), 1.0f));
    assert(near(v.length(), 1.0f));
    assert(near(w.length(), 1.0f));
    assert(std::abs(dot(u, v)) < 1e-4f);
    assert(std::abs(dot(u, w)) < 1e-4f);
    assert(std::abs(dot(v, w)) < 1e-4f);

    for (ProjectionMode mode : {ProjectionMode::Perspective,
                                ProjectionMode::Orthographic,
                                ProjectionMode::Oblique}) {
        camera.mode = mode;
        Ray ray = camera.primaryRay(400, 400);
        assert(finiteVec(ray.origin) && finiteVec(ray.dir));
        assert(near(ray.dir.length(), 1.0f));
    }

    // Casos degenerados devem continuar produzindo raios finitos.
    camera.eye = camera.at;
    camera.up = Vec3(0, 0, 1);
    camera.mode = ProjectionMode::Perspective;
    Ray degenerateRay = camera.primaryRay(10, 10);
    assert(finiteVec(degenerateRay.origin) && finiteVec(degenerateRay.dir));
    assert(near(degenerateRay.dir.length(), 1.0f));

    camera.eye = Vec3(0, 0, 5);
    camera.at = Vec3(0, 0, 0);
    camera.up = Vec3(0, 0, 1); // Up paralelo a direcao de visao
    camera.basis(u, v, w);
    assert(finiteVec(u) && finiteVec(v) && finiteVec(w));
    assert(near(u.length(), 1.0f) && near(v.length(), 1.0f));

    // Reflexao em plano arbitrario: pontos do plano permanecem invariantes.
    const Vec3 normal(0, 1, 1);
    const float d = -2.0f;
    Mat4 mirror = Mat4::mirrorPlane(normal, d);
    Vec3 pointOnPlane(1.0f, 1.0f, 1.0f); // y + z - 2 = 0
    Vec3 reflectedOnPlane = mirror.transformPoint(pointOnPlane);
    assert(near(reflectedOnPlane.x, pointOnPlane.x));
    assert(near(reflectedOnPlane.y, pointOnPlane.y));
    assert(near(reflectedOnPlane.z, pointOnPlane.z));

    // Uma reflexao aplicada duas vezes deve recuperar o ponto original.
    Vec3 point(0.5f, 0.2f, 0.7f);
    Vec3 twice = mirror.transformPoint(mirror.transformPoint(point));
    assert(near(twice.x, point.x));
    assert(near(twice.y, point.y));
    assert(near(twice.z, point.z));

    std::puts("Core tests passed: camera, projections and plane reflection.");
    return 0;
}
