#!/usr/bin/env python3
"""Write ppbv2.usda: an approximate PPBv2 (Amiga base + sensor tower) for Isaac Sim.

The repository has no CAD or URDF of the robot. Only the antenna baseline
(1.18 m) is a documented figure. Every other dimension and all masses are
estimates scaled from assets/ppbv2.png, so use this model for driving and
visuals, not for calibration or payload work.

Frame: origin on the ground under the centre of the robot, x forward, z up.
"""
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ANTENNA_BASELINE = 1.18          # documented
WHEEL_RADIUS, TYRE_WIDTH = 0.25, 0.17      # estimates from here on
TRACK, WHEELBASE = 1.15, 1.05
BASE_MASS, WHEEL_MASS = 180.0, 15.0
WHEELS = {"fl": (1, 1), "fr": (1, -1), "rl": (-1, 1), "rr": (-1, -1)}

COLOURS = {  # rgb, roughness, metallic
    "cream": ((0.80, 0.77, 0.69), 0.45, 0.0), "alu": ((0.72, 0.73, 0.75), 0.35, 0.85),
    "dark": ((0.045, 0.047, 0.05), 0.5, 0.2), "rubber": ((0.018, 0.018, 0.018), 0.85, 0.0),
    "grey": ((0.62, 0.64, 0.66), 0.5, 0.0), "blue": ((0.01, 0.13, 0.62), 0.4, 0.0),
    "red": ((0.60, 0.02, 0.02), 0.45, 0.0), "white": ((0.88, 0.88, 0.88), 0.35, 0.0),
    "led": ((0.95, 0.62, 0.20), 0.3, 0.0), "screen": ((0.20, 0.25, 0.30), 0.15, 0.0),
    "lens": ((0.01, 0.01, 0.02), 0.05, 0.0), "teal": ((0.02, 0.45, 0.40), 0.4, 0.0),
}


class Builder:
    def __init__(self, path):
        self.st = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(self.st, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(self.st, 1.0)
        self.root = UsdGeom.Xform.Define(self.st, "/ppbv2")
        self.st.SetDefaultPrim(self.root.GetPrim())
        self.n = 0
        self.mats = {k: self._material(k, *v) for k, v in COLOURS.items()}

    def _material(self, name, rgb, rough, metal):
        m = UsdShade.Material.Define(self.st, f"/ppbv2/Looks/{name}")
        s = UsdShade.Shader.Define(self.st, f"/ppbv2/Looks/{name}/s")
        s.CreateIdAttr("UsdPreviewSurface")
        s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))
        s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
        return m

    def mesh(self, parent, pts, faces, mat):
        self.n += 1
        m = UsdGeom.Mesh.Define(self.st, f"{parent}/v{self.n:03d}")
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(pts, np.float32)))
        m.CreateFaceVertexCountsAttr([len(f) for f in faces])
        m.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
        m.CreateSubdivisionSchemeAttr("none")
        m.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(self.mats[mat])
        return m

    def box(self, parent, c, size, mat, R=None):
        h = np.array(size) / 2
        p = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h
        p = (p @ np.array(R).T if R is not None else p) + np.array(c)
        return self.mesh(parent, p, [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], mat)

    def prism(self, parent, xz, y0, y1, mat):
        """Extrude an x-z polygon from y0 to y1."""
        n = len(xz)
        p = [(x, y0, z) for x, z in xz] + [(x, y1, z) for x, z in xz]
        f = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
        f += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        return self.mesh(parent, p, f, mat)

    def lathe(self, parent, profile, axis, centre, mat, n=40):
        """Revolve (radius, height) pairs about 'y' or 'z'."""
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        p = []
        for r, h in profile:
            for t in a:
                q = (r * np.cos(t), h, r * np.sin(t)) if axis == "y" else (r * np.cos(t), r * np.sin(t), h)
                p.append(np.add(q, centre))
        f = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
             for i in range(len(profile) - 1) for j in range(n)]
        return self.mesh(parent, p, f, mat)

    def collider(self, parent, c, size):
        self.n += 1
        q = UsdGeom.Cube.Define(self.st, f"{parent}/c{self.n:03d}")
        q.CreateSizeAttr(1.0)
        q.AddTranslateOp().Set(Gf.Vec3d(*c))
        q.AddScaleOp().Set(Gf.Vec3f(*size))
        q.CreatePurposeAttr("guide")
        UsdPhysics.CollisionAPI.Apply(q.GetPrim())


def rot(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return {"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axis]


def wheel(b, name, sx, sy):
    path = f"/ppbv2/wheel_{name}"
    x = UsdGeom.Xform.Define(b.st, path)
    x.AddTranslateOp().Set(Gf.Vec3d(sx * WHEELBASE / 2, sy * TRACK / 2, WHEEL_RADIUS))
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1))
    UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
    UsdPhysics.MassAPI.Apply(x.GetPrim()).CreateMassAttr(WHEEL_MASS)
    R, w = WHEEL_RADIUS, TYRE_WIDTH / 2
    b.lathe(path, [(R * .62, -w * .8), (R * .80, -w), (R * .91, -w * .85), (R * .93, 0), (R * .91, w * .85),
                   (R * .80, w), (R * .62, w * .8), (R * .62, -w * .8)], "y", (0, 0, 0), "rubber")
    n = 18  # chevron lugs
    for k in range(n):
        for side in (-1, 1):
            a = 2 * np.pi * (k + (0.5 if side > 0 else 0)) / n
            ring = []
            for r in (R * .90, R):
                for da, y in ((-.05, side * w * .02), (.07, side * w * .02), (.27, side * w), (.15, side * w)):
                    ring.append((r * np.cos(a + da), y, r * np.sin(a + da)))
            b.mesh(path, ring, [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)], "rubber")
    b.lathe(path, [(R * .63, -w * .7), (R * .56, -w * .6), (R * .56, w * .6), (R * .63, w * .7)], "y", (0, 0, 0), "dark")
    b.lathe(path, [(0.001, -w * .7), (R * .20, -w * .7), (R * .20, w * .7), (0.001, w * .7)], "y", (0, 0, 0), "alu", 20)
    for k in range(10):
        a = 36 * k
        M = np.array(rot("y", a))
        b.box(path, M @ np.array([R * .38, sy * w * .35, 0]), (R * .40, .02, .018), "dark", M)
    # A sphere, not a cylinder: PhysX's cylinder-on-plane friction gave skid-steer turn rates
    # between 11 and 50 % of the wheel command depending on the time step. A sphere gives 51 %
    # throughout, close to the 55 % Coulomb friction predicts. It is wider than the tyre drawn.
    c = UsdGeom.Sphere.Define(b.st, f"{path}/tyre_collider")
    c.CreateRadiusAttr(R); c.CreatePurposeAttr("guide")
    UsdPhysics.CollisionAPI.Apply(c.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(c.GetPrim()).Bind(b.tyre, UsdShade.Tokens.weakerThanDescendants, "physics")

    j = UsdPhysics.RevoluteJoint.Define(b.st, f"/ppbv2/joints/wheel_{name}")
    j.CreateBody0Rel().SetTargets(["/ppbv2/base_link"]); j.CreateBody1Rel().SetTargets([path])
    j.CreateAxisAttr("Y")
    j.CreateLocalPos0Attr(Gf.Vec3f(sx * WHEELBASE / 2, sy * TRACK / 2, WHEEL_RADIUS))
    j.CreateLocalPos1Attr(Gf.Vec3f(0)); j.CreateLocalRot0Attr(Gf.Quatf(1)); j.CreateLocalRot1Attr(Gf.Quatf(1))
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    d.CreateTypeAttr("force"); d.CreateStiffnessAttr(0.0); d.CreateDampingAttr(20.0)
    d.CreateMaxForceAttr(250.0); d.CreateTargetVelocityAttr(0.0)


def base(b):
    p = "/ppbv2/base_link"
    x = UsdGeom.Xform.Define(b.st, p)
    x.AddTranslateOp().Set(Gf.Vec3d(0)); x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1))
    UsdPhysics.RigidBodyAPI.Apply(x.GetPrim())
    m = UsdPhysics.MassAPI.Apply(x.GetPrim())
    m.CreateMassAttr(BASE_MASS); m.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0.70))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(45, 45, 45)); m.CreatePrincipalAxesAttr(Gf.Quatf(1))
    R = WHEEL_RADIUS
    for name, (sx, sy) in WHEELS.items():  # fairings, hub, battery pack
        wx, wy = sx * WHEELBASE / 2, sy * TRACK / 2
        poly = [(wx - .17, .74), (wx + .17, .74), (wx + .16, .56), (wx + .075, .20), (wx - .075, .20), (wx - .16, .56)]
        for side in (-1, 1):
            y = wy + side * .118
            b.prism(p, poly, y - .007, y + .007, "cream")
        b.box(p, (wx, wy, .745), (.35, .25, .02), "cream")
        b.box(p, (wx - sx * .165, wy, .64), (.012, .23, .20), "cream")
        b.box(p, (wx + sx * .15, wy, .60), (.13, .19, .085), "dark")
        b.box(p, (wx + sx * .15, wy, .648), (.135, .17, .012), "teal" if sy < 0 else "red")
        for s in (-1, 1):
            b.box(p, (wx + sx * .16, wy + s * .075, .705), (.17, .055, .06), "dark")
        b.collider(p, (wx, wy, .62), (.34, .26, .24))
    for sx in (-1, 1):  # crossbeams
        b.box(p, (sx * WHEELBASE / 2, 0, .785), (.055, TRACK + .42, .055), "dark")
        b.box(p, (sx * .28, 0, .785), (.045, TRACK + .36, .045), "alu")
        for sy in (-1, 1):
            b.box(p, (sx * WHEELBASE / 2, sy * TRACK / 2, .80), (.10, .18, .05), "dark")
            b.box(p, (sx * .28, sy * .42, .80), (.075, .10, .055), "dark")
    for sy in (-1, 1):
        b.box(p, (0, sy * .26, .835), (WHEELBASE + .12, .045, .045), "alu")
    b.collider(p, (0, 0, .79), (WHEELBASE + .06, TRACK + .42, .09))
    tx, ty, z0, z1 = .25, .26, .85, 1.72  # tower
    for sx in (-1, 1):
        for sy in (-1, 1):
            b.box(p, (sx * tx, sy * ty, (z0 + z1) / 2), (.045, .045, z1 - z0), "alu")
        for z in (1.02, 1.27, z1 - .02):
            b.box(p, (sx * tx, 0, z), (.04, 2 * ty, .04), "alu")
    for sy in (-1, 1):
        for z in (1.02, 1.27, z1 - .02):
            b.box(p, (0, sy * ty, z), (2 * tx, .04, .04), "alu")
    b.collider(p, (0, 0, 1.28), (.56, .58, .90))
    b.box(p, (-.10, 0, 1.43), (.20, .38, .46), "grey")
    b.box(p, (-.10, .21, 1.43), (.14, .04, .26), "dark")
    b.box(p, (-.02, .10, .93), (.24, .20, .14), "red")
    b.box(p, (-.02, -.10, .93), (.26, .16, .15), "dark")
    b.box(p, (-.25, -.31, 1.45), (.07, .05, .14), "dark")  # radio with two whips
    for d in (-.015, .02):
        b.box(p, (-.25 + d, -.31, 1.63), (.012, .012, .24), "dark")
    b.box(p, (WHEELBASE / 2 + .03, -.05, .92), (.04, .04, .26), "alu")  # console
    T = np.array(rot("y", -22))
    c = np.array([WHEELBASE / 2 + .05, -.05, 1.09])
    b.box(p, c, (.07, .27, .20), "dark", T)
    b.box(p, c + T @ np.array([.037, 0, 0]), (.004, .21, .135), "screen", T)
    for sy in (-1, 1):  # side-facing stereo strobe units
        y = sy * .50
        b.box(p, (0, sy * .36, 1.27), (.05, .22, .045), "alu")
        b.box(p, (0, y - sy * .035, 1.27), (.30, .05, .22), "blue")
        b.box(p, (0, y + sy * .015, 1.27), (.33, .06, .25), "dark")
        f = y + sy * .048
        for dz in (-.058, .058):
            b.box(p, (0, f + sy * .008, 1.27 + dz), (.20, .03, .014), "blue")
        for dx in (-.093, .093):
            b.box(p, (dx, f + sy * .008, 1.27), (.014, .03, .13), "blue")
        for dx in (-.045, .045):
            b.lathe(p, [(.024, 0), (.024, sy * .02), (.001, sy * .02)], "y", (dx, f, 1.27), "lens", 20)
        for lx, lz in [(-.12, .09), (-.04, .095), (.04, .095), (.12, .09), (-.12, -.09), (-.04, -.095), (.04, -.095),
                       (.12, -.09), (-.135, .03), (-.135, -.03), (.135, .03), (.135, -.03)]:
            b.lathe(p, [(.017, 0), (.017, sy * .004), (.001, sy * .004)], "y", (lx, f, 1.27 + lz), "led", 14)
        b.collider(p, (0, sy * .48, 1.27), (.33, .16, .25))
        ay = sy * ANTENNA_BASELINE / 2  # GNSS antennas
        b.box(p, (0, sy * (ty + .59) / 2, 1.70), (.04, .59 - ty, .04), "alu")
        b.lathe(p, [(.030, 1.70), (.034, 1.745), (.078, 1.765)], "z", (0, ay, 0), "dark")
        b.lathe(p, [(.078, 1.765), (.081, 1.772), (.078, 1.780)], "z", (0, ay, 0), "red")
        b.lathe(p, [(.078, 1.780), (.066, 1.797), (.040, 1.808), (.001, 1.812)], "z", (0, ay, 0), "white")
        b.collider(p, (0, ay, 1.75), (.16, .16, .12))


def main(path):
    b = Builder(path)
    UsdPhysics.ArticulationRootAPI.Apply(b.root.GetPrim())
    b.tyre = UsdShade.Material.Define(b.st, "/ppbv2/Looks/tyre_physics")
    t = UsdPhysics.MaterialAPI.Apply(b.tyre.GetPrim())
    t.CreateStaticFrictionAttr(0.8); t.CreateDynamicFrictionAttr(0.7); t.CreateRestitutionAttr(0.0)
    base(b)
    for name, (sx, sy) in WHEELS.items():
        wheel(b, name, sx, sy)
    b.st.Save()
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1])
