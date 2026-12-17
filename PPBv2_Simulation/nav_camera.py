"""The simulated navigation stereo camera inside Isaac Sim (import after SimulationApp)."""
import numpy as np
import omni.kit.app
import omni.replicator.core as rep
from pxr import Gf, UsdGeom

import sensors as S

APP = {"headless": True, "width": S.CAM_W, "height": S.CAM_H, "renderer": "RaytracedLighting", "anti_aliasing": 4}
GL = np.diag([1.0, -1.0, -1.0, 1.0])        # optical frame to USD camera (y up, looks along -z)


class StereoCamera:
    def __init__(self, stage, subframes=4):
        self.subframes, self.ops, self.ann = subframes, [], []
        for i in (0, 1):
            c = UsdGeom.Camera.Define(stage, f"/World/nav_cam{i}")
            c.CreateHorizontalApertureAttr(20.955); c.CreateVerticalApertureAttr(20.955 * S.CAM_H / S.CAM_W)
            c.CreateFocalLengthAttr(S.CAM_F * 20.955 / S.CAM_W); c.CreateClippingRangeAttr(Gf.Vec2f(0.05, 2000))
            self.ops.append(UsdGeom.Xformable(c).AddTransformOp())
            an = rep.AnnotatorRegistry.get_annotator("rgb")
            an.attach([rep.create.render_product(f"/World/nav_cam{i}", (S.CAM_W, S.CAM_H))])
            self.ann.append(an)

    def warm_up(self, base):
        self._place(base)
        for _ in range(40):
            omni.kit.app.get_app().update()
        rep.orchestrator.step(rt_subframes=32, delta_time=0.0)

    def _place(self, base):
        t = np.eye(4); t[:3, :3] = S.rot_of(base[3:7]); t[:3, 3] = base[:3]
        for i, op in enumerate(self.ops):
            op.Set(Gf.Matrix4d(*(t @ S.cam_in_base(i) @ GL).T.ravel().tolist()))

    def shoot(self, base):
        """(left, right) RGB for a true base pose [x y z qx qy qz qw]."""
        self._place(base)
        rep.orchestrator.step(rt_subframes=self.subframes, delta_time=0.0)
        return [np.asarray(an.get_data())[..., :3].copy() for an in self.ann]
