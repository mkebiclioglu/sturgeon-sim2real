"""Smallest possible headless Isaac Sim render: proves Vulkan/RTX works inside the pod."""
import sys, time
t0 = time.time()
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "width": 640, "height": 360})
import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, UsdGeom, UsdLux
stage = omni.usd.get_context().get_stage()
UsdGeom.Cube.Define(stage, "/World/Cube").GetDisplayColorAttr().Set([Gf.Vec3f(0.8, 0.3, 0.1)])
UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(3000)
UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(300)
cam = UsdGeom.Camera.Define(stage, "/World/Cam")
UsdGeom.XformCommonAPI(cam).SetTranslate(Gf.Vec3d(0, 0, 6))
rp = rep.create.render_product("/World/Cam", (640, 360))
rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach(rp)
dep = rep.AnnotatorRegistry.get_annotator("distance_to_camera"); dep.attach(rp)
for _ in range(10):
    rep.orchestrator.step(rt_subframes=4)
img = np.asarray(rgb.get_data()); d = np.asarray(dep.get_data())
print("rgb", img.shape, img.dtype, "mean", img[..., :3].mean(), "depth center", float(d[180, 320]))
import imageio.v3 as iio; iio.imwrite("/work/out/smoke.png", img[..., :3])
print(f"smoke ok in {time.time() - t0:.0f}s")
app.close()
