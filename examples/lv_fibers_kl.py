"""LV fibre uncertainty with KL random fields, end to end, without FEniCS/ldrb.

Pipeline (port of legacy/cardiac_lv with the fixes listed in legacy/README.md):
  mesh -> endo/epi/base tags -> rule-based fibres (Bayer 2012, +60/-60 deg)
  -> KL of the perturbation angle (squared exponential, full 3D distance)
  -> rotate the fibre frame about 1-3 axes (isotropic or anisotropic)
  -> helix-angle and MDI statistics -> VTU files for ParaView.

Usage:
  python examples/lv_fibers_kl.py            # legacy LV mesh (data/meshes, 1786 nodes)
  python examples/lv_fibers_kl.py --generated   # built-in ellipsoid mesh
"""

import argparse
import os

import numpy as np

import klfields as kf
from klfields import mesh as km
from klfields.applications import lv
from klfields.applications.fibers import helix_angle, mean_dispersion_index, perturb_frame, sample_frame_angles

p = argparse.ArgumentParser()
p.add_argument("--generated", action="store_true", help="use the built-in ellipsoid mesh")
p.add_argument("--samples", type=int, default=4)
p.add_argument("--modes", type=int, default=64)
p.add_argument("--out", default="outputs/lv_fibers_kl")
args = p.parse_args()

# 1. mesh + boundaries -------------------------------------------------------
if args.generated:
    mesh = lv.lv_ellipsoid(n_long=20, n_circ=40, n_trans=5)
else:
    mesh = km.read("data/meshes/LV_mesh_3_6395/mesh_3_6395.xml")
    lv.mark_lv_boundaries(mesh)  # legacy Make_SubDomains rule
print(f"mesh: {mesh.n_points} nodes, {len(mesh.cells)} tets; "
      + ", ".join(f"{k}={len(v)}" for k, v in mesh.facet_tags.items()))

# 2. reference fibres ----------------------------------------------------------
fb = lv.rule_based_fibers(mesh, alpha_endo=60, alpha_epi=-60)

# 3. KL of the angle fields (units: metres, radians) ---------------------------
#    isotropic: one KL reused for every perturbed axis
#    anisotropic: helix angle (rotation about s, transmural) and transverse angle
#    (rotation about n, out of the wall plane) get different statistics
kl_s = kf.solve(mesh, kf.SquaredExponential(sigma=0.10, length_scale=0.005), args.modes)  # helix
kl_n = kf.solve(mesh, kf.SquaredExponential(sigma=0.05, length_scale=0.010), args.modes)  # transverse
for name, k in (("s/helix", kl_s), ("n/transverse", kl_n)):
    print(f"KL[{name}]: {k.n_modes} modes capture {100 * k.variance_fraction()[-1]:.1f}% of the variance "
          f"({k.info['method']}, {k.info['backend']})")

studies = {
    "helix": sample_frame_angles(kl_s, axes=("s",), n_samples=args.samples, rng=1),
    "iso_sn": sample_frame_angles(kl_s, axes=("s", "n"), n_samples=args.samples, rng=2),
    "aniso_sn": sample_frame_angles({"s": kl_s, "n": kl_n}, n_samples=args.samples, rng=3),
}

# 4. perturb, measure, write ----------------------------------------------------
radius = np.max(np.linalg.norm(mesh.points[mesh.cells[:, 1:]] - mesh.points[mesh.cells[:, :1]], axis=2))  # ~hmax
mdi0 = mean_dispersion_index(mesh.points, fb.f, radius)
os.makedirs(args.out, exist_ok=True)
point_data = {"f0": fb.f, "s0": fb.s, "transmural": fb.transmural, "helix0": fb.helix, "mdi0": mdi0}

print(f"\nreference: MDI mean {mdi0.mean():.4f}")
print(f"{'study':>9} | {'|d helix| mean (deg)':>20} | {'MDI mean':>9} | {'MDI drop vs ref':>15}")
for study, angles in studies.items():
    dh, md = [], []
    for i in range(args.samples):
        f, s, n = perturb_frame(fb.f, fb.s, fb.n, angles={ax: a[i] for ax, a in angles.items()})
        h = helix_angle(f, fb.e_c, fb.e_l)
        mdi = mean_dispersion_index(mesh.points, f, radius)
        dh.append(np.abs(h - fb.helix).mean())
        md.append(mdi.mean())
        if i == 0:
            point_data.update({f"f_{study}": f, f"mdi_{study}": mdi,
                               **{f"angle_{study}_{ax}": a[i] for ax, a in angles.items()}})
    print(f"{study:>9} | {np.mean(dh):20.2f} | {np.mean(md):9.4f} | {mdi0.mean() - np.mean(md):15.4f}")

from klfields.io import write_vtu  # noqa: E402

path = os.path.join(args.out, "lv_generated.vtu" if args.generated else "lv_legacy.vtu")
write_vtu(path, mesh, point_data)
print(f"\nwrote {path}")
