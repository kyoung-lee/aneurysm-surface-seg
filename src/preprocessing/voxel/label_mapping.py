import numpy as np
import pandas as pd

POLICY = "aneurysm_priority_v1"
POINT_VESSEL, POINT_ANEURYSM = 0, 1
VOX_BG, VOX_VESSEL, VOX_ANEURYSM, VOX_IGNORE = 0, 1, 2, -1
POINT_TO_VOXEL = {POINT_VESSEL: VOX_VESSEL, POINT_ANEURYSM: VOX_ANEURYSM}


def integrate_vertex_predictions(vids, probs, how="mean_prob"):
    df = pd.DataFrame(dict(vid=np.asarray(vids, np.int64), p=np.asarray(probs, float)))
    if how != "mean_prob":
        raise ValueError(how)
    g = df.groupby("vid").p.agg(["size", "mean"]).rename(columns={"size": "n_obs", "mean": "p_aneurysm"})
    g["pred"] = np.where(g.p_aneurysm >= 0.5, POINT_ANEURYSM, POINT_VESSEL)
    return g.reset_index()


def vertices_to_voxels(vox_vertex, vertex_pred):
    vp = vertex_pred[["vid", "pred"]].drop_duplicates("vid")
    if not set(vp.pred.unique()) <= {POINT_VESSEL, POINT_ANEURYSM}:
        raise ValueError(f"point class ids must be 0/1, got {sorted(vp.pred.unique())}")
    m = vox_vertex[["voxel_id", "vid"]].merge(vp, on="vid", how="left")
    g = m.groupby("voxel_id").agg(
        n_req=("vid", "size"),
        n_pred=("pred", "count"),
        n_pred_aneu=("pred", lambda s: int((s == POINT_ANEURYSM).sum())),
        n_pred_vessel=("pred", lambda s: int((s == POINT_VESSEL).sum())))
    g["n_missing"] = g.n_req - g.n_pred
    a = g.n_pred_aneu > 0
    b = (~a) & (g.n_missing == 0) & (g.n_pred_vessel == g.n_req)
    d = g.n_pred == 0
    g["voxel_pred"] = np.select([a, b], [VOX_ANEURYSM, VOX_VESSEL], VOX_IGNORE)
    g["rule"] = np.select([a, b, d], ["A_any_aneurysm", "B_all_vessel_complete", "D_no_vertex"], "C_partial_no_aneurysm")
    req_v = vox_vertex.vid.unique()
    cov = dict(required_vertices=int(len(req_v)),
               predicted_required_vertices=int(np.isin(req_v, vp.vid.to_numpy()).sum()),
               voxels=int(len(g)), voxels_fully_covered=int((g.n_missing == 0).sum()),
               voxels_undetermined_by_missing=int(((~a) & (g.n_missing > 0)).sum()))
    cov["vertex_coverage"] = cov["predicted_required_vertices"] / max(cov["required_vertices"], 1)
    return g.reset_index(), cov


def check_coverage(cov, min_vertex_coverage=1.0):
    if cov["vertex_coverage"] < min_vertex_coverage:
        raise ValueError(f"vertex coverage {cov['vertex_coverage']:.4f} < {min_vertex_coverage} "
                         f"({cov['predicted_required_vertices']}/{cov['required_vertices']}); "
                         f"{cov['voxels_undetermined_by_missing']} voxels would become undetermined")
    return True
