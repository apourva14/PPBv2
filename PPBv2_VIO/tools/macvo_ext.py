"""PPBv2 additions to MAC-VO, registered by name; the pinned MAC-VO clone stays unmodified.

Import after MAC-VO's root is on sys.path (macvo_serial.py does). Defining a subclass
registers it in MAC-VO's SubclassRegistry, so a profile selects it by `type:` exactly like
an upstream module. The optimizer's child process (parallel: true) re-imports this module
by name, which works because spawn hands it the parent's sys.path.

SpreadCovSelector_NoDepth   keypoint selector
    Same candidates as upstream CovAwareSelector_NoDepth (non-maximum-suppressed pixels
    with a low predicted flow covariance, away from the border), but picked evenly over a
    grid_rows x grid_cols grid instead of uniformly at random. Random picking follows the
    candidate density, which in crop rows is the textured ground close to the robot; the
    far field (upper rows of the image) is what constrains rotation. Cells with fewer
    candidates than their share give the rest to the other cells.

TwoFrame_PGO_Cov            optimizer
    Upstream TwoFrame_PGO, solved identically, plus the 6x6 information matrix of the
    solved pose at the optimum: H = sum_i w_i J_i^T W_i J_i, with W_i the inverse of
    MAC-VO's per-match covariance (what the solver weights with) and w_i the robust
    (Huber) weight the solver applied (FastTriggs: w_i = rho'(|r_i|^2)). Both the
    robust and the plain (w_i = 1) information are kept. Perturbation convention is
    pypose's: T_true = Exp(delta) T, delta = [translation, rotation] in MAC-VO's world.
    The previous frame is fixed in a two-frame solve, so this is the uncertainty of the
    frame-to-frame motion; ppb_vio.lib.macvo_frames turns it into IMU-frame covariances.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from Module.KeypointSelector import CovAwareSelector_NoDepth
from Module.Optimization.PyposeOptimizers import AnalyticModule, LM_analytic
from Module.Optimization.TwoFramePGO.Graphs import GraphInput, GraphOutput
from Module.Optimization.TwoFramePGO.Optimizer import TwoFrame_PGO
from pypose.optim.scheduler import StopOnPlateau


def spread_pick(candidates_vu, num_point, height, width, rows, cols):
    """Up to `num_point` of the (N, 2) [v, u] candidates, balanced over a rows x cols grid.

    Candidates are shuffled, ranked within their cell, and taken in rank order (all cells'
    first pick, then all second picks, ...), ties broken at random, so empty or sparse
    cells hand their share to the others. Returns (M, 2) [v, u].
    """
    n = candidates_vu.size(0)
    if n <= num_point:
        return candidates_vu
    cand = candidates_vu[torch.randperm(n, device=candidates_vu.device)]
    cell = (cand[:, 0] * rows // height).clamp(max=rows - 1) * cols \
        + (cand[:, 1] * cols // width).clamp(max=cols - 1)
    order = torch.argsort(cell, stable=True)
    sorted_cell = cell[order]
    first = torch.ones_like(sorted_cell, dtype=torch.bool)
    first[1:] = sorted_cell[1:] != sorted_cell[:-1]
    start = torch.cummax(torch.where(first, torch.arange(n, device=cand.device),
                                     torch.zeros_like(sorted_cell)), dim=0).values
    rank = torch.empty_like(sorted_cell)
    rank[order] = torch.arange(n, device=cand.device) - start
    key = rank.double() + 0.5 * torch.rand(n, device=cand.device, dtype=torch.double)
    return cand[torch.argsort(key)[:num_point]]


class SpreadCovSelector_NoDepth(CovAwareSelector_NoDepth):
    @torch.inference_mode()
    def select_point(self, frame, numPoint, depth0_est, depth1_est, match_est):
        if match_est is None or match_est.cov is None:
            return self.fallback_grid_selector.select_point(
                frame, numPoint, depth0_est, depth1_est, match_est)
        # Candidate mask: upstream CovAwareSelector_NoDepth.select_point, unchanged.
        flow_cov_map = match_est.cov.to(self.config.device)
        quality_map = (flow_cov_map[:, 0] + flow_cov_map[:, 1]
                       - 2 * flow_cov_map[:, 2]).unsqueeze(1)
        quality_map_erode = -torch.nn.functional.max_pool2d(
            -quality_map, kernel_size=self.config.kernel_size, stride=1,
            padding=(self.config.kernel_size // 2))
        quality_nms = torch.logical_and(quality_map == quality_map_erode, ~quality_map.isnan())
        mw = self.config.mask_width
        border_mask = torch.zeros_like(quality_nms, dtype=torch.bool)
        border_mask[..., mw:-mw, mw:-mw] = True
        flow_cov_thresh = min(self.config.max_match_cov,
                              quality_map[quality_nms].median().item() * 1.5)
        point_mask = quality_nms & border_mask & (quality_map < flow_cov_thresh)
        if match_est.mask is not None:
            point_mask = point_mask & match_est.mask.to(point_mask.device)
        # Ours: spread the picks over the image instead of uniform random.
        candidates = torch.nonzero(point_mask, as_tuple=False)[:, 2:]    # [v, u]
        picked = spread_pick(candidates, numPoint, frame.height, frame.width,
                             self.config.grid_rows, self.config.grid_cols)
        return picked.roll(shifts=1, dims=1)                             # [u, v]

    @classmethod
    def is_valid_config(cls, config: SimpleNamespace | None) -> None:
        cls._enforce_config_spec(config, {
            "device": lambda dev: isinstance(dev, str) and (("cuda" in dev) or (dev == "cpu")),
            "mask_width": lambda m: isinstance(m, int) and m > 0,
            "kernel_size": lambda k: isinstance(k, int) and k > 0 and (k % 2 == 1),
            "max_match_cov": lambda c: isinstance(c, (int, float)) and c > 0.,
            "grid_rows": lambda r: isinstance(r, int) and r > 0,
            "grid_cols": lambda c: isinstance(c, int) and c > 0,
        })


@dataclass
class GraphOutputInfo(GraphOutput):
    # (6, 6) information of the solved pose, pypose left perturbation [translation, rotation].
    info_robust: torch.Tensor
    info_plain: torch.Tensor


def pose_information(graph, huber_delta):
    """(robust, plain) 6x6 information at the graph's current pose (analytic graphs)."""
    residual = graph()                                   # (N, k); refreshes pos_Tc
    n, k = residual.shape
    jac = graph.jacobian()[:, :6].reshape(n, k, 6)       # 7th column is pypose padding
    weight = torch.linalg.pinv(graph.covariance_array().to(residual))
    sq = residual.square().sum(-1)
    robust_w = torch.where(sq.sqrt() < huber_delta, torch.ones_like(sq),
                           huber_delta / sq.sqrt().clamp_min(1e-12))
    jwj = jac.transpose(1, 2) @ weight @ jac             # (N, 6, 6)
    return (robust_w[:, None, None] * jwj).sum(0), jwj.sum(0)


class TwoFrame_PGO_Cov(TwoFrame_PGO):
    def __init__(self, config):
        super().__init__(config)
        # frame index -> (robust, plain) information; filled in the main process.
        self.pose_information = {}

    @staticmethod
    def _optimize(context, graph_data: GraphInput):
        # Upstream TwoFrame_PGO._optimize (timers dropped), then the information matrix.
        graph = context["pose_graph_class"](graph_data).to(
            device=torch.device(context["device"]), dtype=torch.double)
        if not isinstance(graph, AnalyticModule):
            raise ValueError("TwoFrame_PGO_Cov needs an analytic graph (autodiff: false)")
        optimizer = LM_analytic(graph, min=1e-6, **context["optimizer_cfg"])
        scheduler = StopOnPlateau(optimizer, steps=10, patience=2, decreasing=1e-5, verbose=False)
        while scheduler.continual():
            weight = torch.block_diag(*(
                torch.pinverse(graph.covariance_array().to(context["device"]).double())))
            loss = optimizer.step(input=(), weight=weight)
            scheduler.step(loss)
        out = graph.write_back()
        with torch.no_grad():
            info_robust, info_plain = pose_information(
                graph, context["optimizer_cfg"]["kernel"].delta)
        return context, GraphOutputInfo(motion=out.motion, from_idx=out.from_idx,
                                        frame_idx=out.frame_idx,
                                        info_robust=info_robust, info_plain=info_plain)

    def write_graph_data(self, result, global_map) -> None:
        if result is None:
            return
        super().write_graph_data(result, global_map)
        self.pose_information[int(result.frame_idx.reshape(-1)[0])] = (
            result.info_robust.detach().cpu().double().numpy(),
            result.info_plain.detach().cpu().double().numpy())
