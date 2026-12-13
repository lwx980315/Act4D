# Modified for Act4D from hustvl/4DGaussians.
"""4D Gaussian deformation with Motion-Adaptive Residual Deformation (MARD)."""

import torch
import torch.nn as nn
import torch.nn.init as init

from scene.grid import DenseGrid
from scene.hexplane import HexPlaneField
from utils.graphics_utils import batch_quaternion_multiply


class Deformation(nn.Module):
    def __init__(self, D=8, W=256, input_ch=27, input_ch_time=9, grid_pe=0, skips=[], args=None):
        super(Deformation, self).__init__()
        self.D = D
        self.W = W
        self.input_ch = input_ch
        self.input_ch_time = input_ch_time
        self.skips = skips
        self.grid_pe = grid_pe
        self.no_grid = args.no_grid
        self.grid = HexPlaneField(args.bounds, args.kplanes_config, args.multires)
        self.args = args
        if self.args.empty_voxel:
            self.empty_voxel = DenseGrid(channels=1, world_size=[64, 64, 64])
        if self.args.static_mlp:
            self.static_mlp = nn.Sequential(
                nn.ReLU(), nn.Linear(self.W, self.W), nn.ReLU(), nn.Linear(self.W, 1)
            )

        self.ratio = 0
        self.use_mard = getattr(args, "use_mard", False)
        self.create_net()

    @property
    def get_aabb(self):
        return self.grid.get_aabb

    def set_aabb(self, xyz_max, xyz_min):
        print("Deformation field bounds:", xyz_min, xyz_max)
        self.grid.set_aabb(xyz_max, xyz_min)
        if self.args.empty_voxel:
            self.empty_voxel.set_aabb(xyz_max, xyz_min)

    def create_net(self):
        grid_out_dim = self.grid.feat_dim * (3 if self.grid_pe != 0 else 1)
        layers = [nn.Linear(4 if self.no_grid else grid_out_dim, self.W)]
        for _ in range(self.D - 1):
            layers.extend([nn.ReLU(), nn.Linear(self.W, self.W)])
        self.feature_out = nn.Sequential(*layers)

        def head(output_dim):
            return nn.Sequential(
                nn.ReLU(),
                nn.Linear(self.W, self.W),
                nn.ReLU(),
                nn.Linear(self.W, output_dim),
            )

        self.pos_deform = head(3)
        self.scales_deform = head(3)
        self.rotations_deform = head(4)
        self.opacity_deform = head(1)
        self.shs_deform = head(16 * 3)

        if self.use_mard:
            self.gate_mlp = nn.Sequential(
                nn.Linear(grid_out_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid(),
            )
            # Keep the residual head's original name for checkpoint compatibility.
            self.pos_deform_high = head(3)
            nn.init.zeros_(self.pos_deform_high[-1].weight)
            nn.init.zeros_(self.pos_deform_high[-1].bias)

    def apply_mard(self, hidden, grid_feature):
        """Apply Motion-Adaptive Residual Deformation (MARD).

        The spatiotemporal gate eta is a scalar per Gaussian and frame.
        It scales only the residual in the position update. The other
        attribute heads reuse eta to scale their full offsets.
        """
        eta = self.gate_mlp(grid_feature)
        if self.args.no_dx:
            return None, eta
        dx_base = self.pos_deform(hidden)
        dx_residual = self.pos_deform_high(hidden)
        return dx_base + eta * dx_residual, eta

    def query_time(self, rays_pts_emb, scales_emb, rotations_emb, time_feature, time_emb):
        if self.no_grid:
            hidden = torch.cat([rays_pts_emb[:, :3], time_emb[:, :1]], -1)
            grid_feature = None
        else:
            grid_feature = self.grid(rays_pts_emb[:, :3], time_emb[:, :1])
            if self.grid_pe > 1:
                grid_feature = poc_fre(grid_feature, self.grid_pe)
            hidden = torch.cat([grid_feature], -1)
        hidden = self.feature_out(hidden)

        return hidden, grid_feature

    @property
    def get_empty_ratio(self):
        return self.ratio

    def forward(
        self,
        rays_pts_emb,
        scales_emb=None,
        rotations_emb=None,
        opacity=None,
        shs_emb=None,
        time_feature=None,
        time_emb=None,
    ):
        if time_emb is None:
            return self.forward_static(rays_pts_emb[:, :3])
        else:
            return self.forward_dynamic(
                rays_pts_emb,
                scales_emb,
                rotations_emb,
                opacity,
                shs_emb,
                time_feature,
                time_emb,
            )

    def forward_static(self, rays_pts_emb):
        grid_feature = self.grid(rays_pts_emb[:, :3])
        dx = self.static_mlp(grid_feature)
        return rays_pts_emb[:, :3] + dx

    def forward_dynamic(
        self,
        rays_pts_emb,
        scales_emb,
        rotations_emb,
        opacity_emb,
        shs_emb,
        time_feature,
        time_emb,
    ):
        hidden, grid_feature = self.query_time(
            rays_pts_emb, scales_emb, rotations_emb, time_feature, time_emb
        )
        if self.args.static_mlp:
            mask = self.static_mlp(hidden)
        elif self.args.empty_voxel:
            mask = self.empty_voxel(rays_pts_emb[:, :3])
        else:
            mask = torch.ones_like(opacity_emb[:, 0]).unsqueeze(-1)

        if self.use_mard:
            dx, eta = self.apply_mard(hidden, grid_feature)
        elif not self.args.no_dx:
            dx = self.pos_deform(hidden)

        pts = rays_pts_emb[:, :3]
        if not self.args.no_dx:
            pts = pts * mask + dx

        scales = scales_emb[:, :3]
        if not self.args.no_ds:
            ds = self.scales_deform(hidden)
            scales = scales * mask + (eta * ds if self.use_mard else ds)

        rotations = rotations_emb[:, :4]
        if not self.args.no_dr:
            dr = self.rotations_deform(hidden)
            if self.args.apply_rotation:
                rotations = batch_quaternion_multiply(rotations_emb, dr)
            else:
                rotations = rotations + (eta * dr if self.use_mard else dr)

        opacity = opacity_emb[:, :1]
        if not self.args.no_do:
            do = self.opacity_deform(hidden)
            opacity = opacity * mask + (eta * do if self.use_mard else do)

        shs = shs_emb
        if not self.args.no_dshs:
            dshs = self.shs_deform(hidden).reshape([shs_emb.shape[0], 16, 3])
            shs = shs_emb * mask.unsqueeze(-1) + (
                eta.unsqueeze(-1) * dshs if self.use_mard else dshs
            )

        return pts, scales, rotations, opacity, shs

    def get_mlp_parameters(self):
        parameter_list = []
        for name, param in self.named_parameters():
            if "grid" not in name:
                parameter_list.append(param)
        return parameter_list

    def get_grid_parameters(self):
        parameter_list = []
        for name, param in self.named_parameters():
            if "grid" in name:
                parameter_list.append(param)
        return parameter_list


class deform_network(nn.Module):
    def __init__(self, args):
        super(deform_network, self).__init__()
        net_width = args.net_width
        timebase_pe = args.timebase_pe
        defor_depth = args.defor_depth
        posbase_pe = args.posebase_pe
        scale_rotation_pe = args.scale_rotation_pe
        opacity_pe = args.opacity_pe
        timenet_width = args.timenet_width
        timenet_output = args.timenet_output
        grid_pe = args.grid_pe
        times_ch = 2 * timebase_pe + 1
        self.timenet = nn.Sequential(
            nn.Linear(times_ch, timenet_width),
            nn.ReLU(),
            nn.Linear(timenet_width, timenet_output),
        )
        self.deformation_net = Deformation(
            W=net_width,
            D=defor_depth,
            input_ch=3 + 6 * posbase_pe,
            grid_pe=grid_pe,
            input_ch_time=timenet_output,
            args=args,
        )
        self.register_buffer("time_poc", torch.FloatTensor([(2**i) for i in range(timebase_pe)]))
        self.register_buffer("pos_poc", torch.FloatTensor([(2**i) for i in range(posbase_pe)]))
        self.register_buffer(
            "rotation_scaling_poc",
            torch.FloatTensor([(2**i) for i in range(scale_rotation_pe)]),
        )
        self.register_buffer("opacity_poc", torch.FloatTensor([(2**i) for i in range(opacity_pe)]))
        self.apply(initialize_weights)
        # Xavier initialization runs recursively, so restore MARD's zero start.
        if getattr(self.deformation_net, "use_mard", False) and hasattr(
            self.deformation_net, "pos_deform_high"
        ):
            nn.init.zeros_(self.deformation_net.pos_deform_high[-1].weight)
            nn.init.zeros_(self.deformation_net.pos_deform_high[-1].bias)

    def forward(self, point, scales=None, rotations=None, opacity=None, shs=None, times_sel=None):
        return self.forward_dynamic(point, scales, rotations, opacity, shs, times_sel)

    @property
    def get_aabb(self):
        return self.deformation_net.get_aabb

    @property
    def get_empty_ratio(self):
        return self.deformation_net.get_empty_ratio

    def forward_static(self, points):
        points = self.deformation_net(points)
        return points

    def forward_dynamic(
        self, point, scales=None, rotations=None, opacity=None, shs=None, times_sel=None
    ):
        point_emb = poc_fre(point, self.pos_poc)
        scales_emb = poc_fre(scales, self.rotation_scaling_poc)
        rotations_emb = poc_fre(rotations, self.rotation_scaling_poc)
        means3D, scales, rotations, opacity, shs = self.deformation_net(
            point_emb, scales_emb, rotations_emb, opacity, shs, None, times_sel
        )
        return means3D, scales, rotations, opacity, shs

    def get_mlp_parameters(self):
        return self.deformation_net.get_mlp_parameters() + list(self.timenet.parameters())

    def get_grid_parameters(self):
        return self.deformation_net.get_grid_parameters()


def initialize_weights(m):
    if isinstance(m, nn.Linear):
        init.xavier_uniform_(m.weight, gain=1)
        if m.bias is not None:
            init.xavier_uniform_(m.weight, gain=1)


def poc_fre(input_data, poc_buf):
    input_data_emb = (input_data.unsqueeze(-1) * poc_buf).flatten(-2)
    input_data_sin = input_data_emb.sin()
    input_data_cos = input_data_emb.cos()
    input_data_emb = torch.cat([input_data, input_data_sin, input_data_cos], -1)
    return input_data_emb
