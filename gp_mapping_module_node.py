#!/usr/bin/env python3
import numpy as np
from time import time as wall_time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import Header
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import Pose
from tf2_ros import Buffer, TransformListener

import math
import torch
import gpytorch
from gpytorch.means import ConstantMean
from gpytorch.kernels import ScaleKernel, InducingPointKernel, RQKernel
from gpytorch.distributions import MultivariateNormal


class SGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood, inducing_points):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean()

        num_inducing_pts = inducing_points
        step = max(1, int(train_x.shape[0] / num_inducing_pts))
        initial_pts = range(0, train_x.shape[0], step)
        inducing_variable = train_x[[i for i in initial_pts], :]

        self.base_covar_module = ScaleKernel(
            RQKernel(lengthscale=torch.tensor([0.7, 0.7]), alpha=torch.tensor([10.0]))
        )
        self.covar_module = InducingPointKernel(
            self.base_covar_module, inducing_points=inducing_variable, likelihood=likelihood
        )
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)

class GPMappingModuleNode(Node):
    def __init__(self):
        super().__init__('gp_mapping_module')

        # Params (match your ROS1 defaults)
        self.declare_parameter('cloud_topic', '/cloud_registered_body')
        self.declare_parameter('frame_id', 'body')
        self.declare_parameter('resolution', 0.2)
        self.declare_parameter('length_in_x', 10.0)
        self.declare_parameter('length_in_y', 10.0)
        self.declare_parameter('inducing_points', 500)
        self.declare_parameter('max_range_m', 5.0)
        self.declare_parameter('training_iterations', 1)
        self.declare_parameter('z_min', -0.8)      # meters in body frame
        self.declare_parameter('z_max', 0.4)
        self.declare_parameter('fov_deg', 180.0)   # horizontal sector used for GP (optional)
        self.declare_parameter('max_points', 12000)

        # TF for odom <- body
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'body')

        # Cost tuning
        self.declare_parameter('mag_max', 1.0)
        self.declare_parameter('unc_max', 0.5)
        self.declare_parameter('unc_unknown_thresh', 0.35)
        self.declare_parameter('w_mag', 0.9)
        self.declare_parameter('w_unc', 0.1)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.get_logger().info(f'Using device: {self.device}')

        # Publishers
        self.pub_elev = self.create_publisher(PointCloud2, '/elevation_pcl', 1)
        self.pub_mag  = self.create_publisher(PointCloud2, '/magnitude', 1)
        self.pub_unc  = self.create_publisher(PointCloud2, '/uncertainty', 1)
        qos_costmap = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self.pub_costmap = self.create_publisher(OccupancyGrid, '/gp_costmap', qos_costmap)

        # Output cloud fields (simple contiguous layout)
        self.fields_out = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        self.declare_parameter('unkown_percentile', 95.0) #masks top 5% uncertainty
        cloud_topic = self.get_parameter('cloud_topic').value
        self.sub = self.create_subscription(PointCloud2, cloud_topic, self.cloud_cb, 1)

        self.get_logger().info(f'Subscribed to: {cloud_topic}')
        self.get_logger().info('Publishing: /elevation_pcl, /magnitude, /uncertainty, /gp_costmap')

    def sampling_grid(self, resolution, x_length, y_length):
        x_range = x_length / 2.0
        y_range = y_length / 2.0

        x_s = np.arange(-x_range, x_range, resolution, dtype=np.float32)
        y_s = np.arange(-y_range, y_range, resolution, dtype=np.float32)

        X, Y = np.meshgrid(x_s, y_s)  # (H,W)
        grid = np.stack([X.ravel(), Y.ravel()], axis=1).astype(np.float32)

        return grid, x_s, y_s

    def cloud_cb(self, msg: PointCloud2):
        t0 = wall_time()

        # Read points
        try:
            pts = pc2.read_points_numpy(
                msg,
                field_names=('x', 'y', 'z', 'intensity'),
                skip_nans=True
            )
        except Exception as e:
            self.get_logger().error(f'PointCloud2 parse failed: {e}')
            return

        pcl = np.asarray(pts, dtype=np.float32)  # (N,4)
        if pcl.shape[0] < 50:
            return

        # Crop by range in body frame
        max_range = float(self.get_parameter('max_range_m').value)
        x = pcl[:, 0]
        y = pcl[:, 1]
        z = pcl[:, 2]
        dist = np.sqrt(x * x + y * y + z * z)
        keep = dist <= max_range

        x = x[keep].reshape(-1, 1)
        y = y[keep].reshape(-1, 1)
        z = z[keep].reshape(-1, 1)
        # Height filter (remove overhead returns)
        z_min = float(self.get_parameter('z_min').value)
        z_max = float(self.get_parameter('z_max').value)
        z1 = z.reshape(-1)
        keep_z = (z1 >= z_min) & (z1 <= z_max)

        x = x[keep_z]
        y = y[keep_z]
        z = z[keep_z]

        # Optional: forward FOV sector in body frame (reduce compute + focus in front)
        fov_deg = float(self.get_parameter('fov_deg').value)
        if fov_deg < 360.0:
            ang = np.arctan2(y, x)
            half = np.deg2rad(fov_deg) / 2.0
            keep_fov = np.abs(ang) <= half
            x = x[keep_fov]
            y = y[keep_fov]
            z = z[keep_fov]

        # Cap points to keep GP realtime
        max_points = int(self.get_parameter('max_points').value)
        n = x.shape[0]
        if n > max_points:
            idx = np.random.choice(n, max_points, replace=False)
            x = x[idx]
            y = y[idx]
            z = z[idx]


        if x.shape[0] < 50:
            return

        # Grid in body frame
        res = float(self.get_parameter('resolution').value)
        x_len = float(self.get_parameter('length_in_x').value)
        y_len = float(self.get_parameter('length_in_y').value)

        grid, x_s, y_s = self.sampling_grid(res, x_len, y_len)
        W = len(x_s)
        H = len(y_s)

        # Train GP
        inducing_points = int(self.get_parameter('inducing_points').value)
        train_iters = int(self.get_parameter('training_iterations').value)

        d_in = np.column_stack((x, y)).astype(np.float32)     # (N,2)
        d_out = z.astype(np.float32).reshape(-1)              # (N,)

        train_x = torch.tensor(d_in, dtype=torch.float32, device=self.device)
        train_y = torch.tensor(d_out, dtype=torch.float32, device=self.device)

        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        # Noise floor helps avoid non-positive-definite covariance warnings
        likelihood.noise = torch.tensor(1e-3, device=self.device)
        likelihood.raw_noise.requires_grad_(False)

        model = SGPModel(train_x, train_y, likelihood, inducing_points)

        if torch.cuda.is_available():
            model = model.cuda()
            likelihood = likelihood.cuda()

        model.train()
        likelihood.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

        for _ in range(train_iters):
            optimizer.zero_grad()
            output = model(train_x)
            loss = -mll(output, train_y).mean()
            loss.backward()
            optimizer.step()

        # Predict on grid + gradient of mean
        Xtest = torch.tensor(grid, dtype=torch.float32, requires_grad=True, device=model.device)

        model.eval()
        likelihood.eval()
        with torch.autograd.set_grad_enabled(True):
            preds = likelihood(model(Xtest))

        mean = preds.mean.detach().cpu().numpy().reshape(-1, 1)         # (M,1)
        var = preds.variance.detach().cpu().numpy().reshape(-1, 1)      # (M,1)

        ones = torch.ones_like(preds.mean)
        grad_mean = torch.autograd.grad(preds.mean, Xtest, grad_outputs=ones, retain_graph=True)[0]
        grad_mean_np = grad_mean.detach().cpu().numpy()                 # (M,2)

        # Build output pointclouds (debug)
        z_out = mean - 0.2
        elev_pts = np.hstack([grid[:, 0:1], grid[:, 1:2], z_out, var]).astype(np.float32)

        grad_mag = np.sqrt(grad_mean_np[:, 0] ** 2 + grad_mean_np[:, 1] ** 2).reshape(-1, 1).astype(np.float32)
        mag_pts = np.hstack([grid[:, 0:1], grid[:, 1:2], z_out, grad_mag]).astype(np.float32)

        unc_pts = np.hstack([grid[:, 0:1], grid[:, 1:2], z_out, var]).astype(np.float32)

        header = Header()
        header.stamp = msg.header.stamp
        header.frame_id = self.get_parameter('frame_id').value

        self.pub_elev.publish(pc2.create_cloud(header, self.fields_out, elev_pts.tolist()))
        self.pub_mag.publish(pc2.create_cloud(header, self.fields_out, mag_pts.tolist()))
        self.pub_unc.publish(pc2.create_cloud(header, self.fields_out, unc_pts.tolist()))

        # ---------------- OccupancyGrid costmap in odom ----------------
        mag_max = float(self.get_parameter('mag_max').value)
        unc_max = float(self.get_parameter('unc_max').value)
        unc_unknown = float(self.get_parameter('unc_unknown_thresh').value)
        w_mag = float(self.get_parameter('w_mag').value)
        w_unc = float(self.get_parameter('w_unc').value)

        mag_deadband = 0.02  # start with 0.02–0.05
        mag_n = np.clip((grad_mag - mag_deadband) / max(mag_max, 1e-6), 0.0, 1.0)

        unc_n = np.clip(var / max(unc_max, 1e-6), 0.0, 1.0)

        mag_term = mag_n ** 2 #or 3 for stronger
        unc_term = unc_n
        cost = (w_mag * mag_term + w_unc * unc_term) * 100
        cost = cost.astype(np.int16).reshape(-1)
        cost[cost >= 0] = np.clip(cost[cost >= 0], 0, 95)
        self.get_logger().info(
            f"var stats: min={float(var.min()):.6f} max={float(var.max()):.6f} mean={float(var.mean()):.6f}")

        unknown_mask = (var.reshape(-1) > unc_unknown)
        cost[unknown_mask] = -1
        cost_2d = cost.reshape(H, W).astype(np.float32)
        try:
            from scipy.ndimage import gaussian_filter
            known = (cost_2d >= 0.0)
            if np.any(known):
                tmp = cost_2d.copy()
                tmp[~known] = 0.0
                
                w = known.astype(np.float32)
                tmp_s = gaussian_filter(tmp, sigma=1.0)
                w_s = gaussian_filter(w, sigma=1.0)
                cost_2d = tmp_s / np.maximum(w_s, 1e-6)
                cost_2d[~known] = -1.0
            cost_2d = np.rint(cost_2d).astype(np.int16)
        except Exception as e:
            self.get_logger().warn(f'No scipy gaussian_filter available, skipping smoothing: {e}')
            cost_2d = cost_2d.astype(np.int16)
        odom_frame = self.get_parameter('odom_frame').value
        base_frame = self.get_parameter('base_frame').value

        stamp = rclpy.time.Time.from_msg(msg.header.stamp)
        try:
            if self.tf_buffer.can_transform(
                odom_frame,
                base_frame,
                stamp,
                timeout=rclpy.duration.Duration(seconds=0.02),
            ):
                tf = self.tf_buffer.lookup_transform(odom_frame, base_frame, stamp)
            else:
                tf = self.tf_buffer.lookup_transform(odom_frame, base_frame, rclpy.time.Time())
        except Exception as e:
            self.get_logger().warn(f'TF lookup failed; skipping costmap: {e}')
            return

        tx = tf.transform.translation.x
        ty = tf.transform.translation.y
        q = tf.transform.rotation

        import math
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        x0_body = -x_len / 2.0
        y0_body = -y_len / 2.0
        x0_odom = tx + (math.cos(yaw) * x0_body - math.sin(yaw) * y0_body)
        y0_odom = ty + (math.sin(yaw) * x0_body + math.cos(yaw) * y0_body)

        og = OccupancyGrid()
        og.header.stamp = self.get_clock().now().to_msg()
        og.header.frame_id = odom_frame

        og.info.resolution = float(res)
        og.info.width = int(W)
        og.info.height = int(H)

        og.info.origin.position.x = float(x0_odom)
        og.info.origin.position.y = float(y0_odom)
        og.info.origin.position.z = 0.0
        og.info.origin.orientation.x = 0.0
        og.info.origin.orientation.y = 0.0
        og.info.origin.orientation.z = math.sin(yaw / 2.0)
        og.info.origin.orientation.w = math.cos(yaw / 2.0)

        og.data = cost_2d.astype(np.int8).ravel().tolist()
        self.pub_costmap.publish(og)

        self.get_logger().info(
            f'GP update: in={x.shape[0]} grid={grid.shape[0]} time={wall_time() - t0:.3f}s'
        )



def main():
    rclpy.init()
    node = GPMappingModuleNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()



