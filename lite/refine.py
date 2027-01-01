"""Fit the first estimate to the 729 landmarks. NumPy and OpenCV only."""

from pathlib import Path

import cv2
import numpy as np

# Expression modes with a visible effect: eyes, lower face, tongue. The others keep
# the network's value, because fitting them would mostly follow landmark noise.
ACTIVE = np.r_[0:20, 100:120, 200:252, 350:358]
IRIS = (np.arange(291, 299), np.arange(647, 655))  # left, right (of the person)
EXPRESSION, IDENTITY = "expression.coefficients", "identity.coefficients"
ROTATIONS, TRANSLATION = "rotations.rotmats", "translation.camera"


def median_length(v):
    return float(np.median(np.hypot(v[:, 0], v[:, 1])))


class Refiner:
    """Averages the head shape over a video and corrects pose, expression and gaze."""

    def __init__(self):
        with np.load(Path(__file__).with_name("geometry.npz")) as data:
            self.geometry = {k: data[k] for k in data.files}
        g = self.geometry
        # Work in millimetres, so residuals do not depend on the image size.
        self.basis = np.ascontiguousarray(g["expression_basis"][ACTIVE].T.reshape(729, 3, -1)) * 1000
        # Stiffness of each unknown: expression modes, shift (mm), turn (0.01 rad).
        self.stiffness = np.r_[np.full(len(ACTIVE), 9.0), 6, 6, 1, 2, 2, 2].astype(np.float32)
        self.reset()

    def reset(self):
        """Forget the person and the previous frame."""
        self.identity = self.previous = None
        self.count = 0

    def update_identity(self, identity, whole):
        # A face cut off by the image edge gives a biased shape.
        if self.identity is not None and not whole:
            return
        identity = identity / max(1.0, float(np.sqrt(np.mean(identity**2))) / 1.5)
        self.count += 1
        share = max(1 / self.count, 0.0025)
        old = identity if self.identity is None else self.identity
        self.identity = old + share * (identity - old)
        g = self.geometry
        self.neutral = g["template"] + (self.identity @ g["identity_basis"]).reshape(-1, 3)
        self.joints = g["joints"] + (self.identity @ g["joint_basis"]).reshape(4, 3)

    def skin(self, expression, rotations, translation):
        """Vertices, their rotations, and the head and eye joints in camera space."""
        g = self.geometry
        local = self.neutral + (expression @ g["expression_basis"]).reshape(-1, 3)
        pose, world = rotations.copy(), self.joints.copy()
        world[0] += translation
        for joint, parent in ((1, 0), (2, 1), (3, 1)):
            pose[joint] = pose[parent] @ pose[joint]
            world[joint] = world[parent] + pose[parent] @ (self.joints[joint] - self.joints[parent])
        shift = world - np.einsum("jab,jb->ja", pose, self.joints)
        turn = (g["weights"] @ pose.reshape(4, 9)).reshape(-1, 3, 3)
        points = np.einsum("nab,nb->na", turn, local) + g["weights"] @ shift
        return points, turn, pose, world

    def __call__(self, estimate, points, sigma, inside, camera):
        """Return a corrected copy of the estimate, or None if it cannot match the face."""
        self.update_identity(estimate[IDENTITY], inside.mean() >= 0.9)
        expression, rotations = estimate[EXPRESSION].copy(), estimate[ROTATIONS].copy()
        # The network placed the head joint for its own shape. Keep that place.
        g, raw = self.geometry, estimate[IDENTITY]
        own = g["joints"] + (raw @ g["joint_basis"]).reshape(4, 3)
        centre = own[0] + estimate[TRANSLATION] + rotations[0] @ (own[1] - own[0])
        arm = rotations[0] @ (self.joints[1] - self.joints[0])
        translation = centre - arm - self.joints[0]

        verts, turn, pose, world = self.skin(expression, rotations, translation)
        if verts[:, 2].min() < 0.03:
            return None
        f, middle = camera[0, 0], camera[:2, 2]
        xy = verts[:, :2] / verts[:, 2:]
        error = np.where(inside[:, None], points - (xy * f + middle), 0).astype(np.float32)
        before = median_length(error[inside])

        # Linearize the projection. Columns: expression modes, shift, turn about the head joint.
        x, y, z = (verts - centre).T * 10
        zero, one = np.zeros_like(x), np.ones_like(x)
        rigid = np.array(
            [[one, zero, zero, zero, z, -y], [zero, one, zero, -z, zero, x], [zero, zero, one, y, -x, zero]],
            np.float32,
        ).transpose(2, 0, 1)
        project = np.zeros((729, 2, 3), np.float32)
        project[:, 0, 0] = project[:, 1, 1] = 1
        project[:, :, 2] = -xy
        design = np.concatenate((project @ turn @ self.basis, project @ rigid), axis=2)
        target = error * (verts[:, 2:] * (1000 / f))

        scale = max(float(np.median(sigma[inside])), 1e-6)
        weight = np.where(inside, g["trust"] * 2 / (1 + (sigma / scale) ** 2), 0).astype(np.float32)
        pull = np.zeros(design.shape[2], np.float32)
        if self.previous is not None:  # Damp jitter between video frames.
            pull[: len(ACTIVE)] = 2.75 * (self.previous - expression[ACTIVE])
        rest = target
        for _ in range(2):  # The second pass ignores outliers found by the first.
            w = weight * np.minimum(1, 3 / np.maximum(np.hypot(*rest.T), 1e-3))
            a = (design * w[:, None, None]).reshape(-1, design.shape[2])
            system = a.T @ design.reshape(a.shape)
            system.flat[:: len(system) + 1] += self.stiffness
            step = np.linalg.solve(system, a.T @ target.ravel() + pull)
            rest = target - design @ step
        step[:-6] = np.clip(step[:-6], -1.8, 1.8)
        step[-6:-3] = np.clip(step[-6:-3], -80, 80)
        step[-3:] = np.clip(step[-3:], -14, 14)

        fix = cv2.Rodrigues(step[-3:] * 0.01)[0].astype(np.float32)
        moved = centre + step[-6:-3] * 0.001
        bend = np.einsum("nab,nb->na", turn, self.basis @ step[:-6]) * 0.001
        refined = (verts - centre + bend) @ fix.T + moved
        error = points - (refined[:, :2] / refined[:, 2:] * f + middle)
        after = median_length(error[inside])
        if after <= before:
            expression[ACTIVE] += step[:-6]
            rotations[0] = fix @ rotations[0]
            translation = fix @ (world[0] - centre) + moved - self.joints[0]
        else:
            fix, moved, refined, after = np.eye(3, dtype=np.float32), centre, verts, before
        if after > 0.055 * np.ptp(points, axis=0).max():
            return None
        self.previous = expression[ACTIVE]
        for eye, index in enumerate(IRIS):
            joint = fix @ (world[2 + eye] - centre) + moved
            self.aim(rotations, 2 + eye, index, joint, fix @ pose[1], refined, points, weight, camera)
        return {
            EXPRESSION: expression, IDENTITY: self.identity.copy(),
            ROTATIONS: rotations, TRANSLATION: translation.astype(np.float32),
        }  # fmt: skip

    def aim(self, rotations, j, index, joint, head, verts, points, weight, camera):
        """Turn one eyeball in pitch and yaw towards the ring of iris landmarks."""
        if weight[index].min() <= 0:
            return
        v, f = verts[index], camera[0, 0]
        xy = v[:, :2] / v[:, 2:]
        arm = (v - joint) @ head
        slope = (head[:2] - xy[:, :, None] * head[2]) * (f / v[:, 2:, None])
        design = np.stack(
            (
                slope[:, :, 2] * arm[:, 1:2] - slope[:, :, 1] * arm[:, 2:],
                slope[:, :, 0] * arm[:, 2:] - slope[:, :, 2] * arm[:, :1],
            ), axis=-1,
        ).reshape(-1, 2)  # fmt: skip
        error = points[index] - (xy * f + camera[:2, 2])
        w = np.repeat(weight[index] / 0.3, 2)[:, None]
        system = (design * w).T @ design
        system.flat[::3] += 0.1 * np.trace(system) + 1e-5
        step = np.linalg.solve(system, (design * w).T @ error.ravel())
        step *= min(1, 0.21 / max(1e-6, float(np.linalg.norm(step))))
        rotations[j] = cv2.Rodrigues(np.array([*step, 0], np.float32))[0] @ rotations[j]
