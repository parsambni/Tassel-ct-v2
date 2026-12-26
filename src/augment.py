"""Patch transforms for aligned CHW images and HW targets."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import affine_transform, gaussian_filter


def apply_paired_spatial_transform(image, label, confidence=None, *,
                                   flip_h=False, flip_v=False, k=0, angle=0.,
                                   scale=1., shift=(0., 0.), confidence_order=1):
    """Apply one inverse coordinate map. Return a pair, or a triple with confidence.

    Positive angles rotate counterclockwise. Shift is in output (row, column)
    pixels. Reflecting the border also keeps a constant ignore mask intact.
    """
    image = np.asarray(image, dtype=np.float32)
    label = np.asarray(label, dtype=np.int64)
    if image.ndim != 3 or image.shape[1:] != label.shape or scale <= 0:
        raise ValueError("Expected CHW image, HW label and positive scale")
    if confidence_order not in (0, 1):
        raise ValueError("Use nearest or linear confidence interpolation")
    image = np.rot90(image, k, axes=(-2, -1))
    label = np.rot90(label, k)
    axes = tuple(axis for axis, flip in [(-1, flip_h), (-2, flip_v)] if flip)
    center = (np.array(label.shape) - 1) / 2
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    matrix = np.array([[c, s], [-s, c]]) / scale
    out_shape = label.shape[::-1] if k % 2 else label.shape
    offset = center - matrix @ ((np.array(out_shape) - 1) / 2 + shift)

    def warp(plane, order):
        plane = np.flip(plane, axes)
        if angle == 0 and scale == 1 and not np.any(shift) and plane.shape == out_shape:
            return plane.copy()
        return affine_transform(plane, matrix, offset, output_shape=out_shape,
                                order=order, mode="reflect", prefilter=False)

    result = (np.stack([warp(channel, 1) for channel in image]), warp(label, 0))
    if confidence is None:
        return result
    conf = np.asarray(confidence, dtype=np.float32)
    if conf.shape != out_shape:
        raise ValueError("Confidence must match the input mask")
    return *result, warp(np.rot90(conf, k), confidence_order)


def _jitter(image, rng, contrast, gamma, brightness):
    out = (image - .5) * rng.uniform(*contrast) + .5
    out += rng.uniform(-brightness, brightness)
    np.clip(out, 0, 1, out=out)
    np.power(out, rng.uniform(*gamma), out=out)
    return out


class WeakAugmentation:
    """Use shared geometry and intensity parameters for every context slice."""

    def __init__(self, seed=None, rotation_prob=.5, rotation_degrees=15.,
                 scale_range=(.95, 1.05), shift_fraction=.03, brightness=.05,
                 contrast=(.9, 1.1), gamma=(.9, 1.1)):
        self.rng = np.random.default_rng(seed)
        self.rotation_prob, self.rotation_degrees = rotation_prob, rotation_degrees
        self.scale_range, self.shift_fraction = scale_range, shift_fraction
        self.intensity = contrast, gamma, brightness

    def __call__(self, image, label):
        rng = self.rng
        angle = 0.
        if rng.random() < self.rotation_prob:
            angle = rng.uniform(-self.rotation_degrees, self.rotation_degrees)
        image, label = apply_paired_spatial_transform(
            image, label, flip_h=rng.random() < .5, flip_v=rng.random() < .5,
            k=int(rng.integers(4)), angle=angle, scale=rng.uniform(*self.scale_range),
            shift=rng.uniform(-self.shift_fraction, self.shift_fraction, 2) * label.shape)
        return _jitter(image, rng, *self.intensity), label


class StrongIntensityAugmentation:
    """Perturb a weak view without changing its spatial reference frame."""

    def __init__(self, seed=None, contrast=(.65, 1.45), gamma=(.6, 1.6),
                 noise_std=.06, blur_prob=.5, cutout_prob=.5):
        self.rng = np.random.default_rng(seed)
        self.contrast, self.gamma = contrast, gamma
        self.noise_std, self.blur_prob, self.cutout_prob = noise_std, blur_prob, cutout_prob

    def __call__(self, image):
        tensor = torch.is_tensor(image)
        array = image.detach().cpu().float().numpy() if tensor else np.asarray(image, np.float32)
        rng = self.rng
        out = _jitter(array, rng, self.contrast, self.gamma, 0.)
        out += rng.standard_normal(out.shape, dtype=np.float32) * self.noise_std
        if rng.random() < self.blur_prob:
            sigma = rng.uniform(.5, 1.4)
            gaussian_filter(out, (0,) + (sigma,) * (out.ndim - 1), output=out)
        if rng.random() < self.cutout_prob:
            shape = np.array(out.shape[1:])
            sizes = np.maximum(1, (rng.uniform(.1, .3, len(shape)) * shape).astype(int))
            starts = rng.integers(shape - sizes + 1)
            box = tuple(slice(i, i + n) for i, n in zip(starts, sizes))
            out[(slice(None), *box)] = rng.random()
        np.clip(out, 0, 1, out=out)
        return torch.from_numpy(out).to(image.device) if tensor else out


class StrongIntensityAugmentation3D(StrongIntensityAugmentation):
    """Intensity jitter, noise, volumetric blur and cuboid erasure on CHWD arrays."""


class WeakAugmentation3D:
    """Paired HWD flips and axial quarter turns followed by image-only jitter."""

    def __init__(self, seed=None, brightness=.05, contrast=(.9, 1.1), gamma=(.9, 1.1)):
        self.rng = np.random.default_rng(seed)
        self.intensity = contrast, gamma, brightness

    def __call__(self, image, label):
        for axis in range(3):
            if self.rng.random() < .5:
                image = np.flip(image, axis + 1)
                label = np.flip(label, axis)
        # Rectangular patches keep their shape with half turns.
        k = int(self.rng.integers(4)) if label.shape[0] == label.shape[1] else 2 * int(self.rng.integers(2))
        image = np.rot90(image, k, axes=(1, 2)).astype(np.float32, copy=False)
        label = np.rot90(label, k, axes=(0, 1))
        return _jitter(image, self.rng, *self.intensity), np.ascontiguousarray(label, dtype=np.int64)


def apply_boundary_uncertainty_augmentation(image, pseudo, confidence, boundary_radius=2,
                                             boundary_emphasis=1.5, target_noise_std=.06,
                                             target_intensity_scale=.20):
    """Perturb aligned BCHW or BCHWD intensities using the foreground morphological gradient."""
    if image.ndim not in (4, 5) or boundary_radius < 0:
        raise ValueError("Expected BCHW or BCHWD input and nonnegative boundary radius")
    pool = F.max_pool2d if image.ndim == 4 else F.max_pool3d
    fg = (pseudo > 0).float().unsqueeze(1)
    kernel = 2 * boundary_radius + 1
    band = pool(fg, kernel, 1, boundary_radius) + pool(-fg, kernel, 1, boundary_radius)
    strength = (1 - confidence.detach().float().unsqueeze(1)) * (1 + boundary_emphasis * band)
    # Share the gain across the context channels, keeping neighboring slices aligned.
    gain = torch.empty_like(strength).uniform_(-target_intensity_scale, target_intensity_scale)
    image = image.float()
    noise = torch.randn_like(image) * target_noise_std
    return (image + strength * (gain * image + noise)).clamp(0, 1)
