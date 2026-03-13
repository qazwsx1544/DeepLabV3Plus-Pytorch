import numpy as np


def normalize_depth(depth, method='log_percentile'):
    """Normalize a raw metric depth map.

    Args:
        depth (np.ndarray): Raw depth in meters, shape (H, W).
        method (str): Normalization method.
            'log_percentile': log transform + percentile clip + [0,1] normalize.
            'minmax': per-image min-max to [0,1].
            'raw': no normalization, keep original metric values.

    Returns:
        np.ndarray: Normalized depth, shape (H, W), dtype float32.
    """
    depth = depth.astype(np.float32)

    if method == 'raw':
        return depth
    elif method == 'minmax':
        d_min = depth.min()
        d_max = depth.max()
        if d_max - d_min < 1e-6:
            return np.zeros_like(depth)
        return ((depth - d_min) / (d_max - d_min)).astype(np.float32)
    elif method == 'log_percentile':
        d = np.log(depth + 1e-3)
        p2, p98 = np.percentile(d, [2, 98])
        if p98 - p2 < 1e-6:
            return np.zeros_like(depth)
        d = np.clip(d, p2, p98)
        return ((d - p2) / (p98 - p2)).astype(np.float32)
    else:
        raise ValueError(f"Unknown depth normalization method: {method}")
