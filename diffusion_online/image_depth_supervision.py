"""Training-only sparse LiDAR labels aligned to the image depth classifier."""
import torch


@torch.no_grad()
def sparse_image_depth_targets(depth_maps, output_shape, padded_shape, image_shape, flip_x=None):
    """Nearest-surface Z per output pixel; missing LiDAR stays unobserved (zero).

    Input maps are in the original camera view. Reflect valid-image pixels
    before scaling to the padded image feature grid, matching image sampling.
    World rotation/scale must not change camera-Z supervision.
    """
    depth_maps = depth_maps.detach().float()
    batch, source_h, source_w = depth_maps.shape
    out_h, out_w = output_shape
    padded_h, padded_w = padded_shape
    result = depth_maps.new_full((batch, out_h, out_w), float('inf'))
    for index, depth in enumerate(depth_maps):
        height, width = (int(v) for v in image_shape[index])
        if not (0 < height <= source_h and 0 < width <= source_w and
                height <= padded_h and width <= padded_w):
            raise ValueError('LiDAR depth map/image shape exceeds the padded image')
        cropped = depth[:height, :width]
        row, col = (torch.isfinite(cropped) & (cropped > 0)).nonzero(as_tuple=True)
        values = cropped[row, col]
        if flip_x is not None and bool(flip_x[index]):
            col = width - 1 - col
        x = (col.float() * (out_w - 1) / max(padded_w - 1, 1)).round().long()
        y = (row.float() * (out_h - 1) / max(padded_h - 1, 1)).round().long()
        result[index].view(-1).scatter_reduce_(0, y * out_w + x, values,
                                             reduce='amin', include_self=True)
    return torch.where(torch.isfinite(result), result, torch.zeros_like(result))


def image_boxes_to_feature_grid(boxes, output_shape, padded_shape):
    """Scale already image-augmented 2D boxes to the classifier's pixel grid."""
    out_h, out_w = output_shape
    padded_h, padded_w = padded_shape
    scale = boxes.new_tensor([(out_w - 1) / max(padded_w - 1, 1),
                              (out_h - 1) / max(padded_h - 1, 1)]).repeat(2)
    return boxes.detach().float() * scale


def reflect_image_sampling_grid(grid, image_shape, flip_x):
    """Reflect normalized u inside each valid image, before right-side padding."""
    padded_width = image_shape[:, 1].max().to(grid)
    width = image_shape[:, 1].to(grid)
    reflected_u = (2 * (width - 1) / (padded_width - 1).clamp_min(1) - 2).view(-1, 1, 1, 1)
    reflected_u = reflected_u - grid[..., 0]
    u = torch.where(flip_x.bool().view(-1, 1, 1, 1), reflected_u, grid[..., 0])
    return torch.stack((u, grid[..., 1], grid[..., 2]), dim=-1)
