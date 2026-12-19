import math
import torch
import torchvision.transforms.functional as TF

def degrade(x, sigma=0.0, color=1.0):
    # x: (B, T, 3, H, W) in [0, 1]. color=1 -> full colour, color=0 -> greyscale
    if sigma <= 0 and color >= 1:
        return x
    B, T, C, H, W = x.shape
    y = x.reshape(B * T, C, H, W)
    if sigma > 0:
        k = 2 * math.ceil(3 * sigma) + 1
        y = TF.gaussian_blur(y, kernel_size=[k, k], sigma=[sigma, sigma])
    grey = y.mean(dim=1, keepdim=True).expand_as(y)
    y = color * y + (1 - color) * grey
    return y.reshape(B, T, C, H, W)

def cur_params(epoch, args):
    # Curriculum: over `curriculum_epochs`, sigma goes blur_sigma -> 0 and colour goes args.color -> 1
    if getattr(args, 'curriculum_epochs', 0) > 0:
        p = min(1.0, epoch / max(1, args.curriculum_epochs - 1))
        return args.blur_sigma * (1 - p), args.color + (1 - args.color) * p
    return args.blur_sigma, args.color
