import argparse, numpy as np, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from degrade import degrade
from steve import STEVE
from data import GlobVideoDatasetWithMasks
from ari import evaluate_ari

ap = argparse.ArgumentParser()
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--batch_size', type=int, default=8)
ap.add_argument('--num_workers', type=int, default=4)
ap.add_argument('--image_size', type=int, default=64)
ap.add_argument('--img_channels', type=int, default=3)
ap.add_argument('--ep_len', type=int, default=6)
ap.add_argument('--model_path', required=True)
ap.add_argument('--data_path', required=True)
ap.add_argument('--data_num_segs_per_frame', type=int, default=25)
ap.add_argument('--num_iterations', type=int, default=2)
ap.add_argument('--num_slots', type=int, default=15)
ap.add_argument('--cnn_hidden_size', type=int, default=64)
ap.add_argument('--slot_size', type=int, default=192)
ap.add_argument('--mlp_hidden_size', type=int, default=192)
ap.add_argument('--num_predictor_blocks', type=int, default=1)
ap.add_argument('--num_predictor_heads', type=int, default=4)
ap.add_argument('--predictor_dropout', type=int, default=0.0)
ap.add_argument('--vocab_size', type=int, default=4096)
ap.add_argument('--num_decoder_blocks', type=int, default=8)
ap.add_argument('--num_decoder_heads', type=int, default=4)
ap.add_argument('--d_model', type=int, default=192)
ap.add_argument('--dropout', type=int, default=0.1)
ap.add_argument('--blur_sigma', type=float, default=0.0)
ap.add_argument('--color', type=float, default=1.0)
args = ap.parse_args()
torch.manual_seed(args.seed)

ds = GlobVideoDatasetWithMasks(root=args.data_path, img_size=args.image_size,
        num_segs=args.data_num_segs_per_frame, ep_len=args.ep_len, img_glob='????????_image.png')
dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, drop_last=False)

model = STEVE(args)
model.load_state_dict(torch.load(args.model_path, map_location='cpu'))
model = model.cuda().eval()

aris, mbos = [], []
with torch.no_grad():
    for video, true_masks in dl:
        video = video.cuda()
        video = degrade(video, args.blur_sigma, args.color)
        _, _, pm = model.encode(video)
        pred = pm.permute(0, 2, 1, 3, 4, 5).flatten(start_dim=2)
        true = true_masks.permute(0, 2, 1, 3, 4, 5)[:, 1:].flatten(start_dim=2).cuda()
        ari = 100 * evaluate_ari(true.cpu(), pred.cpu())
        aris += list(np.atleast_1d(np.asarray(ari.cpu() if torch.is_tensor(ari) else ari, dtype=float)))
        oh = F.one_hot(pred.argmax(1), pred.shape[1]).float()
        t = (true > 0.5).float()
        inter = t @ oh
        union = t.sum(-1, keepdim=True) + oh.sum(1, keepdim=True) - inter
        best = (inter / union.clamp(min=1)).max(-1).values
        valid = (t.sum(-1) > 0).float()
        for b in range(best.shape[0]):
            if valid[b].sum() > 0:
                mbos.append(100 * ((best[b] * valid[b]).sum() / valid[b].sum()).item())

aris = np.array(aris, dtype=float)
print(f"clips: {len(mbos)}  FG-ARI = {np.nanmean(aris):.3f}  mBO = {np.mean(mbos):.3f}  (both x100)")
