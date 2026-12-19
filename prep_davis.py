import os, random, argparse
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument('--raw', default='/kaggle/working/davis_raw/DAVIS')
ap.add_argument('--out', default='/kaggle/working/davis64')
ap.add_argument('--size', type=int, default=64)
ap.add_argument('--n_val', type=int, default=10)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--max_objs', type=int, default=25)
args = ap.parse_args()

read = lambda f: [l.strip() for l in open(os.path.join(args.raw, 'ImageSets/2017', f)) if l.strip()]
train_all, test_vids = read('train.txt'), read('val.txt')
random.Random(args.seed).shuffle(train_all)
val_vids, train_vids = train_all[:args.n_val], train_all[args.n_val:]
splits = {'train': (train_vids, False), 'val': (val_vids, False), 'test': (test_vids, True)}
S = (args.size, args.size)

for split, (vids, with_masks) in splits.items():
    for v in vids:
        d = os.path.join(args.out, split, v)
        os.makedirs(d, exist_ok=True)
        fdir = os.path.join(args.raw, 'JPEGImages/480p', v)
        for t, f in enumerate(sorted(os.listdir(fdir))):
            img = Image.open(os.path.join(fdir, f)).convert('RGB').resize(S, Image.BILINEAR)
            img.save(os.path.join(d, f'{t:08}_image.png'))
            if with_masks:
                ann = Image.open(os.path.join(args.raw, 'Annotations_unsupervised/480p', v, f.replace('.jpg', '.png')))
                ids = np.array(ann.resize(S, Image.NEAREST))
                assert ids.max() < args.max_objs, (v, ids.max())
                for n in range(args.max_objs):
                    m = ((ids == n) * 255).astype(np.uint8)
                    Image.fromarray(np.stack([m] * 3, -1)).save(os.path.join(d, f'{t:08}_mask_{n:02}.png'))
    print(split, len(vids), 'videos')
