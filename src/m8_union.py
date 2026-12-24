"""DECISION-093: fixed M8 RGB inference on a source-aligned tile grid."""
import cv2
import numpy as np

SHA = '8a55170807735aa3631f9b65b37766e66b2d99860f5c63dcf8f287078deb052a'
NAME = 'Mask2Former_M8_e061.pt'
SETTINGS = dict(backend='m8_union_v2', capture_size=5120, ground_max_m=18.5, ground_target_m=17.408,
                overlap=.4, conf=.25, batch_size=1, device='cuda:0',
                precision='fp32', input_size=640, mask_size=384)


def merge(masks, scores):
    if not np.isfinite(scores).all() or len(scores) != len(masks):
        raise ValueError('M8 预测分数无效')
    return np.any(masks[np.round(scores.astype(float), 6) >= SETTINGS['conf']], axis=0)


class M8:
    def __init__(self, path):
        import torch
        from provenance import file_sha256
        if file_sha256(path) != SHA:
            raise ValueError('M8 权重校验失败')
        if not torch.cuda.is_available():
            raise RuntimeError('Mask2Former M8 需要 NVIDIA CUDA，请选择其他模型')
        self.net = torch.jit.load(path, map_location='cuda:0').eval()

    def __call__(self, rgb):
        import torch
        with torch.inference_mode():
            x = torch.from_numpy(cv2.resize(rgb, (640, 640))).permute(2, 0, 1)[None].to('cuda:0').float()/255
            mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
            std = x.new_tensor([.229, .224, .225])[None, :, None, None]
            logits, masks = self.net((x-mean)/std)
            scores = logits[0].softmax(-1)[:, 0]
            m = torch.nn.functional.interpolate(masks, (384, 384), mode='bilinear', align_corners=False)[0]
            fg = m > 0
            scores = scores * (m.sigmoid()*fg).flatten(1).sum(1)/(fg.flatten(1).sum(1)+1e-6)
            if not torch.isfinite(m).all():
                raise ValueError('M8 掩膜数值无效')
            return merge(fg.cpu().numpy(), scores.cpu().numpy())


def tile_size(src, display_width=None):
    if src.crs and src.crs.is_projected:
        pixel = src.res[0] * src.crs.linear_units_factor[1]
        if pixel * 5120 > SETTINGS['ground_max_m']:
            scale = src.width / (display_width or src.width)
            span = round(SETTINGS['ground_target_m'] / (pixel * scale))
            return max(640, round(span * scale))
    return 5120


def tiled(src, shape, box, predict, progress):
    from rasterio.windows import Window
    if src.count < 3 or any(dt != 'uint8' for dt in src.dtypes[:3]):
        raise ValueError('M8 需要 8 位 RGB 正射影像')
    if tuple(c.name for c in src.colorinterp[:3]) != ('red', 'green', 'blue'):
        raise ValueError('M8 无法确认 RGB 波段顺序')
    h, w = shape
    x0, y0, x1, y1 = box
    sx = np.floor((np.arange(x0, x1)+.5)*src.width/w).astype(int)
    sy = np.floor((np.arange(y0, y1)+.5)*src.height/h).astype(int)
    mask = np.zeros((len(sy), len(sx)), np.uint8)
    size = tile_size(src, w)
    stride = round(.6 * size)

    def windows(length, axis):
        last = max(0, length-size)
        for start in sorted(set(range(0, last+1, stride)) | {last}):
            ids = np.flatnonzero((axis >= start) & (axis < start+size))
            if len(ids):
                yield start, ids

    tiles = [(x, i, y, j) for y, j in windows(src.height, sy)
             for x, i in windows(src.width, sx)]
    for index, (x, i, y, j) in enumerate(tiles):
        if not progress(index/len(tiles)):
            raise RuntimeError('M8 识别已取消')
        win = Window(x, y, min(size, src.width), min(size, src.height))
        valid = src.dataset_mask(window=win) > 0
        if src.count >= 4 and src.colorinterp[3].name == 'alpha':
            valid &= src.read(4, window=win) > 0
        if not valid.any():
            continue
        rgb = np.ascontiguousarray(src.read([1, 2, 3], window=win).transpose(1, 2, 0))
        if not valid.all():
            rgb[~valid] = np.rint(cv2.mean(rgb, valid.astype('uint8'))[:3]).astype('uint8')
        tile = predict(rgb)
        if not isinstance(tile, np.ndarray) or tile.shape != (384, 384) or tile.dtype != bool:
            raise RuntimeError('M8 切片推理失败')
        u, v = sx[i]-x, sy[j]-y
        keep = tile[np.ix_(v*384//win.height, u*384//win.width)] & valid[np.ix_(v, u)]
        mask[np.ix_(j, i)] |= keep.astype('uint8')*255
    return mask, dict(**SETTINGS, actual_size=size, stride=stride, tile_count=len(tiles), rgb_bands=[1, 2, 3],
                      validity='dataset_mask_and_alpha', grid='source_origin_pixel_centers')
