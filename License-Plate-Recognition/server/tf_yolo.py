import os
from typing import List, Optional, Tuple

import cv2
import numpy as np

# TensorFlow can be heavy to import; keep compat for TF1 frozen graph loading.
import tensorflow as tf


def letterbox(im: np.ndarray, new_shape: Tuple[int, int] = (640, 640), color=(114, 114, 114),
              auto=False, scaleFill=False, scaleup=True):
    """
    Resize and pad image to meet stride-multiple constraints as in YOLO.
    Returns: image, ratio, (dw, dh)
    """
    shape = im.shape[:2]  # current shape [h, w]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    # Scale ratio (new / old)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:  # only scale down, do not scale up (for better val mAP)
        r = min(r, 1.0)

    # Compute padding
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding
    if auto:  # minimum rectangle
        dw, dh = np.mod(dw, 64), np.mod(dh, 64)  # wh padding
    elif scaleFill:  # stretch
        new_unpad = (new_shape[1], new_shape[0])
        dw, dh = 0, 0
        r = new_shape[1] / shape[1], new_shape[0] / shape[0]

    dw /= 2  # divide padding into 2 sides
    dh /= 2

    if shape[::-1] != new_unpad:  # resize
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, (r, r) if not isinstance(r, tuple) else r, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float = 0.5, max_det: int = 300) -> List[int]:
    """Simple NMS returning selected indices."""
    if boxes.size == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0 and len(keep) < max_det:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]
    return keep


class TFDetector:
    """
    TensorFlow frozen .pb YOLO detector wrapper that outputs [[x1,y1,x2,y2,score,class_id], ...]

    It supports common YOLO exports that produce either raw predictions (cx,cy,w,h,obj,cls...)
    or already NMS'ed tensors (boxes, scores, classes). You may need to adjust input/output
    tensor names if your graph differs.
    """

    def __init__(
        self,
        pb_path: str,
        input_size: int = 640,
        input_tensor: Optional[str] = None,
        output_tensors: Optional[List[str]] = None,
        classes_filter: Optional[List[int]] = None,
        conf_thres: float = 0.25,
        iou_thres: float = 0.5,
        max_det: int = 300,
    ) -> None:
        self.pb_path = pb_path
        self.input_size = input_size
        self.input_tensor_name = input_tensor  # if None, will try to infer
        self.output_tensor_names = output_tensors  # if None, will try defaults
        self.classes_filter = classes_filter
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.max_det = max_det

        # Decide loading mode: SavedModel directory vs single .pb GraphDef
        self.use_saved_model = False
        if os.path.isdir(self.pb_path):
            # Directory given, expect TF2 SavedModel structure
            self.use_saved_model = True
        elif os.path.isfile(self.pb_path):
            # If a single file is provided but its parent includes variables/, treat parent as SavedModel
            parent = os.path.dirname(self.pb_path)
            if os.path.basename(self.pb_path).lower() == 'saved_model.pb' and os.path.isdir(os.path.join(parent, 'variables')):
                self.pb_path = parent
                self.use_saved_model = True
        else:
            raise FileNotFoundError(f"Model path not found: {self.pb_path}")

        if self.use_saved_model:
            # TF2 SavedModel path
            self.sm = tf.saved_model.load(self.pb_path)
            sigs = list(self.sm.signatures.keys())
            # Prefer 'serving_default'
            key = 'serving_default' if 'serving_default' in sigs else sigs[0]
            self.fn = self.sm.signatures[key]
            # Infer input key (take first)
            self.sm_input_key = list(self.fn.structured_input_signature[1].keys())[0]
            # Detect channels_last from input spec
            ishape = self.fn.structured_input_signature[1][self.sm_input_key].shape
            self.channels_last = (ishape.rank == 4 and (ishape[-1] in (1, 3)))
            # No explicit output names needed; we'll parse tensors by shape/dtype in predict
        else:
            # Load TF1 frozen graph into a TF2-compatible session
            tf.compat.v1.disable_eager_execution()
            self.graph = tf.compat.v1.Graph()
            with self.graph.as_default():
                graph_def = tf.compat.v1.GraphDef()
                with tf.io.gfile.GFile(self.pb_path, 'rb') as f:
                    graph_def.ParseFromString(f.read())
                tf.import_graph_def(graph_def, name='')
                self.sess = tf.compat.v1.Session(graph=self.graph)

            # Verify there are no extra placeholders except the image input
            placeholder_ops = [op for op in self.graph.get_operations() if op.type == 'Placeholder']
            # Try to infer input/output tensors if not provided
            if self.input_tensor_name is None:
                # Common names seen in exports
                candidates = ['images:0', 'input:0', 'serving_default_images:0', 'x:0']
                found = None
                for name in candidates:
                    try:
                        _ = self.graph.get_tensor_by_name(name)
                        found = name
                        break
                    except Exception:
                        continue
                if found is None:
                    # Fallback: pick the first 4D float tensor
                    for op in self.graph.get_operations():
                        try:
                            t = self.graph.get_tensor_by_name(op.name + ':0')
                        except Exception:
                            continue
                        if t.dtype == tf.float32 and len(t.shape) == 4:
                            found = op.name + ':0'
                            break
                if found is None:
                    raise RuntimeError('Unable to infer input tensor name; please supply input_tensor.')
                self.input_tensor_name = found

            if self.output_tensor_names is None:
                # Try common outputs for YOLO exports
                defaults = ['output0:0', 'Identity:0', 'StatefulPartitionedCall:0']
                found_any = []
                for name in defaults:
                    try:
                        _ = self.graph.get_tensor_by_name(name)
                        found_any.append(name)
                    except Exception:
                        pass
                # If none of defaults found, collect last few tensors as a guess
                if not found_any:
                    tails = []
                    for op in self.graph.get_operations()[-10:]:
                        name = op.name + ':0'
                        try:
                            _ = self.graph.get_tensor_by_name(name)
                            tails.append(name)
                        except Exception:
                            continue
                    found_any = tails[-3:] if tails else []
                if not found_any:
                    raise RuntimeError('Unable to infer output tensors; please supply output_tensors.')
                self.output_tensor_names = found_any

            # If there are extra placeholders besides input, the graph likely isn't frozen
            extra_ph = [op.name for op in placeholder_ops if (op.name + ':0') != self.input_tensor_name]
            if extra_ph:
                raise RuntimeError(
                    'The provided .pb appears to be an unfrozen graph containing additional placeholders: ' +
                    ', '.join(extra_ph[:5]) + (' ...' if len(extra_ph) > 5 else '') +
                    '\nPlease re-export to a frozen inference graph or SavedModel. Recommended: use Ultralytics export to TensorFlow SavedModel and pass the SavedModel folder to TFDetector.'
                )

            # Cache tensors
            self.input_tensor = self.graph.get_tensor_by_name(self.input_tensor_name)
            self.output_tensors = [self.graph.get_tensor_by_name(n) for n in self.output_tensor_names]

            # Determine input layout (NCHW vs NHWC)
            ishape = self.input_tensor.shape.as_list()
            # Expect [N,H,W,C] or [N,C,H,W]
            if len(ishape) != 4:
                raise ValueError(f'Unexpected input tensor shape: {ishape}')
            self.channels_last = (ishape[-1] in (1, 3))

    def _preprocess(self, img_bgr: np.ndarray):
        img, ratio, (dw, dh) = letterbox(img_bgr, (self.input_size, self.input_size))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.channels_last:
            inp = img_rgb.astype(np.float32) / 255.0
            inp = np.expand_dims(inp, axis=0)  # NHWC
        else:
            inp = img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
            inp = np.expand_dims(inp, axis=0)  # NCHW
        return inp, ratio, (dw, dh), img_bgr.shape[:2]

    def _postprocess_raw(self, raw: np.ndarray, ratio, pad, orig_hw) -> List[List[float]]:
        """
        Handle raw YOLO predictions of shape [1, N, C] where C>=6 (cx,cy,w,h,obj,cls...)
        Returns list of [x1,y1,x2,y2,score,class_id]
        """
        if raw.ndim == 3:
            raw = raw[0]
        elif raw.ndim == 2:
            raw = raw
        else:
            raise ValueError(f'Unexpected raw pred ndim: {raw.ndim}')

        # If shape is (C, N) transpose
        if raw.shape[0] < raw.shape[1] and raw.shape[0] < 10:
            # likely (C,N)
            raw = raw.T

        boxes_cxcywh = raw[:, :4]
        C = raw.shape[1]
        # Heuristics to decide presence of obj conf:
        # - With objectness: [x,y,w,h,obj,cls...], C = 5 + nc
        # - No objectness:   [x,y,w,h,cls...],    C = 4 + nc (Ultralytics TF often uses this)
        has_noobj_like = 1 <= (C - 4) <= 512
        has_obj_like = 1 <= (C - 5) <= 512
        # Prefer no-obj when closer to common class counts (80/65), else fallback
        pref_noobj = False
        if has_noobj_like and not has_obj_like:
            pref_noobj = True
        elif has_noobj_like and has_obj_like:
            clos_no = min(abs((C - 4) - 85), abs((C - 4) - 84), abs((C - 4) - 80), abs((C - 4) - 65))
            clos_obj = min(abs((C - 5) - 85), abs((C - 5) - 84), abs((C - 5) - 80), abs((C - 5) - 65))
            pref_noobj = (clos_no <= clos_obj)

        if pref_noobj:
            # no objectness: use max class score directly
            cls_scores = raw[:, 4:].astype(np.float32)
            if cls_scores.size and (cls_scores.max() > 1.0 or cls_scores.min() < 0.0):
                cls_scores = 1.0 / (1.0 + np.exp(-cls_scores))
            if cls_scores.size == 0:
                cls_id = np.zeros((raw.shape[0],), dtype=np.int32)
                conf = np.zeros((raw.shape[0],), dtype=np.float32)
            else:
                cls_id = np.argmax(cls_scores, axis=1)
                conf = cls_scores[np.arange(cls_scores.shape[0]), cls_id]
        else:
            # with objectness: multiply obj and class prob
            obj_conf = raw[:, 4].astype(np.float32)
            cls_scores = raw[:, 5:].astype(np.float32)
            # If logits detected (outside [0,1]), apply sigmoid
            if obj_conf.max() > 1.0 or obj_conf.min() < 0.0:
                obj_conf = 1.0 / (1.0 + np.exp(-obj_conf))
            if cls_scores.size:
                if cls_scores.max() > 1.0 or cls_scores.min() < 0.0:
                    cls_scores = 1.0 / (1.0 + np.exp(-cls_scores))
                cls_id = np.argmax(cls_scores, axis=1)
                cls_conf = cls_scores[np.arange(cls_scores.shape[0]), cls_id]
            else:
                cls_id = np.zeros_like(obj_conf, dtype=np.int32)
                cls_conf = np.ones_like(obj_conf)
            conf = obj_conf * cls_conf

        # Filter by conf
        mask = conf >= self.conf_thres
        if not np.any(mask):
            return []
        boxes_cxcywh = boxes_cxcywh[mask]
        conf = conf[mask]
        cls_id = cls_id[mask]

        # Convert to x1y1x2y2 on letterboxed image scale
        cx, cy, w, h = boxes_cxcywh.T
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        boxes = np.stack([x1, y1, x2, y2], axis=1)

        # If boxes look normalized (very small widths/heights), scale up by input size
        bw = (boxes[:, 2] - boxes[:, 0])
        bh = (boxes[:, 3] - boxes[:, 1])
        if np.median(bw) <= 2.0 and np.median(bh) <= 2.0:
            boxes *= float(self.input_size)

        # Undo letterbox to original image scale
        r = ratio[0] if isinstance(ratio, tuple) else ratio
        boxes[:, [0, 2]] -= pad[0]
        boxes[:, [1, 3]] -= pad[1]
        boxes /= r

        # Clip to image size
        h0, w0 = orig_hw
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w0 - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h0 - 1)

        # Class filter if provided
        if self.classes_filter is not None:
            keep_cls = np.isin(cls_id, np.array(self.classes_filter))
            boxes = boxes[keep_cls]
            conf = conf[keep_cls]
            cls_id = cls_id[keep_cls]

        # NMS
        keep = nms(boxes, conf, self.iou_thres, self.max_det)
        boxes, conf, cls_id = boxes[keep], conf[keep], cls_id[keep]

        # Pack results
        res = []
        for b, s, c in zip(boxes, conf, cls_id):
            res.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s), int(c)])
        return res

    def _postprocess_nmsed(self, boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, orig_hw) -> List[List[float]]:
        if boxes.ndim == 3:
            boxes = boxes[0]
            scores = scores[0]
            classes = classes[0]
        # If normalized, scale up by input size
        if boxes.size and np.max(boxes) <= 2.0:
            boxes = boxes * float(self.input_size)
        # boxes expected as [N,4] in x1y1x2y2 already; clip
        h0, w0 = orig_hw
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w0 - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h0 - 1)

        # Filter by conf and classes
        mask = scores >= self.conf_thres
        if self.classes_filter is not None:
            mask &= np.isin(classes.astype(np.int32), np.array(self.classes_filter))
        boxes = boxes[mask]
        scores = scores[mask]
        classes = classes[mask]

        res = []
        for b, s, c in zip(boxes, scores, classes):
            res.append([float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(s), int(c)])
        return res

    def predict(self, img_bgr: np.ndarray) -> List[List[float]]:
        """Run inference and return list of [x1,y1,x2,y2,score,class_id]."""
        inp, ratio, pad, orig_hw = self._preprocess(img_bgr)
        debug = os.getenv('DEBUG_ALPR', '0') == '1'
        if self.use_saved_model:
            feeds = {self.sm_input_key: tf.convert_to_tensor(inp)}
            outs_dict = self.fn(**feeds)
            outs = list(outs_dict.values())
        else:
            feeds = {self.input_tensor: inp}
            try:
                outs = self.sess.run(self.output_tensors, feed_dict=feeds)
            except Exception as e:
                raise RuntimeError(
                    'Failed to run session on the provided .pb. This often happens when the graph is not frozen and contains extra placeholders (e.g., weights). '
                    'Please export a TensorFlow SavedModel or a properly frozen graph and pass that path to TFDetector.\nOriginal error: ' + str(e)
                )

        if debug:
            shapes = [tuple(np.array(o).shape) for o in outs]
            print(f"[DBG][TF] outputs shapes: {shapes}")

        # Try to detect NMS'ed outputs (boxes, scores, classes)
        if len(outs) >= 3:
            shapes = [np.array(o).shape for o in outs]
            # Find [*, N, 4], [*, N], [*, N]
            idx_boxes = next((i for i, s in enumerate(shapes) if len(s) >= 2 and s[-1] == 4), None)
            idx_scores = next((i for i, s in enumerate(shapes) if len(s) >= 1 and s[-1] != 4 and np.issubdtype(np.array(outs[i]).dtype, np.floating)), None)
            idx_classes = next((i for i, s in enumerate(shapes) if len(s) >= 1 and np.issubdtype(np.array(outs[i]).dtype, np.integer)), None)
            if idx_boxes is not None and idx_scores is not None and idx_classes is not None:
                boxes = np.array(outs[idx_boxes]).astype(np.float32)
                scores = np.array(outs[idx_scores]).astype(np.float32)
                classes = np.array(outs[idx_classes]).astype(np.int32)
                return self._postprocess_nmsed(boxes, scores, classes, orig_hw)

        # Otherwise: unify raw predictions possibly across multiple scales/heads
        def unify_each(outputs: List[np.ndarray]) -> List[np.ndarray]:
            arrs = []
            for o in outputs:
                a = np.array(o)
                if a.ndim == 4:
                    # Decide layout by comparing channel vs spatial dims.
                    # Typical YOLO heads look like [N, C(=65/84/144), H(=20/40/80), W(=20/40/80)] (NCHW)
                    # or [N, H, W, C]. If second dim > last dim, treat as NCHW; else NHWC.
                    if a.shape[1] > a.shape[-1]:
                        # NCHW -> [N, H*W, C]
                        n, c, h, w = a.shape
                        a = a.transpose(0, 2, 3, 1).reshape(n, h * w, c)
                    else:
                        # NHWC -> [N, H*W, C]
                        n, h, w, c = a.shape
                        a = a.reshape(n, h * w, c)
                elif a.ndim == 3:
                    # [N,C,K] or [N,K,C] -> [N,K,C]; if second dim looks like channels (< third), transpose
                    if a.shape[1] < a.shape[2]:
                        a = a.transpose(0, 2, 1)
                elif a.ndim == 2:
                    a = a[None, ...]
                else:
                    continue
                if a.ndim == 3:
                    arrs.append(a.astype(np.float32))
            return arrs

        arrs = unify_each(outs)
        # Prefer tensors that look like decoded predictions [N, K, C] with reasonable C (e.g., 5..512)
        # C==5 covers single-class heads (x,y,w,h,obj)
        direct = [a for a in arrs if 5 <= a.shape[2] <= 512]
        if direct:
            # If we have flattened head(s), prefer large K (e.g., 8400)
            # Further prefer heads with C around 65/84/85 when tied.
            def score_key(x):
                Cx = x.shape[2]
                closeness = min(abs(Cx - 85), abs(Cx - 84), abs(Cx - 65))
                return (-x.shape[1], closeness)
            direct.sort(key=score_key)
            raw = direct[0]
            return self._postprocess_raw(raw, ratio, pad, orig_hw)

        # Else try to combine per-K groups: boxes [N,K,4], obj [N,K,1], classes [N,K,nc]
        from collections import defaultdict
        groups = defaultdict(list)
        for a in arrs:
            groups[a.shape[1]].append(a)

        combos = []
        for K, lst in groups.items():
            boxes = [t for t in lst if t.shape[2] == 4]
            objs = [t for t in lst if t.shape[2] == 1]
            clss = [t for t in lst if t.shape[2] >= 2 and t.shape[2] != 4]
            if not boxes or not clss:
                continue
            b = boxes[0]
            c = sorted(clss, key=lambda x: x.shape[2], reverse=True)[0]
            if objs:
                o = objs[0]
            else:
                o = np.ones((b.shape[0], K, 1), dtype=np.float32)
            # ensure same batch and K
            if not (b.shape[0] == c.shape[0] == o.shape[0] and b.shape[1] == c.shape[1] == o.shape[1]):
                continue
            combos.append(np.concatenate([b, o, c], axis=2))

        if combos:
            combos.sort(key=lambda x: (x.shape[2], x.shape[1]), reverse=True)
            raw = combos[0]
            return self._postprocess_raw(raw, ratio, pad, orig_hw)

        # Fallback to first unified tensor
        raw = arrs[0] if arrs else np.array(outs[0], dtype=np.float32)
        return self._postprocess_raw(raw, ratio, pad, orig_hw)
