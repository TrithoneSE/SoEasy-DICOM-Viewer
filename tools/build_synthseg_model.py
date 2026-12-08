"""Make dcv/models/synthseg_robust_2.0.onnx (the CT brain structures' networks, dcv/brain_ct.py) from SynthSeg-robust
2.0's official weights.

    python tools/build_synthseg_model.py            # needs h5py and onnx: pip install h5py onnx
    SYNTHSEG_BITS=16 python tools/build_synthseg_model.py   # the 16-bit variant (twice the size)

The weights (synthseg_robust_2.0.h5, 214,606,800 bytes, Apache-2.0, B. Billot et al.) are those FreeSurfer ships with
mri_synthseg; they are downloaded from FreeSurfer's server and checked against their SHA-256 before use. The three
networks (and the argmax / one-hot steps between them) become one ONNX graph. The convolution weights are stored as
8-bit integers with one scale per (output, input) channel pair (58 MB, a quarter of the original 32-bit weights; onnxruntime turns them
back into 32-bit floats when it loads the model, so the arithmetic and the speed are unchanged). On 23 adult head CTs
the labels agree with the 16-bit weights' in 97-99 % of the brain's voxels (a 1 mm shift of the box changes 10-15 %),
no structure is lost and the quality check flags the same scans. The model is too large for the repository: the
release build runs this (packaging/build.py).
"""
import hashlib
import os
import sys
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("SYNTHSEG_OUT") or os.path.join(ROOT, "dcv", "models", "synthseg_robust_2.0.onnx")
CACHE = os.path.join(ROOT, "packaging", "build", "synthseg_robust_2.0.h5")
SHA256 = "7bc30bf5c3d204f20c4a6cb5a283aedbcab6af1de927cda783f59b67d19cb01c"
KEY = f"SHA256E-s214606800--{SHA256}.0.h5"
BITS = int(os.environ.get("SYNTHSEG_BITS", "8"))
URL = f"https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/repo/annex.git/annex/objects/187/db4/{KEY}/{KEY}"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch():
    if os.path.isfile(CACHE) and sha256(CACHE) == SHA256:
        return CACHE
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    print("Downloading", URL, flush=True)
    tmp = CACHE + ".part"
    urllib.request.urlretrieve(URL, tmp)
    if sha256(tmp) != SHA256:
        os.remove(tmp)
        sys.exit("synthseg_robust_2.0.h5: wrong SHA-256, not used")
    os.replace(tmp, CACHE)
    return CACHE


def weights(path):
    import h5py
    W = {}
    with h5py.File(path, "r") as f:
        def grab(n, o):
            if hasattr(o, "shape"):
                p = n.split("/")
                W[(p[-2], p[-1].replace(":0", ""))] = np.array(o, np.float32)
        f.visititems(grab)
    return W


def build(W):
    from onnx import TensorProto, helper as H, numpy_helper
    nodes, inits = [], []
    count = [0]

    def name(s):
        count[0] += 1
        return f"{s}_{count[0]}"

    def const(arr, n, half=False):
        if half and BITS == 8:                     # 8-bit integers, one scale per (output, input) channel pair
            s = np.abs(arr).max(axis=(2, 3, 4), keepdims=True) / 127
            s = np.where(s > 0, s, 1).astype(np.float32)
            q = np.round(arr / s).astype(np.int8)
            inits.append(numpy_helper.from_array(q, n + "_q"))
            inits.append(numpy_helper.from_array(s, n + "_s"))
            nodes.append(H.make_node("Cast", [n + "_q"], [n + "_f"], to=TensorProto.FLOAT))
            nodes.append(H.make_node("Mul", [n + "_f", n + "_s"], [n]))
        elif half:                                 # stored as float16, cast back to float32 when loaded
            inits.append(numpy_helper.from_array(arr.astype(np.float16), n + "_h"))
            nodes.append(H.make_node("Cast", [n + "_h"], [n], to=TensorProto.FLOAT))
        else:
            inits.append(numpy_helper.from_array(arr, n))
        return n

    def conv(x, layer, act=True):
        k = W[(layer, "kernel")]                   # Keras (kx, ky, kz, in, out) -> ONNX (out, in, kx, ky, kz)
        w = const(np.ascontiguousarray(k.transpose(4, 3, 0, 1, 2)), layer + "_w", half=True)
        b = const(W[(layer, "bias")], layer + "_b")
        y = name(layer)
        nodes.append(H.make_node("Conv", [x, w, b], [y], kernel_shape=list(k.shape[:3]), pads=[k.shape[0] // 2] * 6))
        if not act:
            return y
        z = name(layer + "_elu")
        nodes.append(H.make_node("Elu", [y], [z], alpha=1.0))
        return z

    def bn(x, layer):
        ins = [x] + [const(W[(layer, q)], f"{layer}_{q}") for q in ("gamma", "beta", "moving_mean", "moving_variance")]
        y = name(layer)
        nodes.append(H.make_node("BatchNormalization", ins, [y], epsilon=1e-3))
        return y

    scales = const(np.array([1, 1, 2, 2, 2], np.float32), "scales2")

    def unet(x, pre, skip_levels):
        t, skips = x, []
        for lv in range(5):
            t = conv(conv(t, f"{pre}_conv_downarm_{lv}_0"), f"{pre}_conv_downarm_{lv}_1")
            skips.append(t)                        # the skip is taken before the batch norm
            t = bn(t, f"{pre}_bn_down_{lv}")
            if lv < 4:
                y = name("pool")
                nodes.append(H.make_node("MaxPool", [t], [y], kernel_shape=[2, 2, 2], strides=[2, 2, 2]))
                t = y
        for lv in range(4):
            y = name("up")
            nodes.append(H.make_node("Resize", [t, "", scales], [y], mode="nearest",
                                     coordinate_transformation_mode="asymmetric", nearest_mode="floor"))
            t = y
            if lv < skip_levels:                   # the denoiser has no skips on its two finest levels
                y = name("cat")
                nodes.append(H.make_node("Concat", [skips[3 - lv], t], [y], axis=1))
                t = y
            t = conv(conv(t, f"{pre}_conv_uparm_{5 + lv}_0"), f"{pre}_conv_uparm_{5 + lv}_1")
            t = bn(t, f"{pre}_bn_up_{lv}")
        return conv(t, f"{pre}_likelihood", act=False)

    def onehot(logits, depth):
        a = name("argmax")
        nodes.append(H.make_node("ArgMax", [logits], [a], axis=1, keepdims=0))
        y = name("onehot")
        nodes.append(H.make_node("OneHot", [a, const(np.array([depth], np.int64), name("depth")),
                                            const(np.array([0, 1], np.float32), name("vals"))], [y], axis=1))
        return y

    h = onehot(unet("image", "unet", 4), 5)
    h = onehot(unet(h, "l2l", 2), 5)
    cat = name("cat_in")
    nodes.append(H.make_node("Concat", ["image", h], [cat], axis=1))
    nodes.append(H.make_node("Softmax", [unet(cat, "unet2", 4)], ["post"], axis=1))
    g = H.make_graph(nodes, "synthseg_robust_2.0",
                     [H.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1, "X", "Y", "Z"])],
                     [H.make_tensor_value_info("post", TensorProto.FLOAT, [1, 33, "X", "Y", "Z"])], inits)
    m = H.make_model(g, opset_imports=[H.make_opsetid("", 17)], producer_name="SoEasy DICOM Viewer")
    m.ir_version = 8
    return m


def main():
    import importlib.util
    if importlib.util.find_spec("h5py") is None or importlib.util.find_spec("onnx") is None:
        sys.exit("needs h5py and onnx: python -m pip install h5py onnx")
    import onnx
    m = build(weights(fetch()))
    onnx.checker.check_model(m)
    onnx.save(m, OUT)
    print("Wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main()
