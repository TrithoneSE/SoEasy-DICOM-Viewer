"""Make dcv/models/brain_mindmap16.onnx (the MR brain structures' network, run with onnxruntime by the desktop app,
dcv/brain.py, and the web version, web/src/seg/brainmr.ts) from dcv/models/brain_mindmap16.npz, its weights (also
run with numpy by dcv/brain.py where onnxruntime is missing).

    python tools/build_mindmap_onnx.py            # needs onnx: pip install onnx

The same MeshNet: 13 dilated 3 x 3 x 3 convolutions, each followed by the per-channel GroupNorm and GELU (tanh form),
then the 1 x 1 classifier; the argmax over the 18 classes is in the graph, so the output is the 256^3 labels (uint8),
not 18 x 256^3 logits. The GroupNorm's mean and variance are taken in three steps of 256 values (rows, then planes,
then the cube) and applied with BatchNormalization: onnxruntime-web's InstanceNormalization sums the 16.7 M values of a
channel in one run of 32-bit floats and was 3 % off (the labels then agreed with the desktop's in only 97 %).
32-bit floats throughout (the desktop keeps the activations in 16 bits): on an adult T1 the labels agreed with the
desktop's numpy run in 99.98 % of the brain's voxels (Dice 0.999-1.000 per class), in a browser and in Python alike;
the network 19 s instead of ~45 s with numpy on a 4-core PC.
The model is small (340 kB) and kept in the repository, so the web build needs no Python.
"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "dcv", "models", "brain_mindmap16.npz")
OUT = os.path.join(ROOT, "dcv", "models", "brain_mindmap16.onnx")
DILATIONS = (1, 3, 5, 7, 13, 19, 31, 19, 13, 7, 5, 3, 1)      # dcv/brain.py DILATIONS


def build(src=SRC, out=OUT):
    from onnx import TensorProto, checker, helper as H, numpy_helper, save
    z = np.load(src)
    nodes, inits = [], []

    def init(name, a):
        inits.append(numpy_helper.from_array(np.ascontiguousarray(a.astype(np.float32)), name))

    inits.append(numpy_helper.from_array(np.array([4], np.int64), "ax4"))
    inits.append(numpy_helper.from_array(np.array([3], np.int64), "ax3"))
    inits.append(numpy_helper.from_array(np.array([0, 2, 3, 4], np.int64), "ax_rest"))
    inits.append(numpy_helper.from_array(np.array(4, np.int64), "i4"))
    # the length of a row (axis 4): the image may have any size (the app gives 256^3; the self-test a small one)
    nodes.append(H.make_node("Shape", ["image"], ["shape"]))
    nodes.append(H.make_node("Gather", ["shape", "i4"], ["row_i"], axis=0))
    nodes.append(H.make_node("Cast", ["row_i"], ["row"], to=TensorProto.FLOAT))
    x = "image"
    for i, d in enumerate(DILATIONS):
        init(f"w{i}", z[f"w{i}"])
        init(f"g{i}", z[f"g{i}"])
        init(f"b{i}", z[f"b{i}"])
        c = f"c{i}"
        nodes.append(H.make_node("Conv", [x, f"w{i}"], [c], kernel_shape=[3, 3, 3], dilations=[d] * 3, pads=[d] * 6))
        # mean and mean square per channel, 256 values at a time
        nodes.append(H.make_node("ReduceMean", [c, "ax4"], [f"m1_{i}"], keepdims=1))
        nodes.append(H.make_node("ReduceMean", [f"m1_{i}", "ax3"], [f"m2_{i}"], keepdims=1))
        nodes.append(H.make_node("ReduceMean", [f"m2_{i}", "ax_rest"], [f"mean{i}"], keepdims=0))
        nodes.append(H.make_node("ReduceSumSquare", [c, "ax4"], [f"q1_{i}"], keepdims=1))
        nodes.append(H.make_node("ReduceMean", [f"q1_{i}", "ax3"], [f"q2_{i}"], keepdims=1))
        nodes.append(H.make_node("ReduceMean", [f"q2_{i}", "ax_rest"], [f"q3_{i}"], keepdims=0))
        nodes.append(H.make_node("Div", [f"q3_{i}", "row"], [f"ms{i}"]))
        nodes.append(H.make_node("Mul", [f"mean{i}", f"mean{i}"], [f"mm{i}"]))
        nodes.append(H.make_node("Sub", [f"ms{i}", f"mm{i}"], [f"v{i}"]))
        nodes.append(H.make_node("Relu", [f"v{i}"], [f"var{i}"]))                      # no negative variance
        nodes.append(H.make_node("BatchNormalization", [c, f"g{i}", f"b{i}", f"mean{i}", f"var{i}"], [f"n{i}"], epsilon=1e-5))
        nodes.append(H.make_node("Gelu", [f"n{i}"], [f"a{i}"], approximate="tanh"))
        x = f"a{i}"
    init("wc", z["wc"])
    init("bc", z["bc"])
    nodes.append(H.make_node("Conv", [x, "wc", "bc"], ["logits"], kernel_shape=[1, 1, 1]))
    nodes.append(H.make_node("ArgMax", ["logits"], ["classes"], axis=1, keepdims=0))     # the first of equal ones
    nodes.append(H.make_node("Cast", ["classes"], ["labels"], to=TensorProto.UINT8))
    dims = ["d0", "d1", "d2"]
    graph = H.make_graph(nodes, "meshnet_mindmap16", [H.make_tensor_value_info("image", TensorProto.FLOAT, [1, 1] + dims)],
                         [H.make_tensor_value_info("labels", TensorProto.UINT8, [1] + dims)], inits)
    model = H.make_model(graph, opset_imports=[H.make_opsetid("", 20)], producer_name="SoEasy DICOM Viewer")
    model.ir_version = 9
    checker.check_model(model)
    save(model, out)
    return out


if __name__ == "__main__":
    print("wrote", build())
