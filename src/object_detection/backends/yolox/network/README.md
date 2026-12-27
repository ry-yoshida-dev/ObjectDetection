# network

## Overview

YOLOX as a PyTorch module, for inference only. Layers and parameter names follow `yolox/models` of the [YOLOX repository](https://github.com/Megvii-BaseDetection/YOLOX) (Copyright Megvii Inc., Apache-2.0), so its checkpoints load by name, and the output is that of the ONNX files its authors export.

## Components

| Component | Description |
| --------- | ----------- |
| [architecture.py](./architecture.py) | `YoloxArchitecture`, the sizes from `nano` to `x`. |
| [model.py](./model.py) | `YoloxNetwork`, the whole network, created from the parameters of a checkpoint. |
| [backbone.py](./backbone.py) | `YoloxBackbone` (CSPDarknet), features of the image at three strides. |
| [feature_pyramid.py](./feature_pyramid.py) | `YoloxFeaturePyramid` (PAFPN), which mixes the strides. |
| [head.py](./head.py) | `YoloxHead`, box, objectness and class scores at every position. |
| [convolution.py](./convolution.py) | `Convolution`, with batch normalization and SiLU. |
| [depthwise_convolution.py](./depthwise_convolution.py) | `DepthwiseConvolution`, the 3x3 convolution of `nano`. |
| [bottleneck.py](./bottleneck.py) | `Bottleneck`, the block the stages repeat. |
| [cross_stage_partial.py](./cross_stage_partial.py) | `CrossStagePartial`, one stage. |
| [spatial_pyramid_pooling.py](./spatial_pyramid_pooling.py) | `SpatialPyramidPooling`, maxima over windows of several sizes. |
| [focus.py](./focus.py) | `Focus`, the first layer. |
