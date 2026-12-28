"""
D-FINE checkpoints converted to ``transformers`` by ``ustc-community``. Datasets follow the D-FINE README: ``*-coco``
trained on COCO, ``*-obj365`` on Objects365, and ``*-obj2coco*`` pre-trained on Objects365 and fine-tuned on COCO.

Backbone: "All variants use HGNetV2 backbones pretrained on ImageNet" (D-FINE paper, App. A.1.1), the
``PPHGNetV2_*_stage1`` weights of ``src/nn/backbone/hgnetv2.py`` in the D-FINE repository; PaddleClas documents the SSLD
stage-1 weights as distilled on "ImageNet1k+ImageNet22k" mined data (``docs/zh_CN/models/ImageNet1k/PP-HGNetV2.md``), so
ImageNet-1K and ImageNet-21K are declared.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata). Pinned to the commits read
in December 2026, with the files ``from_pretrained`` reads; the digest of ``model.safetensors`` is the Hub's LFS object
id, those of ``config.json`` and ``preprocessor_config.json`` the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile, TransformersFile, TransformersWeightsFactory

_WEIGHTS_FACTORY: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="ustc-community",
    origin=WorkOrigin(
        authors="Yansong Peng et al., University of Science and Technology of China",
        project_url="https://github.com/Peterande/D-FINE",
        paper_url="https://arxiv.org/abs/2410.13842",
    ),
    weights_license=License.APACHE_2_0,
)

D_FINE_WEIGHTS: tuple[ModelWeights, ...] = (
    _WEIGHTS_FACTORY.weights(
        "dfine-nano-coco",
        "066438d3d8f0da137a37b38fdf3368fd4afceced",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="19e06bdc873da819920a8d373b879721a5b9759d822f8213220bb09abbdab58b",
                size_bytes=15278996,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="7edf2d96d3deb10aa4ec920be0e8e444b617454545bb58093e32bd8e2b96fa2f",
                size_bytes=6557,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="cd38cd59999e7a95d68e487fbe5132df3d4e5c32a0836add57e6126ba0c4eaf1",
                size_bytes=444,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-small-coco",
        "f79e65b5fbb33ceb9d3ebba042955d7410c608f8",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="a144baff3a27bfd538fe37b11fa8d4fca5744b8c054b5301e7c699a1379cd18f",
                size_bytes=41497620,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="9f206c4c935c67c957af2f15c3333b4ff224e72b1881bc7bbde9f873edf4448e",
                size_bytes=6865,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-medium-coco",
        "4ab9f5e466432f4fcf9a9a023da6aa5ecc9c9829",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="5a53154fb87af91ad1ca3081599f21423a5681c46b613e15f2ff556837b02634",
                size_bytes=78699728,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="751deb25038ced3c7bbc8515914d71a0b4a5485486cd7c7a119c0adee209175e",
                size_bytes=6967,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-large-coco",
        "aa8f8211545e4cff5adf52ea512f9ac74a9824ec",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="4e9d77ba937ab6eb8537b183c1c05372262daaa552e7682d721417042e24a8dc",
                size_bytes=125618504,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="f2c0253fc97a75269dc4016e373122f87f7efa7d675d4ad0dedea6f050136b8d",
                size_bytes=6959,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-xlarge-coco",
        "ea4f6be7350bbe3c199ec6febc74168346cb5a68",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="3ac6ea37c6c995ed65a10beeda703249e97aac1bb40bda18cfaa1c2f6cdca4c5",
                size_bytes=251619400,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="f0f4c9d4364d6ad19d8c7f79d646f77611d61771c5bd06a895fa3d7f64c3e567",
                size_bytes=6873,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-small-obj2coco",
        "2b548d12a7623d674bb2aa2bf24022ce090b7736",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="8ff4a8332cf9507209fa443058d00752ebfede3f8cb497b91d4238369e3a57f7",
                size_bytes=41497620,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="a8e3c1ecda6040f54c27834b3f79c0d05181c77a70555262228924cec2aee59e",
                size_bytes=6966,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-medium-obj2coco",
        "e82849660b18b6eab3fbcc88c9560d844d919ab4",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="eb418ee9bcbaf052f57e71a695bad9af653355cef8defd547c8be75e9ab90bd8",
                size_bytes=78699728,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="dbb2e60ac30cf7cec3477617c6e1a5b03fec051ae60af4874c0fcc9dde4c4f44",
                size_bytes=6967,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-xlarge-obj2coco",
        "15f18d917eaddcedf9e3ffb082adcfb97a0b2d4d",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="19246b6d70c175d552752c8b7fac9b37516d8b14df2476a2cfd174837fc4df37",
                size_bytes=251619400,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="cad171dc7c4e51891f57db3fdee3d47b68ca73a786b61fddbeeb63ccc883e5b2",
                size_bytes=6974,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-large-obj2coco-e25",
        "c89de47153e338c07cddc81fc21a776b97cbf75e",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="82508394c2070c7d82c286b78f8b4b42dd64b5a3144578427c6e67b07b9f8154",
                size_bytes=125618504,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="b3cc9b27711d161f6b6fa9b5c6a8a7417403113ffe45e5f358829fbe1c15d206",
                size_bytes=6973,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-small-obj365",
        "2f6da2b7f591abc61a55beda9debd67aca3ef4d3",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="71317b2f75c9475ea655f14bb6bcd4cb8d49d3cd72cb06d5b632d146de79e1d9",
                size_bytes=42966548,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="0cf955da0db63e62a6414aeceb0b3eff7da019a85424f587ca27599b857f4f85",
                size_bytes=20194,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-medium-obj365",
        "f0fa3695138f3886d0da3f8dd17697e2ee8fc00f",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="0612b5b23f1438eae4d0eaeca07e0efef0b9e44cb23f14610eb7a563144094e8",
                size_bytes=80462640,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="24381b19ce976475e1fed0e8680ffb6229c4f6460bdd031f6cdaf4e9b4715d53",
                size_bytes=20195,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-large-obj365",
        "2dc2718932a27647f1fa8a287dbfdf67376fa636",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="e4880fecd3d2b683d7fb9219ddc509d20f613d2ef34d99c8d91e55287b20596a",
                size_bytes=127969496,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="97f0a43d8e53b13a6c822de6d62b8c97152d059e20ae0abe159e2f0d39905047",
                size_bytes=20201,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365),
    ),
    _WEIGHTS_FACTORY.weights(
        "dfine-xlarge-obj365",
        "a99923ec2727499f769a82edba864299fceaca48",
        (
            SnapshotFile(
                path=TransformersFile.WEIGHTS,
                sha256="74368f0df9f005f99c492ce7389cd2b4030c94314e2e63b4ac5d5c66b051ff7a",
                size_bytes=253970328,
            ),
            SnapshotFile(
                path=TransformersFile.CONFIG,
                sha256="a3883dc9e74bbff55ab2443974883df0fe6110e5bc9aa61eff82efd74556cde9",
                size_bytes=20202,
            ),
            SnapshotFile(
                path=TransformersFile.IMAGE_PROCESSOR,
                sha256="7e9e2245806aa3ef068a5321f5eebee3116fa4cec560173231954ffaca930eca",
                size_bytes=470,
            ),
        ),
        (DatasetTerms.IMAGENET_1K, DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365),
    ),
)
"""Every checkpoint of the family, pinned with its configuration and processor files."""
