"""
LW-DETR checkpoints converted to ``transformers``. Following the LW-DETR paper, ``*_30e_objects365`` are the 30-epoch
Objects365 pre-training and ``*_60e_coco`` are those fine-tuned on COCO for 60 epochs.

Backbone: a ViT pre-trained on Objects365 with CAEv2 "based on the pretrained models" (LW-DETR paper and README), which
neither names; no further pre-training dataset is declared.

Every repository's model card declares ``license: apache-2.0`` (Hugging Face Hub metadata). Pinned to the commits read
in December 2026, with the files ``from_pretrained`` reads; the digest of ``model.safetensors`` is the Hub's LFS object
id, those of ``config.json`` and ``preprocessor_config.json`` the sha256 of the downloaded files.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelWeights, SnapshotFile

from ..checkpoint_file import DetrCheckpointFile
from ..publisher import DetrWeightsPublisher

_PUBLISHER: DetrWeightsPublisher = DetrWeightsPublisher(
    owner="AnnaZhang",
    origin=WorkOrigin(
        authors="Qiang Chen et al., Baidu",
        project_url="https://github.com/Atten4Vis/LW-DETR",
        paper_url="https://arxiv.org/abs/2406.03459",
    ),
    weights_license=License.APACHE_2_0,
)

LW_DETR_WEIGHTS: tuple[ModelWeights, ...] = (
    _PUBLISHER.weights(
        "lwdetr_tiny_60e_coco",
        "4b636b514dcf623f6eafc9e1ab63b8ad5c513925",
        SnapshotFile(
            path=DetrCheckpointFile.WEIGHTS,
            sha256="42dece9592febf9a340a660014710507cbfa50d04b5dd9b67c5514a9978813e6",
            size_bytes=48266520,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.CONFIG,
            sha256="71b79e99f9bf606fc4085ae9df856aa81d452ddce4266942256f98106b4e3552",
            size_bytes=5591,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.PROCESSOR,
            sha256="da15008431fb559c8611bef5a99b05ed423b32379da48fef8bb6445299a05a04",
            size_bytes=450,
        ),
        (DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _PUBLISHER.weights(
        "lwdetr_small_60e_coco",
        "deebf67dc6e174fe3f4c83d7d5f9ea7eaa651197",
        SnapshotFile(
            path=DetrCheckpointFile.WEIGHTS,
            sha256="152597c899b33e07f929e501d2f3d9c87825b17170031632e33dceed172673b0",
            size_bytes=58297008,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.CONFIG,
            sha256="0fda7252545d44e6b4f0ab10a8388f1565e3411e6c70cd38a137dcb866a0bbf2",
            size_bytes=5711,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.PROCESSOR,
            sha256="da15008431fb559c8611bef5a99b05ed423b32379da48fef8bb6445299a05a04",
            size_bytes=450,
        ),
        (DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _PUBLISHER.weights(
        "lwdetr_medium_60e_coco",
        "f7e65ca24c5bdc13acdb230e3fb89cdb5bb363b8",
        SnapshotFile(
            path=DetrCheckpointFile.WEIGHTS,
            sha256="1707a8b1112d469f8edea743604f9ee4c6c8a3d13be1f54e5853e07cce61e16c",
            size_bytes=113017416,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.CONFIG,
            sha256="d04681b8a578091d2e6a0087e5aa5dd6ec3e08b39927c1bc4515df2c00b502f3",
            size_bytes=5711,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.PROCESSOR,
            sha256="da15008431fb559c8611bef5a99b05ed423b32379da48fef8bb6445299a05a04",
            size_bytes=450,
        ),
        (DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _PUBLISHER.weights(
        "lwdetr_large_60e_coco",
        "1a96e2659a637027892e987104556b8a7ec7aac9",
        SnapshotFile(
            path=DetrCheckpointFile.WEIGHTS,
            sha256="c9d4a1066e29df42e9bbe81cdaf0cd877c0d500e90c50d5cfbbf606f23f4ac5c",
            size_bytes=187408048,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.CONFIG,
            sha256="4ce0d981459da716bc4b883a5d5d7dab437396c40f2d57722af20fa1edc09351",
            size_bytes=5730,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.PROCESSOR,
            sha256="da15008431fb559c8611bef5a99b05ed423b32379da48fef8bb6445299a05a04",
            size_bytes=450,
        ),
        (DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _PUBLISHER.weights(
        "lwdetr_xlarge_60e_coco",
        "773f350103149fcc58ea5a0d944b469484e12470",
        SnapshotFile(
            path=DetrCheckpointFile.WEIGHTS,
            sha256="2918313e50816fe9a9593e7f90a945b645c96492cdd2214002b15217b43979db",
            size_bytes=472275600,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.CONFIG,
            sha256="a2d2679802faab8c918eed6f6b333516fd2db45491c3fb9664d53510bc0206f3",
            size_bytes=5730,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.PROCESSOR,
            sha256="da15008431fb559c8611bef5a99b05ed423b32379da48fef8bb6445299a05a04",
            size_bytes=450,
        ),
        (DatasetTerms.OBJECTS365, DatasetTerms.COCO),
    ),
    _PUBLISHER.weights(
        "lwdetr_tiny_30e_objects365",
        "dd682f7b76fe5d200d1337b13c33c40a9dddbba2",
        SnapshotFile(
            path=DetrCheckpointFile.WEIGHTS,
            sha256="13819d11f5cd0531f7f00bd93cca451838a808d09b42d51dc54667d9f82cd13a",
            size_bytes=52224352,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.CONFIG,
            sha256="8df95eac05fcbbbc4f7bd066564e82fd669129b0054282c1d9711e09849593a1",
            size_bytes=17837,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.PROCESSOR,
            sha256="da15008431fb559c8611bef5a99b05ed423b32379da48fef8bb6445299a05a04",
            size_bytes=450,
        ),
        (DatasetTerms.OBJECTS365,),
    ),
    _PUBLISHER.weights(
        "lwdetr_small_30e_objects365",
        "df0f799eaff56fa1792196cdf4f99ce6f3d4ed5a",
        SnapshotFile(
            path=DetrCheckpointFile.WEIGHTS,
            sha256="cd7d1a18f4f501849f6771919575312018c90e2dd5d2ad262daf602bdeda4d76",
            size_bytes=62254840,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.CONFIG,
            sha256="475474d23dd6d19f70d4ae87ce0014755b55b60489cfa928460038a9bcac652d",
            size_bytes=17957,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.PROCESSOR,
            sha256="da15008431fb559c8611bef5a99b05ed423b32379da48fef8bb6445299a05a04",
            size_bytes=450,
        ),
        (DatasetTerms.OBJECTS365,),
    ),
    _PUBLISHER.weights(
        "lwdetr_medium_30e_objects365",
        "2202eb234336150d1266d36ae70ac50c7e1fabd4",
        SnapshotFile(
            path=DetrCheckpointFile.WEIGHTS,
            sha256="d7beab0553a3ccbbef25b4583a98ea41dd2560db6eaf07153ea17b7577900ba0",
            size_bytes=116975264,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.CONFIG,
            sha256="1010be5ced943e2b5ae6ba135f650e2fa3a74ae747989e3dd55ee3f4179a95e6",
            size_bytes=17957,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.PROCESSOR,
            sha256="da15008431fb559c8611bef5a99b05ed423b32379da48fef8bb6445299a05a04",
            size_bytes=450,
        ),
        (DatasetTerms.OBJECTS365,),
    ),
    _PUBLISHER.weights(
        "lwdetr_large_30e_objects365",
        "0ddf6ccdc5889c02f1de7954fd35fcb2d0007d39",
        SnapshotFile(
            path=DetrCheckpointFile.WEIGHTS,
            sha256="1b8ffcb61b915d0533d535792e22f9e8b66d86fca930b7ea569f175307a267de",
            size_bytes=193337088,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.CONFIG,
            sha256="8bb9927e0783ecd3e4884d84ec8aa1acb314451d77b444f8787a6e01786c1a53",
            size_bytes=17976,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.PROCESSOR,
            sha256="da15008431fb559c8611bef5a99b05ed423b32379da48fef8bb6445299a05a04",
            size_bytes=450,
        ),
        (DatasetTerms.OBJECTS365,),
    ),
    _PUBLISHER.weights(
        "lwdetr_xlarge_30e_objects365",
        "3a2d3e28e4b56d638cd0bef320f644fa9b56ab44",
        SnapshotFile(
            path=DetrCheckpointFile.WEIGHTS,
            sha256="da329963acaccb17d2c19f1354abb426de06eb29b97da0c3506b43a455730514",
            size_bytes=478204624,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.CONFIG,
            sha256="8815ac82dfa074a442a345c61a7c2c1dff6751559570bf9b985b866687a38e56",
            size_bytes=17976,
        ),
        SnapshotFile(
            path=DetrCheckpointFile.PROCESSOR,
            sha256="da15008431fb559c8611bef5a99b05ed423b32379da48fef8bb6445299a05a04",
            size_bytes=450,
        ),
        (DatasetTerms.OBJECTS365,),
    ),
)
"""Every checkpoint of the family, pinned with its configuration and processor files."""
