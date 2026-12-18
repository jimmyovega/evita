# Vendored unchanged from https://huggingface.co/ZhengPeng7/BiRefNet_lite-matting
# (revision 99c33412e3f58e1f33187abdc8c435c645243690, BiRefNet_config.py), MIT licence: see
# LICENSE in this folder (from github.com/ZhengPeng7/BiRefNet). Used only by
# models/convert/birefnet_lite_matting.py for Evita's offline ONNX conversion (#104).
from transformers import PretrainedConfig

class BiRefNetConfig(PretrainedConfig):
    model_type = "SegformerForSemanticSegmentation"
    def __init__(
        self,
        bb_pretrained=False,
        **kwargs
    ):
        self.bb_pretrained = bb_pretrained
        super().__init__(**kwargs)
