from enum import StrEnum


class NormalizationLayersEnum(StrEnum):
    LayerNorm = "layernorm"
    Layer = "layer"
    GroupNorm = "groupnorm"
    Group = "group"
