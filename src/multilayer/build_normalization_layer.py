import torch


def build_normalization_layer(
    taxonomy: str, dimension: int, group_norm_division_factor: int
):
    if taxonomy in {"layernorm", "layer"}:
        return torch.nn.LayerNorm(dimension)
    elif taxonomy in {"group", "groupnorm"}:
        return torch.nn.GroupNorm(dimension // group_norm_division_factor, dimension)
    else:
        raise Exception("Invalid normalization layer passed.")
