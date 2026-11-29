import torch
from typing import Type
from enum import StrEnum


class NormalizationLayersEnum(StrEnum):
    LayerNorm = "layernorm"
    Layer = "layer"
    GroupNorm = "groupnorm"
    Group = "group"


def build_normalization_layer(
    taxonomy: str, dimension: int, group_norm_division_factor: int
):
    if taxonomy in {"layernorm", "layer"}:
        return torch.nn.LayerNorm(dimension)
    elif taxonomy in {"group", "groupnorm"}:
        return torch.nn.GroupNorm(dimension // group_norm_division_factor, dimension)
    else:
        raise Exception("Invalid normalization layer passed.")


def mlp(
    input_dimension,
    output_dimension,
    *hiddens,
    activation: Type[torch.nn.Module] = torch.nn.GELU,
    normalization_layer: NormalizationLayersEnum = "layernorm",
    group_norm_division_factor: int = 8,
):
    layers = [
        torch.nn.Linear(input_dimension, hiddens[0], bias=False),
        build_normalization_layer(
            normalization_layer, hiddens[0], group_norm_division_factor
        ),
        activation(),
    ]
    for a, b in zip(hiddens[:-1], hiddens[1:]):
        layers.extend(
            [
                torch.nn.Linear(a, b, bias=False),
                build_normalization_layer(
                    normalization_layer, b, group_norm_division_factor
                ),
                activation(),
            ]
        )
    layers.append(torch.nn.Linear(hiddens[-1], output_dimension))
    return torch.nn.Sequential(*layers)
