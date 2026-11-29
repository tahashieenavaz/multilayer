import torch
from .build_normalization_layer import build_normalization_layer
from typing import Type, Optional
from multilayer.enums import NormalizationLayersEnum


def mlp(
    input_dimension: int,
    output_dimension: int,
    *hiddens: list[int],
    activation: Type[torch.nn.Module] | list[Type[torch.nn.Module]] = torch.nn.GELU,
    output_activation: Optional[Type[torch.nn.Module]] = None,
    normalization_layer: NormalizationLayersEnum = "layernorm",
    group_norm_division_factor: int = 8,
):
    if isinstance(activation, list):
        if len(activation) != len(hiddens):
            raise Exception(
                "The size of activations provided does not match with the number of hidden layers."
            )
    else:
        activation = [activation] * len(hiddens)

    layers = [
        torch.nn.Linear(input_dimension, hiddens[0], bias=False),
        build_normalization_layer(
            normalization_layer, hiddens[0], group_norm_division_factor
        ),
        activation[0](),
    ]
    for i, (a, b) in enumerate(zip(hiddens[:-1], hiddens[1:])):
        layers.extend(
            [
                torch.nn.Linear(a, b, bias=False),
                build_normalization_layer(
                    normalization_layer, b, group_norm_division_factor
                ),
                activation[i + 1](),
            ]
        )
    layers.append(torch.nn.Linear(hiddens[-1], output_dimension))

    if output_activation is not None:
        layers.append(output_activation())

    return torch.nn.Sequential(*layers)
