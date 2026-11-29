import torch
from typing import Type


def mlp(
    input_dimension,
    output_dimension,
    *hiddens,
    activation: Type[torch.nn.Module] = torch.nn.GELU,
):
    layers = [
        torch.nn.Linear(input_dimension, hiddens[0], bias=False),
        torch.nn.LayerNorm(hiddens[0]),
        activation(),
    ]
    for a, b in zip(hiddens[:-1], hiddens[1:]):
        layers.extend(
            [torch.nn.Linear(a, b, bias=False), torch.nn.LayerNorm(b), activation()]
        )
    layers.append(torch.nn.Linear(hiddens[-1], output_dimension))
    return torch.nn.Sequential(*layers)
