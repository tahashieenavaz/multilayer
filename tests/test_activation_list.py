import torch
from multilayer import mlp


def test_it_can_generate_correct_activation_function_sequences():
    encoder = mlp(
        10, 37, 32, 64, 256, activation=[torch.nn.ReLU, torch.nn.Tanh, torch.nn.SiLU]
    )
    assert isinstance(encoder[2], torch.nn.ReLU)
    assert isinstance(encoder[2 + 3], torch.nn.Tanh)
    assert isinstance(encoder[2 + 3 + 3], torch.nn.SiLU)


def test_it_can_generate_correct_activation_function_sequences_based_on_single_activation():
    encoder = mlp(10, 37, 32, 64, 256, activation=torch.nn.SELU)
    assert isinstance(encoder[2], torch.nn.SELU)
    assert isinstance(encoder[2 + 3], torch.nn.SELU)
    assert isinstance(encoder[2 + 3 + 3], torch.nn.SELU)
