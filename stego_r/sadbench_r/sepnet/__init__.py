"""Lazy construction of the pinned Apache-2.0 SepNet detector.

The package can be imported without PyTorch. ``build_model`` imports the
backend on demand and returns an untrained model in evaluation mode.
"""

SOURCE_REVISION = "60265229e59a6269b48d52c2cf2e01bf2fb241c3"


def build_model(seed: int = 0):
    """Build deterministic CPU weights; preserve the caller's CPU RNG state.

    Input: an N x 1 x H x W tensor. Output: N x 2 class probabilities.
    Pixel scaling and the cover/stego class mapping belong to the runner.
    """
    import torch

    from .model import model

    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        torch.set_rng_state(generator.get_state())
        return model().eval()


__all__ = ["SOURCE_REVISION", "build_model"]
