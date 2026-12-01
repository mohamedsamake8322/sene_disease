"""F2 DINOv2-base classifier used by the production API."""

import torch
from torch import Tensor, nn
from transformers import AutoModel


class F2Model(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_classes: int,
        num_cultures: int,
        num_types: int,
        image_size: int,
        temperature: float,
        backbone: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.bb = (
            backbone
            if backbone is not None
            else AutoModel.from_pretrained(model_name, use_safetensors=True)
        )
        config = getattr(self.bb, "config", None)
        hidden_size = getattr(config, "hidden_size", None)
        if not isinstance(hidden_size, int) or hidden_size <= 0:
            raise ValueError("Le backbone F2 doit exposer un hidden_size positif.")
        feature_size = 2 * hidden_size
        self.head = nn.Linear(feature_size, num_classes)
        self.aux_culture = nn.Linear(feature_size, num_cultures)
        self.aux_type = nn.Linear(feature_size, num_types)
        self.image_size = image_size
        self.temperature = temperature
        self.culture_names: list[str] = []
        self.type_names: list[str] = []

    def forward(self, pixel_values: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        hidden = self.bb(pixel_values=pixel_values).last_hidden_state
        features = torch.cat((hidden[:, 0], hidden[:, 1:].mean(dim=1)), dim=1)
        return (
            self.head(features),
            self.aux_culture(features),
            self.aux_type(features),
        )
