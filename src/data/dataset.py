"""ISKELET — PyTorch Dataset / DataLoader katmani.

Bolme dosyasini (data/splits/*.csv) tek dogruluk kaynagi olarak okur;
goruntu yolunu rel_path kolonundan kurar, etiketi dx_idx kolonundan alir.
Sinif sirasi configs/default.yaml -> data.classes ile SABITtir.

Planlanan API
-------------
    class HAM10000Dataset(torch.utils.data.Dataset):
        def __init__(self, split_csv, images_dir, split, transform=None)
        def __len__(self) -> int
        def __getitem__(self, i) -> tuple[Tensor, int]

    build_transforms(cfg, train: bool) -> Compose
        # train ve augment.enabled=True ise: RandomHorizontalFlip, RandomVerticalFlip,
        # RandomRotation(20), ColorJitter  (B9-3 ablasyonunda augment.enabled=False)
        # her durumda: ToTensor + Normalize(ImageNet mean/std)

    build_loaders(cfg, seed) -> dict[str, DataLoader]
"""
from __future__ import annotations

raise NotImplementedError("dataset.py henuz yazilmadi.")
