import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset, Dataset

COLLISION_TYPES = ["single", "t-bone", "rear-end", "sideswipe", "head-on"]
TYPE_TO_IDX = {t: i for i, t in enumerate(COLLISION_TYPES)}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _kfold_indices(n, n_folds, fold_idx, seed):
    """Deterministic k-fold split: same seed -> same folds every run, so
    fold 0 of a baseline run and fold 0 of a temporal run see the exact same
    held-out clips (fair comparison)."""
    rng = np.random.RandomState(seed)
    order = rng.permutation(n)
    chunks = np.array_split(order, n_folds)
    val_idx = chunks[fold_idx]
    fit_idx = np.concatenate([chunks[i] for i in range(n_folds) if i != fold_idx])
    return fit_idx, val_idx


class AccidentDataset(Dataset):
    """Loads ACCIDENT benchmark clips as fixed-length sampled frame sequences.

    Supports both the real metadata schema (path_col="path", has an official
    split column) and the synthetic schema (path_col="rgb_path", no split
    column -> pass split=None to use every row).

    `subset="fit"`/`"val"` with `fold_idx`/`n_folds` carves a deterministic
    k-fold cross-validation slice out of a split that has no official val set.
    """

    def __init__(
        self,
        csv_path,
        dataset_root,
        split=None,
        subset=None,
        fold_idx=0,
        n_folds=5,
        val_seed=42,
        num_frames=16,
        frame_size=224,
        path_col="path",
        split_col="split_in_distribution",
        augment=False,
    ):
        df = pd.read_csv(csv_path)
        if split is not None:
            df = df[df[split_col] == split].reset_index(drop=True)

        if subset in ("fit", "val"):
            fit_idx, val_idx = _kfold_indices(len(df), n_folds, fold_idx, val_seed)
            df = df.iloc[fit_idx] if subset == "fit" else df.iloc[val_idx]
            df = df.reset_index(drop=True)

        self.df = df
        self.dataset_root = dataset_root
        self.num_frames = num_frames
        self.frame_size = frame_size
        self.path_col = path_col
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def _sample_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            raise RuntimeError(f"Could not read frame count from {video_path}")

        indices = np.linspace(0, max(total - 1, 0), self.num_frames).astype(int)
        wanted = set(indices.tolist())

        frame_map = {}
        current = 0
        while cap.isOpened() and len(frame_map) < len(wanted):
            ret, frame = cap.read()
            if not ret:
                break
            if current in wanted:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, (self.frame_size, self.frame_size))
                frame_map[current] = frame
            current += 1
        cap.release()

        ordered = []
        last = None
        blank = np.zeros((self.frame_size, self.frame_size, 3), dtype=np.uint8)
        for i in indices:
            i = int(i)
            if i in frame_map:
                last = frame_map[i]
            ordered.append(last if last is not None else blank)

        return np.stack(ordered, axis=0)  # [T, H, W, C] uint8

    def _augment(self, clip_uint8):
        """Applies the same random flip/brightness/contrast to every frame in
        the clip (temporal consistency), returning (clip, did_flip)."""
        did_flip = np.random.rand() < 0.5
        if did_flip:
            clip_uint8 = clip_uint8[:, :, ::-1, :]

        contrast = np.random.uniform(0.85, 1.15)
        brightness = np.random.uniform(-15, 15)
        clip = clip_uint8.astype(np.float32)
        clip = np.clip((clip - 128.0) * contrast + 128.0 + brightness, 0, 255)
        return clip.astype(np.uint8), did_flip

    def _to_tensor(self, clip_uint8):
        clip = clip_uint8.astype(np.float32) / 255.0
        clip = (clip - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(clip).permute(0, 3, 1, 2).float()  # [T, C, H, W]

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video_path = os.path.join(self.dataset_root, row[self.path_col])
        clip_uint8 = self._sample_frames(video_path)

        center_x = float(row["center_x"])
        center_y = float(row["center_y"])

        if self.augment:
            clip_uint8, did_flip = self._augment(clip_uint8)
            if did_flip:
                center_x = 1.0 - center_x

        clip = self._to_tensor(clip_uint8)

        type_label = TYPE_TO_IDX[row["type"]]
        duration = float(row["duration"]) if float(row["duration"]) > 0 else 1.0
        time_label = min(max(float(row["accident_time"]) / duration, 0.0), 1.0)
        location_label = torch.tensor([center_x, center_y], dtype=torch.float32)

        return {
            "clip": clip,
            "type": torch.tensor(type_label, dtype=torch.long),
            "time": torch.tensor(time_label, dtype=torch.float32),
            "location": location_label,
            "path": row[self.path_col],
        }


def build_datasets(
    real_csv,
    real_root,
    synthetic_csv=None,
    synthetic_root=None,
    num_frames=16,
    frame_size=224,
    fold_idx=0,
    n_folds=5,
    val_seed=42,
):
    """Returns (train_dataset, val_dataset, test_dataset).

    train = real "fit" fold of the official train split + (optionally) all
            synthetic clips, with augmentation enabled.
    val   = held-out fold of the real official train split (real data only,
            no augmentation) -- used for checkpoint selection.
    test  = official real test split, touched only for final evaluation.
    """
    common = dict(num_frames=num_frames, frame_size=frame_size)

    real_fit = AccidentDataset(
        real_csv, real_root, split="train", subset="fit",
        fold_idx=fold_idx, n_folds=n_folds, val_seed=val_seed, augment=True, **common,
    )
    real_val = AccidentDataset(
        real_csv, real_root, split="train", subset="val",
        fold_idx=fold_idx, n_folds=n_folds, val_seed=val_seed, augment=False, **common,
    )
    real_test = AccidentDataset(
        real_csv, real_root, split="test", augment=False, **common,
    )

    train_parts = [real_fit]
    if synthetic_csv is not None:
        synthetic_fit = AccidentDataset(
            synthetic_csv, synthetic_root or real_root,
            path_col="rgb_path", augment=True, **common,
        )
        train_parts.append(synthetic_fit)

    train_dataset = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    return train_dataset, real_val, real_test
