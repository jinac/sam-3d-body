# Copyright (c) Meta Platforms, Inc. and affiliates.

import numpy as np
import torch
from torch.utils.data import default_collate


class NoCollate:
    def __init__(self, data):
        self.data = data


def prepare_batch(
    img,
    transform,
    boxes,
    masks=None,
    masks_score=None,
    cam_int=None,
):
    """A helper function to prepare data batch for SAM 3D Body model inference."""
    height, width = img.shape[:2]

    # construct batch data samples
    data_list = []
    for idx in range(boxes.shape[0]):
        data_info = dict(img=img)
        data_info["bbox"] = boxes[idx]  # shape (4,)
        data_info["bbox_format"] = "xyxy"

        if masks is not None:
            data_info["mask"] = masks[idx].copy()
            if masks_score is not None:
                data_info["mask_score"] = masks_score[idx]
            else:
                data_info["mask_score"] = np.array(1.0, dtype=np.float32)
        else:
            data_info["mask"] = np.zeros((height, width, 1), dtype=np.uint8)
            data_info["mask_score"] = np.array(0.0, dtype=np.float32)

        data_list.append(transform(data_info))

    batch = default_collate(data_list)

    max_num_person = batch["img"].shape[0]
    for key in [
        "img",
        "img_size",
        "ori_img_size",
        "bbox_center",
        "bbox_scale",
        "bbox",
        "affine_trans",
        "mask",
        "mask_score",
    ]:
        if key in batch:
            batch[key] = batch[key].unsqueeze(0).float()
    if "mask" in batch:
        batch["mask"] = batch["mask"].unsqueeze(2)
    batch["person_valid"] = torch.ones((1, max_num_person))

    if cam_int is not None:
        batch["cam_int"] = cam_int.to(batch["img"])
    else:
        # Default camera intrinsics according image size
        batch["cam_int"] = torch.tensor(
            [
                [
                    [(height**2 + width**2) ** 0.5, 0, width / 2.0],
                    [0, (height**2 + width**2) ** 0.5, height / 2.0],
                    [0, 0, 1],
                ]
            ],
        ).to(batch["img"])

    batch["img_ori"] = [NoCollate(img)]
    return batch


def merge_batches(batches: list) -> tuple:
    """Merge per-image batches into one mega-batch along the person dimension.

    Each input batch has shape (1, N_i, ...) for tensor fields.
    Returns (merged_batch, person_counts) where person_counts[i] = N_i.
    Assumes all images share the same camera intrinsics.
    """
    person_counts = [b["img"].shape[1] for b in batches]
    merged = {}
    for key in [
        "img", "img_size", "ori_img_size", "bbox_center", "bbox_scale",
        "bbox", "affine_trans", "mask", "mask_score",
    ]:
        merged[key] = torch.cat([b[key] for b in batches], dim=1)
    merged["person_valid"] = torch.cat(
        [b["person_valid"] for b in batches], dim=1
    )
    # Same camera intrinsics assumed — take from first batch
    merged["cam_int"] = batches[0]["cam_int"]
    merged["img_ori"] = [b["img_ori"][0] for b in batches]
    return merged, person_counts
