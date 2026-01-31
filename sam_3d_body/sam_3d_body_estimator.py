# Copyright (c) Meta Platforms, Inc. and affiliates.
from typing import Optional, Union

import cv2

import numpy as np
import torch

from sam_3d_body.data.transforms import (
    Compose,
    GetBBoxCenterScale,
    TopdownAffine,
    VisionTransformWrapper,
)

from sam_3d_body.data.utils.io import load_image
from sam_3d_body.data.utils.prepare_batch import merge_batches, prepare_batch
from sam_3d_body.utils import recursive_to
from torchvision.transforms import ToTensor


class SAM3DBodyEstimator:
    def __init__(
        self,
        sam_3d_body_model,
        model_cfg,
        human_detector=None,
        human_segmentor=None,
        fov_estimator=None,
    ):
        self.device = sam_3d_body_model.device
        self.model, self.cfg = sam_3d_body_model, model_cfg
        self.detector = human_detector
        self.sam = human_segmentor
        self.fov_estimator = fov_estimator
        self.thresh_wrist_angle = 1.4

        # For mesh visualization
        self.faces = self.model.head_pose.faces.cpu().numpy()

        if self.detector is None:
            print("No human detector is used...")
        if self.sam is None:
            print("Mask-condition inference is not supported...")
        if self.fov_estimator is None:
            print("No FOV estimator... Using the default FOV!")

        self.transform = Compose(
            [
                GetBBoxCenterScale(),
                TopdownAffine(input_size=self.cfg.MODEL.IMAGE_SIZE, use_udp=False),
                VisionTransformWrapper(ToTensor()),
            ]
        )
        self.transform_hand = Compose(
            [
                GetBBoxCenterScale(padding=0.9),
                TopdownAffine(input_size=self.cfg.MODEL.IMAGE_SIZE, use_udp=False),
                VisionTransformWrapper(ToTensor()),
            ]
        )

    @torch.no_grad()
    def process_one_image(
        self,
        img: Union[str, np.ndarray],
        bboxes: Optional[np.ndarray] = None,
        masks: Optional[np.ndarray] = None,
        cam_int: Optional[np.ndarray] = None,
        det_cat_id: int = 0,
        bbox_thr: float = 0.5,
        nms_thr: float = 0.3,
        use_mask: bool = False,
        inference_type: str = "full",
    ):
        """
        Perform model prediction in top-down format: assuming input is a full image.

        Args:
            img: Input image (path or numpy array)
            bboxes: Optional pre-computed bounding boxes
            masks: Optional pre-computed masks (numpy array). If provided, SAM2 will be skipped.
            det_cat_id: Detection category ID
            bbox_thr: Bounding box threshold
            nms_thr: NMS threshold
            inference_type:
                - full: full-body inference with both body and hand decoders
                - body: inference with body decoder only (still full-body output)
                - hand: inference with hand decoder only (only hand output)
        """

        # clear all cached results
        self.batch = None
        self.image_embeddings = None
        self.output = None
        self.prev_prompt = []
        torch.cuda.empty_cache()

        if type(img) == str:
            img = load_image(img, backend="cv2", image_format="bgr")
            image_format = "bgr"
        else:
            print("####### Please make sure the input image is in RGB format")
            image_format = "rgb"
        height, width = img.shape[:2]

        if bboxes is not None:
            boxes = bboxes.reshape(-1, 4)
            self.is_crop = True
        elif self.detector is not None:
            if image_format == "rgb":
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                image_format = "bgr"
            print("Running object detector...")
            boxes = self.detector.run_human_detection(
                img,
                det_cat_id=det_cat_id,
                bbox_thr=bbox_thr,
                nms_thr=nms_thr,
                default_to_full_image=False,
            )
            print("Found boxes:", boxes)
            self.is_crop = True
        else:
            boxes = np.array([0, 0, width, height]).reshape(1, 4)
            self.is_crop = False

        # If there are no detected humans, don't run prediction
        if len(boxes) == 0:
            return []

        # The following models expect RGB images instead of BGR
        if image_format == "bgr":
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Handle masks - either provided externally or generated via SAM2
        masks_score = None
        if masks is not None:
            # Use provided masks - ensure they match the number of detected boxes
            print(f"Using provided masks: {masks.shape}")
            assert (
                bboxes is not None
            ), "Mask-conditioned inference requires bboxes input!"
            masks = masks.reshape(-1, height, width, 1).astype(np.uint8)
            masks_score = np.ones(
                len(masks), dtype=np.float32
            )  # Set high confidence for provided masks
            use_mask = True
        elif use_mask and self.sam is not None:
            print("Running SAM to get mask from bbox...")
            # Generate masks using SAM2
            masks, masks_score = self.sam.run_sam(img, boxes)
        else:
            masks, masks_score = None, None

        #################### Construct batch data samples ####################
        batch = prepare_batch(img, self.transform, boxes, masks, masks_score)

        #################### Run model inference on an image ####################
        batch = recursive_to(batch, "cuda")
        self.model._initialize_batch(batch)

        # Handle camera intrinsics
        # - either provided externally or generated via default FOV estimator
        if cam_int is not None:
            print("Using provided camera intrinsics...")
            cam_int = cam_int.to(batch["img"])
            batch["cam_int"] = cam_int.clone()
        elif self.fov_estimator is not None:
            print("Running FOV estimator ...")
            input_image = batch["img_ori"][0].data
            cam_int = self.fov_estimator.get_cam_intrinsics(input_image).to(
                batch["img"]
            )
            batch["cam_int"] = cam_int.clone()
        else:
            cam_int = batch["cam_int"].clone()

        outputs = self.model.run_inference(
            img,
            batch,
            inference_type=inference_type,
            transform_hand=self.transform_hand,
            thresh_wrist_angle=self.thresh_wrist_angle,
        )
        if inference_type == "full":
            pose_output, batch_lhand, batch_rhand, _, _ = outputs
        else:
            pose_output = outputs

        out = pose_output["mhr"]
        out = recursive_to(out, "cpu")
        out = recursive_to(out, "numpy")
        all_out = []
        for idx in range(batch["img"].shape[1]):
            all_out.append(
                {
                    "bbox": batch["bbox"][0, idx].cpu().numpy(),
                    "focal_length": out["focal_length"][idx],
                    "pred_keypoints_3d": out["pred_keypoints_3d"][idx],
                    "pred_keypoints_2d": out["pred_keypoints_2d"][idx],
                    "pred_vertices": out["pred_vertices"][idx],
                    "pred_cam_t": out["pred_cam_t"][idx],
                    "pred_pose_raw": out["pred_pose_raw"][idx],
                    "global_rot": out["global_rot"][idx],
                    "body_pose_params": out["body_pose"][idx],
                    "hand_pose_params": out["hand"][idx],
                    "scale_params": out["scale"][idx],
                    "shape_params": out["shape"][idx],
                    "expr_params": out["face"][idx],
                    "mask": masks[idx] if masks is not None else None,
                    "pred_joint_coords": out["pred_joint_coords"][idx],
                    "pred_global_rots": out["joint_global_rots"][idx],
                    "mhr_model_params": out["mhr_model_params"][idx],
                }
            )

            if inference_type == "full":
                all_out[-1]["lhand_bbox"] = np.array(
                    [
                        (
                            batch_lhand["bbox_center"].flatten(0, 1)[idx][0]
                            - batch_lhand["bbox_scale"].flatten(0, 1)[idx][0] / 2
                        ).item(),
                        (
                            batch_lhand["bbox_center"].flatten(0, 1)[idx][1]
                            - batch_lhand["bbox_scale"].flatten(0, 1)[idx][1] / 2
                        ).item(),
                        (
                            batch_lhand["bbox_center"].flatten(0, 1)[idx][0]
                            + batch_lhand["bbox_scale"].flatten(0, 1)[idx][0] / 2
                        ).item(),
                        (
                            batch_lhand["bbox_center"].flatten(0, 1)[idx][1]
                            + batch_lhand["bbox_scale"].flatten(0, 1)[idx][1] / 2
                        ).item(),
                    ]
                )
                all_out[-1]["rhand_bbox"] = np.array(
                    [
                        (
                            batch_rhand["bbox_center"].flatten(0, 1)[idx][0]
                            - batch_rhand["bbox_scale"].flatten(0, 1)[idx][0] / 2
                        ).item(),
                        (
                            batch_rhand["bbox_center"].flatten(0, 1)[idx][1]
                            - batch_rhand["bbox_scale"].flatten(0, 1)[idx][1] / 2
                        ).item(),
                        (
                            batch_rhand["bbox_center"].flatten(0, 1)[idx][0]
                            + batch_rhand["bbox_scale"].flatten(0, 1)[idx][0] / 2
                        ).item(),
                        (
                            batch_rhand["bbox_center"].flatten(0, 1)[idx][1]
                            + batch_rhand["bbox_scale"].flatten(0, 1)[idx][1] / 2
                        ).item(),
                    ]
                )

        return all_out

    @torch.no_grad()
    def process_batch(
        self,
        images: list,
        bboxes_list: list = None,
        masks_list: list = None,
        cam_int: Optional[np.ndarray] = None,
        det_cat_id: int = 0,
        bbox_thr: float = 0.5,
        nms_thr: float = 0.3,
        use_mask: bool = False,
        inference_type: str = "body",
    ) -> list:
        """
        Process multiple images in a single batched forward pass.

        Batches detection, SAM segmentation, and SAM-3D-Body inference
        across all images. Pools all detected person crops into one
        mega-batch, runs backbone + decoders once, then splits results
        back per-image.

        Assumes all images share the same camera intrinsics.

        Args:
            images: list of RGB numpy arrays
            bboxes_list: optional list of pre-computed bboxes per image
            masks_list: optional list of pre-computed masks per image
            cam_int: optional camera intrinsics (shared across all images)
            inference_type: only "body" is supported for batched inference

        Returns:
            list of list of dicts — outer list per image, inner list per person
        """
        if inference_type not in ("body", "full"):
            raise ValueError(
                f"process_batch only supports inference_type='body' or 'full', "
                f"got '{inference_type}'"
            )

        # Clear cached state
        self.batch = None
        self.image_embeddings = None
        self.output = None
        self.prev_prompt = []
        torch.cuda.empty_cache()

        n_images = len(images)
        if bboxes_list is None:
            bboxes_list = [None] * n_images
        if masks_list is None:
            masks_list = [None] * n_images

        # ---- Step 1: Batched person detection ----
        # Partition images into those with provided bboxes vs needing detection
        boxes_list = [None] * n_images
        needs_detection = []
        needs_detection_indices = []

        for i, img in enumerate(images):
            if bboxes_list[i] is not None:
                boxes_list[i] = bboxes_list[i].reshape(-1, 4)
            elif self.detector is not None:
                needs_detection.append(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                needs_detection_indices.append(i)
            else:
                h, w = img.shape[:2]
                boxes_list[i] = np.array([0, 0, w, h]).reshape(1, 4)

        if needs_detection:
            detected = self.detector.run_human_detection_batch(
                needs_detection,
                det_cat_id=det_cat_id,
                bbox_thr=bbox_thr,
                nms_thr=nms_thr,
                default_to_full_image=False,
            )
            for idx, det_boxes in zip(needs_detection_indices, detected):
                boxes_list[idx] = det_boxes

        # ---- Step 2: Batched SAM segmentation ----
        per_image_masks = [None] * n_images
        per_image_masks_score = [None] * n_images
        empty_image_indices = set()

        for i in range(n_images):
            if len(boxes_list[i]) == 0:
                empty_image_indices.add(i)
                continue
            if masks_list[i] is not None:
                h, w = images[i].shape[:2]
                per_image_masks[i] = masks_list[i].reshape(-1, h, w, 1).astype(
                    np.uint8
                )
                per_image_masks_score[i] = np.ones(
                    len(per_image_masks[i]), dtype=np.float32
                )

        if use_mask and self.sam is not None:
            # Collect images that need SAM (have boxes but no provided masks)
            sam_images = []
            sam_boxes = []
            sam_indices = []
            for i in range(n_images):
                if i in empty_image_indices:
                    continue
                if per_image_masks[i] is not None:
                    continue  # already have masks
                sam_images.append(images[i])
                sam_boxes.append(boxes_list[i])
                sam_indices.append(i)

            if sam_images:
                sam_results = self.sam.run_sam_batch(sam_images, sam_boxes)
                for idx, (masks_i, scores_i) in zip(sam_indices, sam_results):
                    per_image_masks[idx] = masks_i
                    per_image_masks_score[idx] = scores_i

        # ---- Step 3: Estimate shared camera intrinsics ----
        # All frames in a batch share the same camera, so estimate once.
        shared_cam_int = None
        if cam_int is not None:
            shared_cam_int = cam_int
        elif self.fov_estimator is not None:
            # Use first non-empty image for FOV estimation
            for i in range(n_images):
                if i not in empty_image_indices:
                    shared_cam_int = self.fov_estimator.get_cam_intrinsics(
                        images[i]
                    )
                    break

        # ---- Step 4: Prepare per-image batches and merge ----
        per_image_batches = []
        batch_to_image = []

        for i in range(n_images):
            if i in empty_image_indices:
                continue
            batch = prepare_batch(
                images[i],
                self.transform,
                boxes_list[i],
                per_image_masks[i],
                per_image_masks_score[i],
                cam_int=shared_cam_int,
            )
            per_image_batches.append(batch)
            batch_to_image.append(i)

        if not per_image_batches:
            return [[] for _ in images]

        if len(per_image_batches) == 1:
            merged_batch = per_image_batches[0]
            person_counts = [merged_batch["img"].shape[1]]
        else:
            merged_batch, person_counts = merge_batches(per_image_batches)

        # ---- Step 5: Move to GPU and initialize ----
        merged_batch = recursive_to(merged_batch, "cuda")
        self.model._initialize_batch(merged_batch)

        # ---- Step 6: Run batched SAM-3D-Body inference ----
        pose_output = self.model.run_inference_batch(
            merged_batch, inference_type="body",
        )

        out = pose_output["mhr"]
        out = recursive_to(out, "cpu")
        out = recursive_to(out, "numpy")

        # ---- Step 6b: Compute hand bounding boxes from body output ----
        if inference_type == "full":
            left_xyxy, right_xyxy = self.model._get_hand_box(
                pose_output, merged_batch
            )
            hand_padding = 0.9  # matches transform_hand's GetBBoxCenterScale(padding=0.9)
            left_center = (left_xyxy[:, :2] + left_xyxy[:, 2:]) * 0.5
            left_scale = (left_xyxy[:, 2:] - left_xyxy[:, :2]) * hand_padding
            left_hand_bboxes = np.concatenate(
                [left_center - left_scale / 2, left_center + left_scale / 2], axis=1
            )
            right_center = (right_xyxy[:, :2] + right_xyxy[:, 2:]) * 0.5
            right_scale = (right_xyxy[:, 2:] - right_xyxy[:, :2]) * hand_padding
            right_hand_bboxes = np.concatenate(
                [right_center - right_scale / 2, right_center + right_scale / 2],
                axis=1,
            )

        # ---- Step 7: Split results back per-image ----
        all_results = [[] for _ in images]
        person_offset = 0

        for batch_idx, image_idx in enumerate(batch_to_image):
            n_persons = person_counts[batch_idx]
            masks_i = per_image_masks[image_idx]
            image_results = []

            for j in range(n_persons):
                idx = person_offset + j
                image_results.append(
                    {
                        "bbox": merged_batch["bbox"][0, idx].cpu().numpy(),
                        "focal_length": out["focal_length"][idx],
                        "pred_keypoints_3d": out["pred_keypoints_3d"][idx],
                        "pred_keypoints_2d": out["pred_keypoints_2d"][idx],
                        "pred_vertices": out["pred_vertices"][idx],
                        "pred_cam_t": out["pred_cam_t"][idx],
                        "pred_pose_raw": out["pred_pose_raw"][idx],
                        "global_rot": out["global_rot"][idx],
                        "body_pose_params": out["body_pose"][idx],
                        "hand_pose_params": out["hand"][idx],
                        "scale_params": out["scale"][idx],
                        "shape_params": out["shape"][idx],
                        "expr_params": out["face"][idx],
                        "mask": masks_i[j] if masks_i is not None else None,
                        "pred_joint_coords": out["pred_joint_coords"][idx],
                        "pred_global_rots": out["joint_global_rots"][idx],
                        "mhr_model_params": out["mhr_model_params"][idx],
                    }
                )
                if inference_type == "full":
                    image_results[-1]["lhand_bbox"] = left_hand_bboxes[idx]
                    image_results[-1]["rhand_bbox"] = right_hand_bboxes[idx]

            all_results[image_idx] = image_results
            person_offset += n_persons

        return all_results
