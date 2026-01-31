# Copyright (c) Meta Platforms, Inc. and affiliates.

import torch
import numpy as np
from PIL import Image


class HumanSegmentor:
    def __init__(self, name="sam2", device="cuda", **kwargs):
        self.device = device
        self.name = name

        if name == "sam2":
            print("########### Using human segmentor: SAM2...")
            self.sam = load_sam2(device, **kwargs)
            self.sam_func = run_sam2
            self.sam_batch_func = run_sam2_batch
        elif name == "sam3":
            print("########### Using human segmentor: SAM3...")
            self.sam = load_sam3(device, **kwargs)
            self.sam_func = run_sam3
            self.sam_batch_func = None
        else:
            raise NotImplementedError

    def run_sam(self, img, boxes, **kwargs):
        return self.sam_func(self.sam, img, boxes)

    def run_sam_batch(self, images, boxes_list, **kwargs):
        """Run SAM on multiple images with their respective boxes.

        Args:
            images: list of RGB numpy arrays
            boxes_list: list of (N_i, 4) numpy arrays, one per image

        Returns:
            list of (masks, scores) tuples, one per image.
            masks[i] is (N_i, H, W), scores[i] is (N_i,).
        """
        if self.sam_batch_func is not None:
            return self.sam_batch_func(self.sam, images, boxes_list)
        # Fallback: per-image sequential
        return [self.sam_func(self.sam, img, boxes)
                for img, boxes in zip(images, boxes_list)]
        

def load_sam2(device, path):
    checkpoint = f"{path}/checkpoints/sam2.1_hiera_large.pt"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"

    import sys
    sys.path.append(path)
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    predictor = SAM2ImagePredictor(build_sam2(model_cfg, checkpoint, device=device))
    predictor.model.eval()

    return predictor


def load_sam3(device, path):
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    
    model = build_sam3_image_model()
    predictor = Sam3Processor(model)
    return predictor


def run_sam2(sam_predictor, img, boxes):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        sam_predictor.set_image(img)
        all_masks, all_scores = [], []
        for i in range(boxes.shape[0]):
            # First prediction: bbox only
            masks, scores, logits = sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=boxes[[i]],
                multimask_output=True,
            )
            sorted_ind = np.argsort(scores)[::-1]
            masks = masks[sorted_ind]
            scores = scores[sorted_ind]
            logits = logits[sorted_ind]

            mask_1 = masks[0]
            score_1 = scores[0]
            all_masks.append(mask_1)
            all_scores.append(score_1)

            # cv2.imwrite(os.path.join(save_dir, f"{os.path.basename(image_path)[:-4]}_mask_{i}.jpg"), (mask_1 * 255).astype(np.uint8))
        all_masks = np.stack(all_masks)
        all_scores = np.stack(all_scores)

    return all_masks, all_scores


def run_sam2_batch(sam_predictor, images, boxes_list):
    """Batch SAM2 inference: encode all images at once, then predict per-image.

    Uses set_image_batch() for batched image encoding (the expensive part),
    then loops over images/boxes using _prep_prompts/_predict with img_idx
    to select the correct image's features.

    Args:
        sam_predictor: SAM2ImagePredictor instance
        images: list of RGB numpy arrays
        boxes_list: list of (N_i, 4) numpy arrays per image

    Returns:
        list of (masks, scores) tuples per image
    """
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Batch image encoding — single forward pass through the backbone
        sam_predictor.set_image_batch(images)

        results = []
        for img_idx, boxes in enumerate(boxes_list):
            all_masks, all_scores = [], []
            for i in range(boxes.shape[0]):
                # _prep_prompts and _predict accept img_idx to index into
                # the batch features stored by set_image_batch()
                mask_input, unnorm_coords, labels, unnorm_box = (
                    sam_predictor._prep_prompts(
                        point_coords=None,
                        point_labels=None,
                        box=boxes[[i]],
                        mask_logits=None,
                        normalize_coords=True,
                        img_idx=img_idx,
                    )
                )
                masks, scores, logits = sam_predictor._predict(
                    unnorm_coords,
                    labels,
                    unnorm_box,
                    mask_input,
                    multimask_output=True,
                    return_logits=False,
                    img_idx=img_idx,
                )
                masks_np = masks.squeeze(0).float().detach().cpu().numpy()
                scores_np = scores.squeeze(0).float().detach().cpu().numpy()

                sorted_ind = np.argsort(scores_np)[::-1]
                all_masks.append(masks_np[sorted_ind][0])
                all_scores.append(scores_np[sorted_ind][0])

            if all_masks:
                results.append((np.stack(all_masks), np.stack(all_scores)))
            else:
                results.append((np.empty((0,)), np.empty((0,))))

    return results


def run_sam3(sam_predictor, img, boxes):
    # switch bgr to rgb 
    img = img[:, :, ::-1].copy()
    img = Image.fromarray(img.astype('uint8'), 'RGB')
    inference_state = sam_predictor.set_image(img)
    # Prompt the model with text
    output = sam_predictor.set_text_prompt(state=inference_state, prompt="person")

    # Get the masks, bounding boxes, and scores
    masks, boxes, scores = output["masks"], output["boxes"], output["scores"]
    score_threshold = 0.5
    confident_idx = scores > score_threshold
    masks = masks[confident_idx].float().squeeze(1).cpu().numpy()
    scores = scores[confident_idx].cpu().numpy()

    return masks, scores