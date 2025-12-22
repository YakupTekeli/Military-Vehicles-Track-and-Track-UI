import torch
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from .deep_sort_pytorch.deep_sort import DeepSort
from .deep_sort_pytorch.utils.parser import get_config


class MultiObjectTracker:
    def __init__(self, video, detected_video_path, detector):
        self.video = video
        self.video_writer = self.video.get_video_writer(detected_video_path)
        self.detected_video_path = detected_video_path

        self.detector = detector
        self.deepsort = self._initialize_deepsort()

    def __iter__(self):
        tracking = None

        for frame in tqdm(self.video, desc='Tracking', unit='frame', total=self.video.num_frames):
            bbox_xywh, bbox_conf, bbox_classes = self._detect_image_for_deepsort(frame)

            if bbox_conf is not None and len(bbox_conf):
                tracking = self.deepsort.update(bbox_xywh, bbox_conf, bbox_classes, frame)
            else:
                self.deepsort.increment_ages()

            # tracking can be None here, handled in main.py
            yield frame, tracking

    def _detect_image_for_deepsort(self, image):
        """
        Converts YOLOv5 output to DeepSORT format.

        Outputs:
        - bbox_xywh: Tensor [N, 4]   (xcenter, ycenter, width, height)  (float32)
        - bbox_conf: Tensor [N]      (confidence)                        (float32)
        - bbox_classes: Tensor [N]   (class id)                          (int64)
        """
        results = self.detector(image)
        bbox_df = results.pandas().xywh[0]  # DataFrame: xcenter, ycenter, width, height, confidence, class, ...

        # If no detection
        if bbox_df is None or len(bbox_df) == 0:
            return None, None, None

        # Safely convert numeric columns to float
        numeric_cols = ['xcenter', 'ycenter', 'width', 'height', 'confidence']
        for col in numeric_cols:
            if col in bbox_df.columns:
                bbox_df[col] = pd.to_numeric(bbox_df[col], errors='coerce')

        # Drop rows with NaN in critical columns
        bbox_df = bbox_df.dropna(subset=['xcenter', 'ycenter', 'width', 'height', 'confidence'])
        if len(bbox_df) == 0:
            return None, None, None

        # Tensors expected by DeepSORT
        bbox_xywh = torch.from_numpy(
            bbox_df[['xcenter', 'ycenter', 'width', 'height']].to_numpy(dtype=np.float32)
        )

        bbox_conf = torch.from_numpy(
            bbox_df['confidence'].to_numpy(dtype=np.float32)
        )

        # class is usually int, but explicitly cast to int64
        bbox_classes = torch.from_numpy(
            bbox_df['class'].to_numpy(dtype=np.int64)
        )

        return bbox_xywh, bbox_conf, bbox_classes

    @staticmethod
    def _initialize_deepsort():
        cfg = get_config()
        base_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(base_dir, 'deep_sort_pytorch', 'configs', 'deep_sort.yaml')
        cfg.merge_from_file(config_path)

        # REID_CKPT path resolves relative to Military_Vehicles_Tracking root
        # base_dir is .../src, so parent is .../Military_Vehicles_Tracking
        project_root = os.path.dirname(base_dir)
        ckpt_path = os.path.join(project_root, cfg.DEEPSORT.REID_CKPT)

        deepsort = DeepSort(
            ckpt_path,
            max_dist=cfg.DEEPSORT.MAX_DIST,
            min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
            nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP,
            max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
            max_age=cfg.DEEPSORT.MAX_AGE,
            n_init=cfg.DEEPSORT.N_INIT,
            nn_budget=cfg.DEEPSORT.NN_BUDGET,
            use_cuda=torch.cuda.is_available()
        )
        return deepsort
