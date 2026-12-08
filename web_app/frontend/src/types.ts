export type PageKey =
  | 'dashboard'
  | 'detection'
  | 'comparison'
  | 'evaluation'
  | 'training'
  | 'edge'
  | 'history'
  | 'settings';

export interface DeviceSnapshot {
  disk_free_gb: number;
  disk_total_gb: number;
  ram_total_gb: number | null;
  ram_available_gb: number | null;
  cuda_available: boolean;
  gpu_name: string | null;
  vram_total_gb: number | null;
}

export interface HealthResponse {
  status: string;
  app_version: string;
  models_available: number;
  device: DeviceSnapshot;
}

export interface ClassDistItem {
  class_id: number;
  class_name: string;
  train_objects: number;
  valid_objects: number;
  test_objects: number;
  total_objects: number;
  train_images: number;
  valid_images: number;
  test_images: number;
  total_images: number;
}

export interface DatasetInfo {
  dataset_path: string;
  total_images: number;
  total_classes: number;
  splits: Record<string, { images: number; total_boxes: number }>;
  classes: ClassDistItem[];
}

export interface AvailableModel {
  id: string;
  name: string;
  format: string;
  path: string;
  size_mb: number;
}

export interface DetectionBox {
  class_id: number;
  class_name: string;
  confidence: number;
  xyxy: number[];
}

export interface InferenceResult {
  id: number;
  timestamp: string;
  model_name: string;
  input_image_url: string;
  output_image_url: string;
  predicted_classes: string[];
  detections: DetectionBox[];
  num_objects: number;
  max_confidence: number;
  inference_time_ms: number;
}

export interface ExperimentItem {
  name: string;
  label: string;
  architecture: string;
  status: string;
  epochs: number;
  progress_epoch: number;
  batch: number;
  imgsz: number;
  lr0: number;
  checkpoint_path: string | null;
  latest_metrics: Record<string, number> | null;
}

export interface ComparisonRow {
  experiment: string;
  label: string;
  status: string;
  precision: number | null;
  recall: number | null;
  mAP50: number | null;
  mAP50_95: number | null;
  parameters: number | null;
  gflops: number | null;
  model_size_mb: number | null;
  latency_ms: number | null;
  fps: number | null;
}
