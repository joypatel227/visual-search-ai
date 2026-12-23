/** Strict TypeScript contracts derived directly from docs/openapi.json (91 paths / 98 ops). */

export interface SuccessEnvelope<T> {
  success: true;
  request_id: string;
  timestamp: string;
  data: T;
}

export interface ErrorDetail {
  code: string;
  message: string;
  details?: unknown;
}

export interface ErrorEnvelope {
  success: false;
  request_id: string;
  timestamp: string;
  error: ErrorDetail;
}

export type MediaType = "image" | "video";
export type DatasetSplitType = "train" | "validation" | "test" | "unspecified";
export type ProcessingStatusType = "pending" | "processing" | "ready" | "failed";

export interface MediaAssetOut {
  id: string;
  original_filename: string;
  stored_filename: string;
  relative_storage_path: string;
  thumbnail_path: string | null;
  media_type: MediaType;
  mime_type: string;
  file_extension: string;
  file_size_bytes: number;
  sha256_hash: string;
  width: number;
  height: number;
  duration_ms: number | null;
  source_type: string;
  source_reference: string | null;
  processing_status: ProcessingStatusType;
  processing_error: string | null;
  created_at: string;
  updated_at: string;
  processed_at: string | null;
  content_url: string;
  thumbnail_url: string | null;
}

export interface MediaCaptionOut {
  id: string;
  caption: string;
  language: string;
  source: string;
  dataset_asset_id: string | null;
  created_at: string;
}

export interface MediaAssetDetailOut extends MediaAssetOut {
  captions: MediaCaptionOut[];
  dataset_ids: string[];
  processing_details?: Record<string, unknown> | null;
}

export interface PaginatedMediaData {
  items: MediaAssetOut[];
  total: number;
  limit: number;
  offset: number;
  has_more: boolean;
}

export interface MediaUploadData {
  asset: MediaAssetOut;
  is_duplicate: boolean;
  membership_created: boolean;
  captions_added: number;
}

export interface BatchMediaUploadItemOut {
  filename: string;
  status: string;
  asset: MediaAssetOut | null;
  error: string | null;
}

export interface BatchMediaUploadData {
  total_files: number;
  created_count: number;
  duplicate_count: number;
  failed_count: number;
  items: BatchMediaUploadItemOut[];
}

export interface DeleteMediaData {
  media_id: string;
  deleted_completely: boolean;
  detached_dataset_id: string | null;
}

export interface MediaAssetProcessingStatusOut {
  media_id: string;
  media_type: MediaType;
  file_processing_status: string;
  embedding_ready: boolean;
  embedding_count: number;
  detection_ready: boolean;
  region_count: number;
  video_processed: boolean;
  video_frame_count: number;
  video_segment_count: number;
  lexical_indexed: boolean;
  indexed_domains: string[];
  stale_index_count: number;
}

export interface MediaProcessRequest {
  generate_embedding?: boolean;
  detect_objects?: boolean;
  generate_region_embeddings?: boolean;
  sample_video_frames?: boolean;
  generate_video_embeddings?: boolean;
  sync_indexes?: boolean;
  create_missing_indexes?: boolean;
  force?: boolean;
  run_in_background?: boolean;
  model_id?: string | null;
}

export interface MediaProcessResponseData {
  media_id: string;
  execution_mode: "sync" | "async_job";
  job_id: string;
  status: string;
  stage_outcomes: Record<string, unknown> | null;
}

export interface RegionEmbeddingSummaryOut {
  id: string;
  region_id: string;
  model_id: string;
  model_identifier: string | null;
  model_revision: string | null;
  embedding_dimension: number;
  dtype: string;
  normalized: boolean;
  relative_embedding_path: string;
  source_sha256_hash: string;
  embedding_checksum: string;
  preprocessing_fingerprint: string;
  crop_padding_ratio: number;
  processing_status: string;
  processing_error: string | null;
  inference_device: string;
  inference_precision: string;
  created_at: string;
  updated_at: string;
  generated_at: string | null;
  vector: number[] | null;
}

export interface MediaRegionOut {
  id: string;
  parent_media_asset_id: string;
  detection_run_id: string;
  region_type: string;
  class_id: number;
  class_label: string;
  confidence: number | null;
  bbox_xyxy: [number, number, number, number];
  normalized_bbox_xyxy: [number, number, number, number];
  area_pixels: number;
  source_width: number;
  source_height: number;
  region_fingerprint: string;
  created_at: string;
  embeddings: RegionEmbeddingSummaryOut[];
}

export interface MediaRegionsListData {
  media_asset_id: string;
  total: number;
  items: MediaRegionOut[];
}

export interface DetectMediaData {
  run_id: string;
  media_asset_id: string;
  detector_model_id: string;
  detector_identifier: string;
  detector_revision: string;
  processing_status: string;
  detection_count: number;
  reused: boolean;
  duration_ms: number;
  regions: MediaRegionOut[];
}

export interface VideoMetadataOut {
  id: string;
  media_asset_id: string;
  duration_ms: number;
  width: number;
  height: number;
  video_codec: string;
  container_format: string;
  average_frame_rate: string | number | null;
  nominal_frame_rate: string | number | null;
  time_base: string | null;
  start_time_ms: number | null;
  has_audio: boolean;
  rotation: number;
  is_variable_frame_rate: boolean;
  created_at: string;
  updated_at: string;
}

export interface VideoProcessingRunOut {
  id: string;
  media_asset_id: string;
  source_checksum: string;
  sampling_strategy: string;
  sampling_config_fingerprint: string;
  sampling_interval_ms: number;
  maximum_frames: number;
  scene_threshold: number | null;
  segment_window_ms: number;
  segment_stride_ms: number;
  processing_status: string;
  total_frames: number;
  processed_frames: number;
  failed_frames: number;
  error_summary: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface VideoMetadataEnvelope {
  asset: MediaAssetOut;
  video_metadata: VideoMetadataOut;
  latest_run: VideoProcessingRunOut | null;
}

export interface VideoFrameOut {
  id: string;
  media_asset_id: string;
  processing_run_id: string;
  frame_number: number;
  timestamp_ms: number;
  timestamp_seconds: number;
  width: number;
  height: number;
  thumbnail_relative_path: string | null;
  thumbnail_url: string | null;
  playback_url_with_timestamp: string;
  frame_fingerprint: string;
  embedding_ready: boolean;
  embedding_id: string | null;
  created_at: string;
}

export interface VideoSegmentOut {
  id: string;
  media_asset_id: string;
  processing_run_id: string;
  segment_index: number;
  start_timestamp_ms: number;
  end_timestamp_ms: number;
  duration_ms: number;
  segment_strategy: string;
  frame_count: number;
  segment_fingerprint: string;
  playback_url_with_range: string;
  embedding_ready: boolean;
  embedding_id: string | null;
  created_at: string;
}

export interface VideoFramesListData {
  media_asset_id: string;
  items: VideoFrameOut[];
  total: number;
}

export interface VideoSegmentsListData {
  media_asset_id: string;
  items: VideoSegmentOut[];
  total: number;
}

export interface VideoProcessResponseData {
  run: VideoProcessingRunOut;
  reused: boolean;
  frames_extracted: number;
  segments_created: number;
  frame_embeddings_generated: number;
  frame_embeddings_reused: number;
  segment_embeddings_generated: number;
  segment_embeddings_reused: number;
  elapsed_ms: number;
}

export type SearchModeLiteral =
  | "semantic"
  | "lexical"
  | "hybrid"
  | "object"
  | "compositional"
  | "spatial"
  | "video"
  | "auto";

export type SearchTargetLiteral =
  | "image"
  | "region"
  | "video"
  | "video_frame"
  | "video_segment"
  | "all";

export type SpatialRelationshipLiteral =
  | "left_of"
  | "right_of"
  | "above"
  | "below"
  | "near"
  | "overlapping"
  | "inside";

export interface SpatialConstraintIn {
  subject: string;
  relationship: SpatialRelationshipLiteral;
  object: string;
  subject_class_label?: string | null;
  object_class_label?: string | null;
  require_exact_class_match?: boolean;
  min_role_similarity?: number | null;
}

export interface UnifiedSearchFiltersIn {
  dataset_id?: string | null;
  split?: DatasetSplitType | null;
  media_type?: MediaType | null;
  image_format?: string | null;
  source_type?: string | null;
  min_width?: number | null;
  max_width?: number | null;
  min_height?: number | null;
  max_height?: number | null;
  class_label?: string | null;
  min_confidence?: number | null;
  min_area_pixels?: number | null;
  video_codec?: string | null;
  container_format?: string | null;
  has_audio?: boolean | null;
  min_duration_ms?: number | null;
  max_duration_ms?: number | null;
  min_timestamp_ms?: number | null;
  max_timestamp_ms?: number | null;
  created_after?: string | null;
  created_before?: string | null;
}

export interface UnifiedSearchRequest {
  mode?: SearchModeLiteral;
  target?: SearchTargetLiteral;
  query?: string | null;
  reference_media_id?: string | null;
  reference_region_id?: string | null;
  reference_frame_id?: string | null;
  source_description?: string | null;
  positive_concepts?: string[];
  negative_concepts?: string[];
  exclude_class_labels?: string[];
  spatial_constraints?: SpatialConstraintIn[];
  require_spatial_satisfaction?: boolean;
  group_by_parent_image?: boolean;
  image_weight?: number | null;
  text_weight?: number | null;
  negative_weight?: number | null;
  composition_strategy?: "weighted_embedding" | "score_fusion" | "text_difference";
  video_score_aggregation?: "max_frame" | "top_k_mean" | "mean_frame" | "segment" | "combined" | null;
  dataset_id?: string | null;
  model_id?: string | null;
  index_id?: string | null;
  region_index_id?: string | null;
  video_frame_index_id?: string | null;
  video_segment_index_id?: string | null;
  top_k?: number | null;
  min_score?: number | null;
  profile?: string | null;
  fusion_method?: "rrf" | "weighted_rrf" | "weighted_score" | null;
  score_normalization?: "minmax" | "zscore" | "rank" | "none" | null;
  enable_reranking?: boolean | null;
  enable_diversity?: boolean | null;
  mmr_lambda?: number | null;
  enable_no_match_threshold?: boolean;
  exclude_reference?: boolean;
  truncate?: boolean;
  allow_stale?: boolean;
  explain?: boolean;
  filters?: UnifiedSearchFiltersIn | null;
}

export interface UnifiedResultBaseOut {
  result_id: string;
  parent_media_id: string;
  rank: number;
  display_title: string;
  media_type: MediaType;
  thumbnail_url: string | null;
  content_url: string;
  playback_url: string | null;
  retrieval_strategy: string;
  model_id: string | null;
  model_identifier: string | null;
  model_revision: string | null;
  index_id: string | null;
  index_name: string | null;
  index_generation: string | null;
  ranking_score: number;
  score_type: string;
  component_scores: Record<string, number | null>;
  explanation: Record<string, unknown> | null;
  metadata: Record<string, unknown>;
}

export interface UnifiedImageResultOut extends UnifiedResultBaseOut {
  result_type: "image";
}

export interface UnifiedObjectResultOut extends UnifiedResultBaseOut {
  result_type: "region";
  region_id: string;
  object_class: string;
  detection_confidence: number | null;
  bbox_xyxy: [number, number, number, number];
  normalized_bbox_xyxy: [number, number, number, number];
  source_width: number;
  source_height: number;
}

export interface UnifiedVideoResultOut extends UnifiedResultBaseOut {
  result_type: "video" | "video_frame" | "video_segment";
  video_id: string;
  frame_id: string | null;
  segment_id: string | null;
  start_timestamp_ms: number | null;
  end_timestamp_ms: number | null;
  representative_timestamp_ms: number | null;
  frame_thumbnail_url: string | null;
  estimated_temporal_boundaries: boolean;
}

export type UnifiedSearchResultOut =
  | UnifiedImageResultOut
  | UnifiedObjectResultOut
  | UnifiedVideoResultOut;

export interface UnifiedSearchResponseData {
  requested_mode: string;
  resolved_mode: string;
  requested_target: string;
  resolved_target: string;
  applied_strategy: string;
  profile_applied: string | null;
  fallback_reasons: string[];
  query_interpretation: Record<string, unknown>;
  candidate_counts: Record<string, unknown>;
  result_count: number;
  execution_timing_ms: Record<string, number>;
  warnings: string[];
  applied_filters: Record<string, unknown>;
  score_semantics: string;
  results: UnifiedSearchResultOut[];
}

export interface ReadyIndexSummary {
  id: string;
  index_name: string;
  index_domain: string;
  vector_count: number;
  active_generation: string | null;
  model_id?: string | null;
}

export interface SearchCapabilitiesData {
  supported_modes: SearchModeLiteral[];
  supported_targets: SearchTargetLiteral[];
  valid_mode_target_matrix: Record<string, string[]>;
  vector_backend_active: string;
  faiss_available: boolean;
  lexical_backend_active: string;
  indexed_vectors_by_domain: Record<string, number>;
  ready_indexes_by_domain: Record<string, ReadyIndexSummary[]>;
  default_model_identifier: string;
  default_model_revision: string;
  active_model_source: string;
  limitations: string[];
}

export interface UnifiedProfileItemOut {
  name: string;
  description: string;
  status: "validated_default" | "experimental" | "baseline_heuristic";
  recommended_modes: string[];
  enabled_channels: string[];
  fusion_method: string;
  channel_weights: Record<string, number>;
  enable_rerank: boolean;
  rerank_weights: Record<string, number>;
  enable_diversity: boolean;
  mmr_lambda: number;
  notes: string[];
  limitations: string[];
}

export interface UnifiedProfilesData {
  validated_default_profile: string;
  profiles: UnifiedProfileItemOut[];
}

export interface DatasetOut {
  id: string;
  name: string;
  description: string | null;
  source: string;
  source_version: string | null;
  license_information: string | null;
  dataset_type: string;
  asset_count: number;
  created_at: string;
  updated_at: string;
}

export interface PaginatedDatasetsData {
  items: DatasetOut[];
  total: number;
  limit: number;
  offset: number;
}

export interface DatasetStatisticsOut {
  total_media_assets: number;
  total_dataset_memberships: number;
  unique_images: number;
  duplicate_files_reused: number;
  processing_status_counts: Record<string, number>;
  format_distribution: Record<string, number>;
  dimension_distribution: Record<string, unknown>;
  total_storage_bytes: number;
  caption_count: number;
  split_counts: Record<string, number>;
  cross_split_duplicate_count: number;
  cross_split_duplicates: Array<Record<string, unknown>>;
}

export interface DatasetDetailData {
  dataset: DatasetOut;
  statistics: DatasetStatisticsOut;
}

export interface DatasetAssetItemOut {
  dataset_asset_id: string;
  split: DatasetSplitType;
  external_sample_id: string | null;
  created_at: string;
  media: MediaAssetOut;
  captions: MediaCaptionOut[];
}

export interface PaginatedDatasetAssetsData {
  dataset_id: string;
  items: DatasetAssetItemOut[];
  total: number;
  limit: number;
  offset: number;
}

export interface DeleteDatasetData {
  dataset_id: string;
  deleted: boolean;
  detached_memberships_count: number;
  preserved_media_count: number;
}

export type JobStatusType =
  | "pending"
  | "queued"
  | "running"
  | "cancel_requested"
  | "cancelled"
  | "completed"
  | "completed_with_errors"
  | "failed"
  | "interrupted";

export interface ProcessingJobOut {
  id: string;
  job_type: string;
  status: JobStatusType;
  media_asset_id: string | null;
  dataset_id: string | null;
  parent_job_id: string | null;
  current_stage: string | null;
  progress_percent: number;
  total_items: number;
  processed_items: number;
  successful_items: number;
  failed_items: number;
  skipped_items: number;
  error_summary: string | null;
  result_summary: Record<string, unknown> | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  cancel_requested_at: string | null;
  interrupted_at: string | null;
  updated_at: string | null;
}

export interface PaginatedJobsData {
  items: ProcessingJobOut[];
  total: number;
  limit: number;
  offset: number;
  worker_max_concurrency: number;
  active_job_count: number;
}

export type IndexDomainType = "image" | "region" | "video_frame" | "video_segment";

export interface VectorIndexOut {
  id: string;
  model_id: string;
  model_identifier: string | null;
  model_revision: string | null;
  index_name: string;
  index_domain: IndexDomainType;
  scope_type: "global" | "dataset";
  dataset_id: string | null;
  backend_type: string;
  index_type: string;
  similarity_metric: string;
  embedding_dimension: number;
  index_version: number;
  active_generation: string | null;
  vector_count: number;
  relative_index_path: string | null;
  index_checksum: string | null;
  manifest_checksum: string | null;
  status: string;
  created_at: string;
  updated_at: string;
  last_built_at: string | null;
  last_verified_at: string | null;
  error_summary: string | null;
}

export interface VectorIndexListData {
  items: VectorIndexOut[];
  total: number;
}

export interface VectorIndexOperationData {
  index: VectorIndexOut;
  job_id: string | null;
  job_status: string | null;
  added_count: number;
  updated_count: number;
  removed_count: number;
  skipped_invalid_count: number;
  errors: string[];
  estimated_memory_bytes: number;
  artifact_size_bytes: number;
  integrity_ok: boolean | null;
}

export interface LexicalStatusOut {
  backend_type: string;
  fts5_compiled: boolean;
  status: string;
  tokenizer_name: string;
  total_documents: number;
  ready_media_count: number;
  fts_row_count: number;
  field_weights: Record<string, number>;
  index_checksum: string | null;
  last_rebuilt_at: string | null;
  last_verified_at: string | null;
  error_summary: string | null;
}

export interface LexicalRebuildData {
  backend_type: string;
  status: string;
  total_documents: number;
  added_count: number;
  updated_count: number;
  skipped_unchanged: number;
  removed_count: number;
  index_checksum: string | null;
  elapsed_ms: number;
}

export interface LexicalVerifyData {
  integrity_ok: boolean;
  backend_type: string;
  status: string;
  total_documents: number;
  fts_row_count: number;
  missing_ready_media_count: number;
  orphaned_document_count: number;
  issues: string[];
}

export interface ModelSummaryOut {
  id: string;
  registered: boolean;
  provider: string;
  model_identifier: string;
  model_revision: string;
  architecture: string;
  embedding_dimension: number;
  relative_artifact_ref: string | null;
  artifacts_available: boolean;
  weight_format: string | null;
  artifact_bytes: number;
  preprocessing_fingerprint: string | null;
  tokenizer_fingerprint: string | null;
  license: string | null;
  limitations: string | null;
  created_at: string | null;
}

export interface DetectorSummaryOut {
  id: string;
  registered: boolean;
  provider: string;
  model_identifier: string;
  model_revision: string;
  architecture: string;
  num_classes: number;
  relative_artifact_ref: string | null;
  weights_sha256: string | null;
  artifacts_available: boolean;
  weight_format: string | null;
  artifact_bytes: number;
  preprocessing_fingerprint: string | null;
  requires_nms: boolean;
  closed_vocabulary: boolean;
  license: string | null;
  limitations: string | null;
  created_at: string | null;
}

export interface SystemInfoData {
  application: {
    name: string;
    version: string;
    environment: string;
    offline_mode: boolean;
  };
  server: {
    host: string;
    port: number;
    local_bind_only: boolean;
  };
  execution: {
    device_preference: string;
    selected_device: string;
    random_seed: number;
    pytorch_installed: boolean;
    pytorch_version: string | null;
    cuda_toolkit_available: boolean;
    execution_notes: string[];
  };
  hardware: {
    os_name: string;
    os_release: string;
    architecture: string;
    cpu_model: string | null;
    cpu_physical_cores: number | null;
    cpu_logical_cores: number | null;
    memory_total_gb: number | null;
    memory_available_gb: number | null;
    memory_used_percent: number | null;
    gpu_available: boolean;
    gpus: Array<{
      index: number;
      name: string;
      memory_total_mb: number | null;
      memory_free_mb: number | null;
      driver_version: string | null;
    }>;
    mps_available: boolean;
  };
  storage: {
    initialized: boolean;
    database_connected: boolean;
    foreign_keys_enabled: boolean;
  };
  worker?: {
    max_workers: number;
    max_queue_size: number;
    shutting_down: boolean;
  };
}

export interface DashboardSummaryData {
  media: {
    total_images: number;
    total_videos: number;
    total_media_assets: number;
    ready_media: number;
    failed_media: number;
    total_datasets: number;
    total_detected_regions: number;
    total_video_frames: number;
    total_video_segments: number;
  };
  embeddings_by_domain: Record<string, number>;
  indexed_vectors_by_domain: Record<string, number>;
  indexes: {
    total_indexes: number;
    ready_indexes: number;
    stale_indexes: number;
    unbuilt_indexes: number;
    failed_or_corrupted_indexes: number;
    vector_backend_active: string;
    faiss_available: boolean;
    lexical_backend: string;
    lexical_documents: number;
  };
  jobs: {
    total_jobs: number;
    active_jobs: number;
    queued_jobs: number;
    running_jobs: number;
    completed_jobs: number;
    failed_jobs: number;
    interrupted_jobs: number;
    cancelled_jobs: number;
    counts_by_status: Record<string, number>;
  };
  models: {
    registered_embedding_models: number;
    registered_detector_models: number;
    approved_models_count: number;
    adapted_versions_count: number;
    default_model: {
      source: string;
      adapted_version_id: string | null;
      ml_model_id: string;
      model_identifier: string;
      model_revision: string;
    };
    default_model_artifacts_available: boolean;
    default_detector_identifier: string;
    default_detector_artifacts_available: boolean;
    clip_loaded_in_memory: boolean;
    detector_loaded_in_memory: boolean;
  };
  storage_usage_bytes: {
    media_original_bytes: number;
    thumbnails_bytes: number;
    embeddings_bytes: number;
    indexes_bytes: number;
    models_bytes: number;
    database_bytes: number;
  };
  system_readiness: {
    storage_initialized: boolean;
    database_connected: boolean;
    foreign_keys_enabled: boolean;
    device_selected: string;
    ram_available_gb: number | null;
    worker_max_concurrency: number;
    worker_active: boolean;
  };
  training_readiness: {
    status: string;
    real_training_eligible: boolean;
    smoke_test_eligible: boolean;
    blocking_reasons: string[];
  };
}
