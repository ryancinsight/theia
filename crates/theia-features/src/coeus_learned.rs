//! Offline learned keypoint extraction and neural descriptor matching powered strictly by Atlas
//! **`coeus`** (`coeus-nn` + `coeus-tensor` + `OnnxWorkspace` over `MoiraiBackend`, zero
//! third-party ONNX runtimes).
//!
//! Gated behind the optional `coeus` Cargo feature so default `theia-features` builds remain
//! lightweight while enabling standard `SuperPoint`, `XFeat`, ALIKED, DISK, and `LightGlue` `.onnx`
//! model artifacts to execute natively in pure Rust.

use crate::corners::Keypoint;
use crate::matcher::FeatureMatch;
use coeus_core::MoiraiBackend;
use coeus_nn::onnx::{OnnxModel, OnnxValue, OnnxWorkspace};
use coeus_tensor::Tensor as CoeusTensor;
use std::path::Path;
use theia_core::{Bilinear, GrayImage, MaskPredicate, Result, RgbImage, TheiaError};
use theia_imgproc::{AreaOr, resize, rgb_to_gray_rec709};

/// Learned keypoint paired with its L2-normalized float descriptor produced by [`CoeusFeatureExtractor`].
#[derive(Clone, Debug, PartialEq)]
pub struct CoeusLearnedFeature {
    /// Detected keypoint in original image pixel coordinates.
    pub keypoint: Keypoint,
    /// L2-normalized learned descriptor vector (e.g. 64-D `XFeat`, 128-D ALIKED, 256-D `SuperPoint`).
    pub descriptor: Vec<f32>,
}

/// Verified correspondence produced by [`CoeusFeatureMatcher`] or [`match_learned_descriptors`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoeusMatch {
    /// Feature index in the query image.
    pub query_idx: usize,
    /// Feature index in the train image.
    pub train_idx: usize,
    /// Confidence or cosine similarity score in `[0.0, 1.0]`.
    pub score: f32,
}

impl CoeusMatch {
    /// Convert into [`FeatureMatch`] (quantizing `1 - score` into a non-negative `u32` cost) so
    /// learned correspondences plug directly into `theia-sfm::build_tracks` and epipolar RANSAC.
    #[must_use]
    pub fn to_feature_match(self) -> FeatureMatch {
        let cost = ((1.0 - self.score.clamp(0.0, 1.0)) * 1000.0).round();
        FeatureMatch {
            query_idx: self.query_idx,
            train_idx: self.train_idx,
            distance: cost.max(0.0) as u32,
        }
    }
}

/// Input tensor color layout expected by a learned feature extractor model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoeusInputFormat {
    /// Single-channel `[1, 1, H, W]` float32 grayscale tensor (e.g. `SuperPoint`, `XFeat`-gray).
    GrayscaleF32,
    /// Three-channel `[1, 3, H, W]` float32 RGB planar tensor (e.g. ALIKED, DISK, XFeat-RGB).
    RgbF32,
}

/// Output tensor decoding mode for [`CoeusFeatureExtractor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoeusOutputMode {
    /// Sparse keypoint/score/descriptor tensors (`[1, N, 2]` or `[N, 2]`, `[1, N]` or `[N]`,
    /// `[1, N, D]` or `[N, D]`), as exported by `XFeat` / ALIKED / fused `SuperPoint` models.
    SparseTensors {
        /// Optional output tensor name for keypoints (auto-detects `"keypoints"` if `None`).
        keypoints_name: Option<String>,
        /// Optional output tensor name for scores (auto-detects `"scores"` if `None`).
        scores_name: Option<String>,
        /// Optional output tensor name for descriptors (auto-detects `"descriptors"` if `None`).
        descriptors_name: Option<String>,
    },
    /// Dense score/semi heatmap + dense descriptor grid (`[1, 65, H/cell, W/cell]` dustbin
    /// logits OR `[1, 1, H, W]` score heatmap, plus `[1, D, H/cell, W/cell]` dense descriptors),
    /// decoded with 2-D NMS, top-K selection, and bilinear descriptor sampling + L2 normalization.
    DenseGrid {
        /// Optional output tensor name for the score/semi map (auto-detects `"semi"` / `"scores"`).
        score_map_name: Option<String>,
        /// Optional output tensor name for the dense descriptor grid (auto-detects `"desc"` / `"descriptors"`).
        desc_map_name: Option<String>,
        /// Spatial stride of the dense grid (`8` for `SuperPoint` / `XFeat`, `1` for full-res heatmaps).
        cell_size: usize,
    },
}

/// Configuration for [`CoeusFeatureExtractor`].
#[derive(Clone, Debug, PartialEq)]
pub struct CoeusExtractorConfig {
    /// Expected input tensor format (`[1, 1, H, W]` or `[1, 3, H, W]`).
    pub input_format: CoeusInputFormat,
    /// Output tensor decoding mode (sparse keypoint tensors or dense SuperPoint/XFeat grids).
    pub output_mode: CoeusOutputMode,
    /// Optional explicit input tensor name (uses model's first declared input when `None`).
    pub input_name: Option<String>,
    /// Multiplicative pixel normalization scale (default `1.0 / 255.0`).
    pub pixel_scale: f32,
    /// Optional maximum image dimension before inference (downscaled via `AreaOr<Bilinear>`).
    pub max_dim: Option<u32>,
    /// Round working `(width, height)` to multiples of `divisible_by` (`8` for SuperPoint/XFeat).
    pub divisible_by: u32,
    /// Minimum keypoint confidence score to retain.
    pub score_threshold: f32,
    /// Non-maximum suppression radius in pixels for dense score heatmaps.
    pub nms_radius: usize,
    /// Maximum number of highest-scoring keypoints to retain per image.
    pub max_keypoints: usize,
    /// Border margin in working-image pixels excluded from dense keypoint detection.
    pub border_margin: usize,
}

impl CoeusExtractorConfig {
    /// Default configuration for standard dense-head `SuperPoint` `.onnx` models (`[1, 1, H, W]`
    /// grayscale input, `semi [1, 65, H/8, W/8]` + `desc [1, 256, H/8, W/8]` outputs).
    #[must_use]
    pub fn superpoint_defaults() -> Self {
        Self {
            input_format: CoeusInputFormat::GrayscaleF32,
            output_mode: CoeusOutputMode::DenseGrid {
                score_map_name: None,
                desc_map_name: None,
                cell_size: 8,
            },
            input_name: None,
            pixel_scale: 1.0 / 255.0,
            max_dim: None,
            divisible_by: 8,
            score_threshold: 0.005,
            nms_radius: 4,
            max_keypoints: 1024,
            border_margin: 4,
        }
    }

    /// Default configuration for sparse-head `XFeat` / `SuperPoint`-export `.onnx` models outputting
    /// `(keypoints, scores, descriptors)`.
    #[must_use]
    pub fn xfeat_sparse_defaults() -> Self {
        Self {
            input_format: CoeusInputFormat::GrayscaleF32,
            output_mode: CoeusOutputMode::SparseTensors {
                keypoints_name: None,
                scores_name: None,
                descriptors_name: None,
            },
            input_name: None,
            pixel_scale: 1.0 / 255.0,
            max_dim: None,
            divisible_by: 8,
            score_threshold: 0.0,
            nms_radius: 0,
            max_keypoints: 2048,
            border_margin: 0,
        }
    }

    /// Default configuration for RGB sparse-head extractors (e.g. ALIKED / DISK / XFeat-RGB).
    #[must_use]
    pub fn rgb_sparse_defaults() -> Self {
        Self {
            input_format: CoeusInputFormat::RgbF32,
            ..Self::xfeat_sparse_defaults()
        }
    }
}

impl Default for CoeusExtractorConfig {
    fn default() -> Self {
        Self::superpoint_defaults()
    }
}

/// Offline learned feature extractor backed strictly by Atlas `coeus-nn` (`OnnxModel` + reusable
/// `OnnxWorkspace` on `MoiraiBackend`).
pub struct CoeusFeatureExtractor {
    backend: MoiraiBackend,
    model: OnnxModel<MoiraiBackend>,
    workspace: OnnxWorkspace,
    config: CoeusExtractorConfig,
    input_buf: Vec<f32>,
    heatmap_buf: Vec<f32>,
}

impl CoeusFeatureExtractor {
    /// Load a learned feature extractor `.onnx` artifact from bytes into Atlas `coeus-nn`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if ONNX parsing or execution-plan lowering fails.
    pub fn from_bytes(bytes: &[u8], config: CoeusExtractorConfig) -> Result<Self> {
        let model = OnnxModel::<MoiraiBackend>::from_bytes(bytes)
            .map_err(|_| TheiaError::Numerical("coeus-nn failed to parse extractor ONNX model"))?;
        Ok(Self {
            backend: MoiraiBackend,
            model,
            workspace: OnnxWorkspace::default(),
            config,
            input_buf: Vec::new(),
            heatmap_buf: Vec::new(),
        })
    }

    /// Load a learned feature extractor `.onnx` artifact from disk into Atlas `coeus-nn`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if file reading or ONNX parsing fails.
    pub fn from_file(path: impl AsRef<Path>, config: CoeusExtractorConfig) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|_| TheiaError::Numerical("failed to read extractor ONNX file"))?;
        Self::from_bytes(&bytes, config)
    }

    /// Declared input tensor names of the loaded Coeus ONNX model.
    #[must_use]
    pub fn input_names(&self) -> &[String] {
        self.model.input_names()
    }

    /// Declared output tensor names of the loaded Coeus ONNX model.
    #[must_use]
    pub fn output_names(&self) -> &[String] {
        self.model.output_names()
    }

    /// Borrow the active extractor configuration.
    #[must_use]
    pub const fn config(&self) -> &CoeusExtractorConfig {
        &self.config
    }

    /// Extract learned keypoints and L2-normalized descriptors from a grayscale image, reusing
    /// the internal `coeus_nn::onnx::OnnxWorkspace`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if Coeus tensor execution or output decoding fails.
    pub fn extract_gray<M: MaskPredicate>(
        &mut self,
        gray: &GrayImage,
        mask: &M,
    ) -> Result<Vec<CoeusLearnedFeature>> {
        let (ow, oh) = gray.dimensions();
        if ow == 0 || oh == 0 {
            return Ok(Vec::new());
        }
        let (ww, wh) = compute_work_dims(ow, oh, self.config.max_dim, self.config.divisible_by);
        let resized;
        let work_gray = if ww == ow && wh == oh {
            gray
        } else {
            resized = resize::<_, AreaOr<Bilinear>>(gray, ww, wh);
            &resized
        };
        let scale = self.config.pixel_scale;
        let shape = match self.config.input_format {
            CoeusInputFormat::GrayscaleF32 => {
                let n = (ww as usize) * (wh as usize);
                self.input_buf.clear();
                self.input_buf.reserve(n);
                for &v in work_gray.as_raw() {
                    self.input_buf.push(f32::from(v) * scale);
                }
                [1usize, 1, wh as usize, ww as usize]
            }
            CoeusInputFormat::RgbF32 => {
                let plane = (ww as usize) * (wh as usize);
                self.input_buf.resize(3 * plane, 0.0);
                for (i, &v) in work_gray.as_raw().iter().enumerate() {
                    let s = f32::from(v) * scale;
                    self.input_buf[i] = s;
                    self.input_buf[plane + i] = s;
                    self.input_buf[2 * plane + i] = s;
                }
                [1usize, 3, wh as usize, ww as usize]
            }
        };
        self.run_and_decode(shape, ow, oh, ww, wh, mask)
    }

    /// Extract learned keypoints and L2-normalized descriptors from an RGB image, reusing the
    /// internal `coeus_nn::onnx::OnnxWorkspace`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if Coeus tensor execution or output decoding fails.
    pub fn extract_rgb<M: MaskPredicate>(
        &mut self,
        rgb: &RgbImage,
        mask: &M,
    ) -> Result<Vec<CoeusLearnedFeature>> {
        let (ow, oh) = rgb.dimensions();
        if ow == 0 || oh == 0 {
            return Ok(Vec::new());
        }
        if self.config.input_format == CoeusInputFormat::GrayscaleF32 {
            let gray = rgb_to_gray_rec709(rgb)?;
            return self.extract_gray(&gray, mask);
        }
        let (ww, wh) = compute_work_dims(ow, oh, self.config.max_dim, self.config.divisible_by);
        let resized;
        let work_rgb = if ww == ow && wh == oh {
            rgb
        } else {
            resized = resize::<_, AreaOr<Bilinear>>(rgb, ww, wh);
            &resized
        };
        let plane = (ww as usize) * (wh as usize);
        self.input_buf.resize(3 * plane, 0.0);
        let scale = self.config.pixel_scale;
        let raw = work_rgb.as_raw();
        for i in 0..plane {
            self.input_buf[i] = f32::from(raw[3 * i]) * scale;
            self.input_buf[plane + i] = f32::from(raw[3 * i + 1]) * scale;
            self.input_buf[2 * plane + i] = f32::from(raw[3 * i + 2]) * scale;
        }
        self.run_and_decode([1, 3, wh as usize, ww as usize], ow, oh, ww, wh, mask)
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_and_decode<M: MaskPredicate>(
        &mut self,
        shape: [usize; 4],
        orig_w: u32,
        orig_h: u32,
        work_w: u32,
        work_h: u32,
        mask: &M,
    ) -> Result<Vec<CoeusLearnedFeature>> {
        let tensor =
            CoeusTensor::<f32, MoiraiBackend>::from_slice_on(shape, &self.input_buf, &self.backend)
                .map_err(|_| TheiaError::Numerical("coeus input tensor allocation failed"))?;
        let in_name = self
            .config
            .input_name
            .as_deref()
            .or_else(|| self.model.input_names().first().map(String::as_str))
            .unwrap_or("input");
        let outputs = self
            .model
            .run_with_workspace(
                &[(in_name, OnnxValue::Float(tensor))],
                &self.backend,
                &mut self.workspace,
            )
            .map_err(|_| TheiaError::Numerical("coeus-nn extractor forward pass failed"))?;

        let mut named: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::with_capacity(outputs.len());
        for (name, val) in outputs {
            let dims = onnx_value_shape(&val);
            let data = val
                .to_f32_vec(&self.backend)
                .map_err(|_| TheiaError::Numerical("coeus output tensor readback failed"))?;
            named.push((name, dims, data));
        }

        let sx = f64::from(orig_w) / f64::from(work_w);
        let sy = f64::from(orig_h) / f64::from(work_h);
        let orig_wf = f64::from(orig_w);
        let orig_hf = f64::from(orig_h);

        let features = match &self.config.output_mode {
            CoeusOutputMode::SparseTensors {
                keypoints_name,
                scores_name,
                descriptors_name,
            } => {
                let mut out = decode_sparse_outputs(
                    &named,
                    keypoints_name.as_deref(),
                    scores_name.as_deref(),
                    descriptors_name.as_deref(),
                    self.config.score_threshold,
                )?;
                out.retain_mut(|f| {
                    if work_w != orig_w {
                        f.keypoint.x = (f.keypoint.x + 0.5) * sx - 0.5;
                    }
                    if work_h != orig_h {
                        f.keypoint.y = (f.keypoint.y + 0.5) * sy - 0.5;
                    }
                    f.keypoint.x.is_finite()
                        && f.keypoint.y.is_finite()
                        && f.keypoint.score.is_finite()
                        && mask.contains(f.keypoint.x, f.keypoint.y, orig_wf, orig_hf)
                });
                out.sort_by(|a, b| b.keypoint.score.total_cmp(&a.keypoint.score));
                if self.config.max_keypoints > 0 && out.len() > self.config.max_keypoints {
                    out.truncate(self.config.max_keypoints);
                }
                out
            }
            CoeusOutputMode::DenseGrid {
                score_map_name,
                desc_map_name,
                cell_size,
            } => decode_dense_outputs(
                &named,
                score_map_name.as_deref(),
                desc_map_name.as_deref(),
                (*cell_size).max(1),
                work_w as usize,
                work_h as usize,
                orig_w,
                orig_h,
                mask,
                self.config.score_threshold,
                self.config.nms_radius,
                self.config.border_margin,
                self.config.max_keypoints,
                &mut self.heatmap_buf,
            )?,
        };
        Ok(features)
    }
}

/// Keypoint coordinate normalization convention for [`CoeusFeatureMatcher`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoeusKeypointNorm {
    /// Standard `LightGlue` / `SuperGlue` normalization: `(x - w/2) / (0.5 * max(w, h))`.
    LightGlueCentered,
    /// Unit `[0, 1]` normalization: `(x / w, y / h)`.
    UnitZeroOne,
    /// Raw pixel coordinates `(x, y)`.
    Pixel,
}

/// Configuration for [`CoeusFeatureMatcher`].
#[derive(Clone, Debug, PartialEq)]
pub struct CoeusMatcherConfig {
    /// Input tensor name for query keypoints (`[1, N, 2]`).
    pub kpts0_name: String,
    /// Input tensor name for train keypoints (`[1, M, 2]`).
    pub kpts1_name: String,
    /// Input tensor name for query descriptors (`[1, N, D]`).
    pub desc0_name: String,
    /// Input tensor name for train descriptors (`[1, M, D]`).
    pub desc1_name: String,
    /// Keypoint coordinate normalization convention.
    pub keypoint_norm: CoeusKeypointNorm,
    /// Minimum match confidence score to retain.
    pub min_score: f32,
}

impl Default for CoeusMatcherConfig {
    fn default() -> Self {
        Self {
            kpts0_name: "kpts0".to_owned(),
            kpts1_name: "kpts1".to_owned(),
            desc0_name: "desc0".to_owned(),
            desc1_name: "desc1".to_owned(),
            keypoint_norm: CoeusKeypointNorm::LightGlueCentered,
            min_score: 0.2,
        }
    }
}

enum OutputTensorBuf {
    F32(Vec<f32>),
    I64(Vec<i64>),
}

impl OutputTensorBuf {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::I64(v) => v.len(),
        }
    }

    #[inline]
    fn index_i64(&self, flat: usize) -> i64 {
        match self {
            Self::I64(v) => v[flat],
            Self::F32(v) => v[flat].round() as i64,
        }
    }

    #[inline]
    fn get_f32(&self, idx: usize) -> Option<f32> {
        match self {
            Self::F32(v) => v.get(idx).copied(),
            Self::I64(v) => v.get(idx).map(|&x| x as f32),
        }
    }
}

/// Offline neural feature matcher (`LightGlue` / `SuperGlue`-compatible) backed strictly by Atlas
/// `coeus-nn` (`OnnxModel` + reusable `OnnxWorkspace` on `MoiraiBackend`).
pub struct CoeusFeatureMatcher {
    backend: MoiraiBackend,
    model: OnnxModel<MoiraiBackend>,
    workspace: OnnxWorkspace,
    config: CoeusMatcherConfig,
    kpts0_buf: Vec<f32>,
    kpts1_buf: Vec<f32>,
    desc0_buf: Vec<f32>,
    desc1_buf: Vec<f32>,
}

impl CoeusFeatureMatcher {
    /// Load a learned matcher `.onnx` artifact from bytes into Atlas `coeus-nn`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if ONNX parsing or execution-plan lowering fails.
    pub fn from_bytes(bytes: &[u8], config: CoeusMatcherConfig) -> Result<Self> {
        let model = OnnxModel::<MoiraiBackend>::from_bytes(bytes)
            .map_err(|_| TheiaError::Numerical("coeus-nn failed to parse matcher ONNX model"))?;
        Ok(Self {
            backend: MoiraiBackend,
            model,
            workspace: OnnxWorkspace::default(),
            config,
            kpts0_buf: Vec::new(),
            kpts1_buf: Vec::new(),
            desc0_buf: Vec::new(),
            desc1_buf: Vec::new(),
        })
    }

    /// Load a learned matcher `.onnx` artifact from disk into Atlas `coeus-nn`.
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if file reading or ONNX parsing fails.
    pub fn from_file(path: impl AsRef<Path>, config: CoeusMatcherConfig) -> Result<Self> {
        let bytes = std::fs::read(path)
            .map_err(|_| TheiaError::Numerical("failed to read matcher ONNX file"))?;
        Self::from_bytes(&bytes, config)
    }

    /// Match two sets of [`CoeusLearnedFeature`]s using the loaded Coeus neural matcher, reusing
    /// the internal `OnnxWorkspace`.
    ///
    /// Supports both explicit match-index outputs (`matches` `[K, 2]` + `scores` `[K]` or
    /// `matches0` `[1, N]` + `mscores0` `[1, N]`) and assignment/similarity score matrices
    /// (`[1, N, M]` or `[1, N+1, M+1]` with mutual-argmax decoding).
    ///
    /// # Errors
    /// Returns [`TheiaError::Numerical`] if descriptor dimensions mismatch or Coeus inference fails.
    #[allow(clippy::too_many_lines)]
    pub fn match_features(
        &mut self,
        query: &[CoeusLearnedFeature],
        query_dims: (u32, u32),
        train: &[CoeusLearnedFeature],
        train_dims: (u32, u32),
    ) -> Result<Vec<CoeusMatch>> {
        if query.is_empty() || train.is_empty() {
            return Ok(Vec::new());
        }
        let desc_dim = query[0].descriptor.len();
        if desc_dim == 0
            || query.iter().any(|f| f.descriptor.len() != desc_dim)
            || train.iter().any(|f| f.descriptor.len() != desc_dim)
        {
            return Err(TheiaError::Numerical(
                "learned descriptors must share a non-zero dimension",
            ));
        }
        let n = query.len();
        let m = train.len();
        pack_normalized_kpts_into(
            query,
            query_dims,
            self.config.keypoint_norm,
            &mut self.kpts0_buf,
        );
        pack_normalized_kpts_into(
            train,
            train_dims,
            self.config.keypoint_norm,
            &mut self.kpts1_buf,
        );
        self.desc0_buf.clear();
        self.desc0_buf.reserve(n * desc_dim);
        for f in query {
            self.desc0_buf.extend_from_slice(&f.descriptor);
        }
        self.desc1_buf.clear();
        self.desc1_buf.reserve(m * desc_dim);
        for f in train {
            self.desc1_buf.extend_from_slice(&f.descriptor);
        }

        let t_k0 = CoeusTensor::<f32, MoiraiBackend>::from_slice_on(
            [1, n, 2],
            &self.kpts0_buf,
            &self.backend,
        )
        .map_err(|_| TheiaError::Numerical("coeus kpts0 tensor creation failed"))?;
        let t_k1 = CoeusTensor::<f32, MoiraiBackend>::from_slice_on(
            [1, m, 2],
            &self.kpts1_buf,
            &self.backend,
        )
        .map_err(|_| TheiaError::Numerical("coeus kpts1 tensor creation failed"))?;
        let t_d0 = CoeusTensor::<f32, MoiraiBackend>::from_slice_on(
            [1, n, desc_dim],
            &self.desc0_buf,
            &self.backend,
        )
        .map_err(|_| TheiaError::Numerical("coeus desc0 tensor creation failed"))?;
        let t_d1 = CoeusTensor::<f32, MoiraiBackend>::from_slice_on(
            [1, m, desc_dim],
            &self.desc1_buf,
            &self.backend,
        )
        .map_err(|_| TheiaError::Numerical("coeus desc1 tensor creation failed"))?;

        // Pass only inputs declared by the model (allows descriptor-only or keypoint+descriptor
        // models, and transparently resolves common LightGlue/SuperGlue aliases).
        let declared = self.model.input_names();
        let mut inputs: Vec<(&str, OnnxValue<MoiraiBackend>)> = Vec::with_capacity(4);
        if let Some(name) = resolve_matcher_input(declared, &self.config.kpts0_name, "keypoints0") {
            inputs.push((name, OnnxValue::Float(t_k0)));
        }
        if let Some(name) = resolve_matcher_input(declared, &self.config.kpts1_name, "keypoints1") {
            inputs.push((name, OnnxValue::Float(t_k1)));
        }
        if let Some(name) = resolve_matcher_input(declared, &self.config.desc0_name, "descriptors0")
        {
            inputs.push((name, OnnxValue::Float(t_d0)));
        }
        if let Some(name) = resolve_matcher_input(declared, &self.config.desc1_name, "descriptors1")
        {
            inputs.push((name, OnnxValue::Float(t_d1)));
        }
        if inputs.is_empty() {
            return Err(TheiaError::Numerical(
                "matcher ONNX model declared no recognized keypoint/descriptor input names",
            ));
        }

        let outputs = self
            .model
            .run_with_workspace(&inputs, &self.backend, &mut self.workspace)
            .map_err(|_| TheiaError::Numerical("coeus-nn matcher forward pass failed"))?;

        let mut named: Vec<(String, Vec<usize>, OutputTensorBuf)> =
            Vec::with_capacity(outputs.len());
        for (name, val) in outputs {
            let dims = onnx_value_shape(&val);
            let buf = if matches!(val, OnnxValue::Int64 { .. }) {
                let idata = val
                    .to_i64_vec(&self.backend)
                    .map_err(|_| TheiaError::Numerical("coeus matcher int64 readback failed"))?;
                OutputTensorBuf::I64(idata)
            } else {
                let data = val
                    .to_f32_vec(&self.backend)
                    .map_err(|_| TheiaError::Numerical("coeus matcher output readback failed"))?;
                OutputTensorBuf::F32(data)
            };
            named.push((name, dims, buf));
        }

        let find = |target: &str| named.iter().find(|(k, _, _)| k == target);
        let min_sc = self.config.min_score;

        // Pattern 1: LightGlue `matches` `[K, 2]`, `[1, K, 2]`, or batched `[K, 3]`
        // (`[batch_idx, query_idx, train_idx]`) + optional `scores` `[K]`.
        if let Some((_, m_dims, m_buf)) = find("matches") {
            let stride = match m_dims.last() {
                Some(&2) => 2usize,
                Some(&3) => 3usize,
                _ => 0usize,
            };
            let k = m_buf.len().checked_div(stride).unwrap_or(0);
            let scores = find("scores").map(|(_, _, b)| b);
            let mut out = Vec::with_capacity(k);
            for i in 0..k {
                let (qi, ti) = if stride == 3 {
                    let batch = m_buf.index_i64(3 * i);
                    if batch != 0 {
                        continue;
                    }
                    (m_buf.index_i64(3 * i + 1), m_buf.index_i64(3 * i + 2))
                } else {
                    (m_buf.index_i64(2 * i), m_buf.index_i64(2 * i + 1))
                };
                let sc = scores.and_then(|s| s.get_f32(i)).unwrap_or(1.0);
                if qi >= 0
                    && ti >= 0
                    && (qi as usize) < n
                    && (ti as usize) < m
                    && sc.is_finite()
                    && sc >= min_sc
                {
                    out.push(CoeusMatch {
                        query_idx: qi as usize,
                        train_idx: ti as usize,
                        score: sc,
                    });
                }
            }
            return Ok(out);
        }

        // Pattern 2: SuperGlue / LightGlue `matches0` [1, N] + `mscores0` [1, N].
        if let Some((_, _, m0_buf)) = find("matches0") {
            let s0 = find("mscores0")
                .or_else(|| find("matching_scores0"))
                .map(|(_, _, b)| b);
            let count = m0_buf.len().min(n);
            let mut out = Vec::with_capacity(count);
            for qi in 0..count {
                let ti = m0_buf.index_i64(qi);
                let sc = s0.and_then(|s| s.get_f32(qi)).unwrap_or(1.0);
                if ti >= 0 && (ti as usize) < m && sc.is_finite() && sc >= min_sc {
                    out.push(CoeusMatch {
                        query_idx: qi,
                        train_idx: ti as usize,
                        score: sc,
                    });
                }
            }
            return Ok(out);
        }

        // Pattern 3: Assignment / similarity score matrix [1, N, M], [N, M], or [1, N+1, M+1]
        // (including SuperGlue / LightGlue log-assignment dustbin matrices).
        let entry = find("scores")
            .or_else(|| find("log_assignment"))
            .or_else(|| named.first());
        if let Some((_, dims, buf)) = entry {
            return match buf {
                OutputTensorBuf::F32(data) => {
                    Ok(decode_score_matrix_matches(dims, data, n, m, min_sc))
                }
                OutputTensorBuf::I64(idata) => {
                    let fdata: Vec<f32> = idata.iter().map(|&v| v as f32).collect();
                    Ok(decode_score_matrix_matches(dims, &fdata, n, m, min_sc))
                }
            };
        }

        Ok(Vec::new())
    }
}

/// Fast mutual-nearest-neighbor + Lowe ratio matcher over L2-normalized learned float descriptors
/// produced by [`CoeusFeatureExtractor`].
#[must_use]
pub fn match_learned_descriptors(
    query: &[CoeusLearnedFeature],
    train: &[CoeusLearnedFeature],
    max_l2_distance: f32,
    ratio: f32,
) -> Vec<CoeusMatch> {
    if query.is_empty()
        || train.is_empty()
        || !max_l2_distance.is_finite()
        || max_l2_distance < 0.0
        || !ratio.is_finite()
        || ratio <= 0.0
    {
        return Vec::new();
    }
    let dim = query[0].descriptor.len();
    if dim == 0
        || query.iter().any(|f| f.descriptor.len() != dim)
        || train.iter().any(|f| f.descriptor.len() != dim)
    {
        return Vec::new();
    }
    let max_d2 = max_l2_distance * max_l2_distance;
    let ratio_sq = ratio * ratio;

    let mut best_col: Vec<Option<(f32, usize)>> = vec![None; train.len()];
    let mut rows: Vec<(usize, usize, f32)> = Vec::with_capacity(query.len());

    for (qi, qf) in query.iter().enumerate() {
        let qd = &qf.descriptor;
        let (mut best_d2, mut second_d2, mut best_j) = (f32::INFINITY, f32::INFINITY, None);
        for (ti, tf) in train.iter().enumerate() {
            let td = &tf.descriptor;
            let mut s0 = 0.0_f32;
            let mut s1 = 0.0_f32;
            let mut s2 = 0.0_f32;
            let mut s3 = 0.0_f32;
            let mut k = 0usize;
            while k + 4 <= dim {
                let d0 = qd[k] - td[k];
                let d1 = qd[k + 1] - td[k + 1];
                let d2 = qd[k + 2] - td[k + 2];
                let d3 = qd[k + 3] - td[k + 3];
                s0 += d0 * d0;
                s1 += d1 * d1;
                s2 += d2 * d2;
                s3 += d3 * d3;
                k += 4;
            }
            let mut d2 = (s0 + s1) + (s2 + s3);
            while k < dim {
                let diff = qd[k] - td[k];
                d2 += diff * diff;
                k += 1;
            }
            if d2 < best_d2 {
                second_d2 = best_d2;
                best_d2 = d2;
                best_j = Some(ti);
            } else if d2 < second_d2 {
                second_d2 = d2;
            }
            if best_col[ti].is_none_or(|(cd, _)| d2 < cd) {
                best_col[ti] = Some((d2, qi));
            }
        }
        if let Some(bj) = best_j
            && best_d2 <= max_d2
            && (train.len() == 1 || best_d2 < ratio_sq * second_d2)
        {
            rows.push((qi, bj, best_d2));
        }
    }

    rows.into_iter()
        .filter(|&(qi, ti, _)| best_col[ti].is_some_and(|(_, owner)| owner == qi))
        .map(|(query_idx, train_idx, d2)| {
            // For unit-norm descriptors: ||a - b||^2 = 2 - 2*(a·b) => cos = 1 - 0.5 * d2.
            let score = (1.0 - 0.5 * d2).clamp(0.0, 1.0);
            CoeusMatch {
                query_idx,
                train_idx,
                score,
            }
        })
        .collect()
}

fn compute_work_dims(ow: u32, oh: u32, max_dim: Option<u32>, divisible_by: u32) -> (u32, u32) {
    let scale = max_dim.map_or(1.0_f64, |md| {
        let m = ow.max(oh);
        if m > md && md > 0 {
            f64::from(md) / f64::from(m)
        } else {
            1.0
        }
    });
    let div = divisible_by.max(1);
    let rw = ((f64::from(ow) * scale).round() as u32).max(div);
    let rh = ((f64::from(oh) * scale).round() as u32).max(div);
    let ww = (rw / div).max(1) * div;
    let wh = (rh / div).max(1) * div;
    (ww, wh)
}

fn onnx_value_shape(val: &OnnxValue<MoiraiBackend>) -> Vec<usize> {
    match val {
        OnnxValue::Float(t) => t.shape().to_vec(),
        OnnxValue::Int64 { shape, .. } | OnnxValue::Float64 { shape, .. } => shape.clone(),
    }
}

fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|&x| x * x).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn pack_normalized_kpts_into(
    feats: &[CoeusLearnedFeature],
    dims: (u32, u32),
    norm: CoeusKeypointNorm,
    out: &mut Vec<f32>,
) {
    let w = f64::from(dims.0.max(1));
    let h = f64::from(dims.1.max(1));
    let s = 0.5 * w.max(h);
    out.clear();
    out.reserve(feats.len() * 2);
    for f in feats {
        let (x, y) = match norm {
            CoeusKeypointNorm::LightGlueCentered => {
                ((f.keypoint.x - 0.5 * w) / s, (f.keypoint.y - 0.5 * h) / s)
            }
            CoeusKeypointNorm::UnitZeroOne => (f.keypoint.x / w, f.keypoint.y / h),
            CoeusKeypointNorm::Pixel => (f.keypoint.x, f.keypoint.y),
        };
        out.push(x as f32);
        out.push(y as f32);
    }
}

fn find_f32_tensor<'a>(
    named: &'a [(String, Vec<usize>, Vec<f32>)],
    target: &str,
) -> Option<(&'a str, &'a [usize], &'a [f32])> {
    named
        .iter()
        .find(|(k, _, _)| k == target)
        .map(|(k, d, v)| (k.as_str(), d.as_slice(), v.as_slice()))
}

fn decode_sparse_outputs(
    named: &[(String, Vec<usize>, Vec<f32>)],
    kp_name: Option<&str>,
    sc_name: Option<&str>,
    desc_name: Option<&str>,
    score_threshold: f32,
) -> Result<Vec<CoeusLearnedFeature>> {
    let (kp_key, kp_dims, kp_data) = if let Some(explicit) = kp_name {
        find_f32_tensor(named, explicit).ok_or(TheiaError::Numerical(
            "explicit keypoints output tensor not found in ONNX outputs",
        ))?
    } else if let Some(hit) = find_f32_tensor(named, "keypoints") {
        hit
    } else {
        let (k, d, v) = named
            .first()
            .ok_or(TheiaError::Numerical("missing keypoints output tensor"))?;
        (k.as_str(), d.as_slice(), v.as_slice())
    };
    let (desc_key, desc_dims, desc_data) = if let Some(explicit) = desc_name {
        find_f32_tensor(named, explicit).ok_or(TheiaError::Numerical(
            "explicit descriptors output tensor not found in ONNX outputs",
        ))?
    } else if let Some(hit) = find_f32_tensor(named, "descriptors") {
        hit
    } else {
        let (k, d, v) = named
            .iter()
            .rev()
            .find(|(k, _, _)| k != kp_key)
            .ok_or(TheiaError::Numerical("missing descriptors output tensor"))?;
        (k.as_str(), d.as_slice(), v.as_slice())
    };
    let scores = if let Some(explicit) = sc_name {
        Some(
            find_f32_tensor(named, explicit)
                .ok_or(TheiaError::Numerical(
                    "explicit scores output tensor not found in ONNX outputs",
                ))?
                .2,
        )
    } else if let Some(hit) = find_f32_tensor(named, "scores")
        && hit.0 != kp_key
        && hit.0 != desc_key
    {
        Some(hit.2)
    } else {
        named
            .iter()
            .find(|(k, _, _)| k != kp_key && k != desc_key)
            .map(|(_, _, v)| v.as_slice())
    };

    if kp_dims.last() != Some(&2) {
        return Err(TheiaError::Numerical(
            "keypoints tensor last dimension must be 2",
        ));
    }
    let n = kp_data.len() / 2;
    if n == 0 {
        return Ok(Vec::new());
    }
    let desc_dim = *desc_dims.last().unwrap_or(&0);
    if desc_dim == 0 || desc_data.len() < n * desc_dim {
        return Err(TheiaError::Numerical(
            "descriptors tensor shape inconsistent with keypoint count",
        ));
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let sc = scores.and_then(|d| d.get(i).copied()).unwrap_or(1.0);
        if !sc.is_finite() || sc < score_threshold {
            continue;
        }
        let mut desc = desc_data[i * desc_dim..(i + 1) * desc_dim].to_vec();
        l2_normalize(&mut desc);
        out.push(CoeusLearnedFeature {
            keypoint: Keypoint {
                x: f64::from(kp_data[2 * i]),
                y: f64::from(kp_data[2 * i + 1]),
                score: sc,
                angle: 0.0,
                octave: 0,
            },
            descriptor: desc,
        });
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn decode_dense_outputs<M: MaskPredicate>(
    named: &[(String, Vec<usize>, Vec<f32>)],
    score_name: Option<&str>,
    desc_name: Option<&str>,
    cell_size: usize,
    work_w: usize,
    work_h: usize,
    orig_w: u32,
    orig_h: u32,
    mask: &M,
    score_threshold: f32,
    nms_radius: usize,
    border_margin: usize,
    max_keypoints: usize,
    heatmap_buf: &mut Vec<f32>,
) -> Result<Vec<CoeusLearnedFeature>> {
    let (score_key, s_dims, s_data) = if let Some(explicit) = score_name {
        find_f32_tensor(named, explicit).ok_or(TheiaError::Numerical(
            "explicit dense score output tensor not found in ONNX outputs",
        ))?
    } else if let Some(hit) = find_f32_tensor(named, "semi") {
        hit
    } else if let Some(hit) = find_f32_tensor(named, "scores") {
        hit
    } else {
        let (k, d, v) = named.first().ok_or(TheiaError::Numerical(
            "missing dense score/semi output tensor",
        ))?;
        (k.as_str(), d.as_slice(), v.as_slice())
    };
    let (_, d_dims, d_data) = if let Some(explicit) = desc_name {
        find_f32_tensor(named, explicit).ok_or(TheiaError::Numerical(
            "explicit dense descriptor output tensor not found in ONNX outputs",
        ))?
    } else if let Some(hit) = find_f32_tensor(named, "desc") {
        hit
    } else if let Some(hit) = find_f32_tensor(named, "descriptors") {
        hit
    } else {
        let (k, d, v) =
            named
                .iter()
                .find(|(k, _, _)| k != score_key)
                .ok_or(TheiaError::Numerical(
                    "missing dense descriptor output tensor",
                ))?;
        (k.as_str(), d.as_slice(), v.as_slice())
    };

    if s_dims.len() != 4 || s_dims[0] == 0 || s_dims[2] == 0 || s_dims[3] == 0 {
        return Err(TheiaError::Numerical("dense score tensor must be 4-D NCHW"));
    }
    let (sc, sh, sw) = (s_dims[1], s_dims[2], s_dims[3]);
    let s_needed = sc
        .checked_mul(sh)
        .and_then(|v| v.checked_mul(sw))
        .ok_or(TheiaError::Numerical("dense score tensor size overflow"))?;
    if s_data.len() < s_needed {
        return Err(TheiaError::Numerical(
            "dense score tensor buffer shorter than declared NCHW shape",
        ));
    }
    let (hm_w, hm_h, hm_sx, hm_sy, heatmap): (usize, usize, f64, f64, &[f32]) = if sc
        == cell_size * cell_size + 1
        && sh * cell_size == work_h
        && sw * cell_size == work_w
    {
        // SuperPoint dustbin softmax decoding: compute `exp()` ONCE per logit into reusable
        // `heatmap_buf`, cutting `expf` calls in half vs a two-pass loop.
        heatmap_buf.clear();
        heatmap_buf.resize(work_w * work_h, 0.0_f32);
        let spatial = sh * sw;
        let dustbin_ch = cell_size * cell_size;
        for gy in 0..sh {
            for gx in 0..sw {
                let sp_idx = gy * sw + gx;
                let mut max_v = f32::NEG_INFINITY;
                for c in 0..=dustbin_ch {
                    max_v = max_v.max(s_data[c * spatial + sp_idx]);
                }
                let mut sum_exp = (s_data[dustbin_ch * spatial + sp_idx] - max_v).exp();
                let base_y = gy * cell_size;
                let base_x = gx * cell_size;
                for cy in 0..cell_size {
                    let row_off = (base_y + cy) * work_w + base_x;
                    let c_row = cy * cell_size;
                    for cx in 0..cell_size {
                        let e = (s_data[(c_row + cx) * spatial + sp_idx] - max_v).exp();
                        heatmap_buf[row_off + cx] = e;
                        sum_exp += e;
                    }
                }
                let inv = if sum_exp > 1e-12 { 1.0 / sum_exp } else { 0.0 };
                for cy in 0..cell_size {
                    let row_off = (base_y + cy) * work_w + base_x;
                    for slot in &mut heatmap_buf[row_off..row_off + cell_size] {
                        *slot *= inv;
                    }
                }
            }
        }
        (work_w, work_h, 1.0_f64, 1.0_f64, heatmap_buf.as_slice())
    } else if sc == 1 && s_data.len() >= sw * sh {
        (
            sw,
            sh,
            work_w as f64 / sw as f64,
            work_h as f64 / sh as f64,
            &s_data[..sw * sh],
        )
    } else {
        return Err(TheiaError::Numerical(
            "unsupported dense score map shape (expected [1, cell^2+1, H/cell, W/cell] or [1, 1, Hs, Ws])",
        ));
    };

    if d_dims.len() != 4 || d_dims[0] == 0 || d_dims[1] == 0 || d_dims[2] == 0 || d_dims[3] == 0 {
        return Err(TheiaError::Numerical(
            "dense descriptor tensor must be 4-D NCHW",
        ));
    }
    let (d_dim, dh, dw) = (d_dims[1], d_dims[2], d_dims[3]);
    let d_spatial = dh
        .checked_mul(dw)
        .ok_or(TheiaError::Numerical("dense descriptor spatial overflow"))?;
    let d_needed = d_dim
        .checked_mul(d_spatial)
        .ok_or(TheiaError::Numerical("dense descriptor size overflow"))?;
    if d_data.len() < d_needed {
        return Err(TheiaError::Numerical(
            "dense descriptor tensor buffer shorter than declared NCHW shape",
        ));
    }

    let margin_x = if hm_sx > 1.0 {
        (border_margin as f64 / hm_sx).floor() as usize
    } else {
        border_margin
    };
    let margin_y = if hm_sy > 1.0 {
        (border_margin as f64 / hm_sy).floor() as usize
    } else {
        border_margin
    };
    let y0 = margin_y.min(hm_h);
    let y1 = hm_h.saturating_sub(margin_y);
    let x0 = margin_x.min(hm_w);
    let x1 = hm_w.saturating_sub(margin_x);
    let sx = f64::from(orig_w) / work_w as f64;
    let sy = f64::from(orig_h) / work_h as f64;
    let orig_wf = f64::from(orig_w);
    let orig_hf = f64::from(orig_h);

    // Collect masked/NMS-surviving candidates first, sort and truncate to `max_keypoints`, and
    // only allocate + bilinearly sample descriptors for surviving keypoints.
    let mut candidates: Vec<(usize, usize, f64, f64, f32)> = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            let val = heatmap[y * hm_w + x];
            if !val.is_finite() || val < score_threshold {
                continue;
            }
            if nms_radius > 0 {
                let mut is_max = true;
                let ny0 = y.saturating_sub(nms_radius);
                let ny1 = (y + nms_radius).min(hm_h - 1);
                let nx0 = x.saturating_sub(nms_radius);
                let nx1 = (x + nms_radius).min(hm_w - 1);
                'nms: for ny in ny0..=ny1 {
                    for nx in nx0..=nx1 {
                        if nx == x && ny == y {
                            continue;
                        }
                        let nb = heatmap[ny * hm_w + nx];
                        if nb > val
                            || (nb.total_cmp(&val).is_eq() && (ny < y || (ny == y && nx < x)))
                        {
                            is_max = false;
                            break 'nms;
                        }
                    }
                }
                if !is_max {
                    continue;
                }
            }
            let mut kp_x = if (hm_sx - 1.0).abs() <= 1e-12 {
                x as f64
            } else {
                (x as f64 + 0.5) * hm_sx - 0.5
            };
            let mut kp_y = if (hm_sy - 1.0).abs() <= 1e-12 {
                y as f64
            } else {
                (y as f64 + 0.5) * hm_sy - 0.5
            };
            if work_w != orig_w as usize {
                kp_x = (kp_x + 0.5) * sx - 0.5;
            }
            if work_h != orig_h as usize {
                kp_y = (kp_y + 0.5) * sy - 0.5;
            }
            if kp_x.is_finite() && kp_y.is_finite() && mask.contains(kp_x, kp_y, orig_wf, orig_hf) {
                candidates.push((x, y, kp_x, kp_y, val));
            }
        }
    }

    candidates.sort_by(|a, b| b.4.total_cmp(&a.4));
    if max_keypoints > 0 && candidates.len() > max_keypoints {
        candidates.truncate(max_keypoints);
    }

    let mut out = Vec::with_capacity(candidates.len());
    let gx_scale = if hm_w > 1 && dw > 1 {
        ((dw - 1) as f32) / ((hm_w - 1) as f32)
    } else {
        0.0
    };
    let gy_scale = if hm_h > 1 && dh > 1 {
        ((dh - 1) as f32) / ((hm_h - 1) as f32)
    } else {
        0.0
    };
    for (x, y, kp_x, kp_y, val) in candidates {
        // Bilinearly sample dense descriptor grid at aligned grid coordinates.
        let gx = (x as f32) * gx_scale;
        let gy = (y as f32) * gy_scale;
        let ix0 = (gx.floor() as usize).min(dw - 1);
        let iy0 = (gy.floor() as usize).min(dh - 1);
        let ix1 = (ix0 + 1).min(dw - 1);
        let iy1 = (iy0 + 1).min(dh - 1);
        let fx = gx - ix0 as f32;
        let fy = gy - iy0 as f32;
        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        let p00 = iy0 * dw + ix0;
        let p10 = iy0 * dw + ix1;
        let p01 = iy1 * dw + ix0;
        let p11 = iy1 * dw + ix1;

        let mut desc = vec![0.0_f32; d_dim];
        for (c, slot) in desc.iter_mut().enumerate() {
            let base = c * d_spatial;
            *slot = w00 * d_data[base + p00]
                + w10 * d_data[base + p10]
                + w01 * d_data[base + p01]
                + w11 * d_data[base + p11];
        }
        l2_normalize(&mut desc);
        out.push(CoeusLearnedFeature {
            keypoint: Keypoint {
                x: kp_x,
                y: kp_y,
                score: val,
                angle: 0.0,
                octave: 0,
            },
            descriptor: desc,
        });
    }
    Ok(out)
}

fn resolve_matcher_input<'a>(
    declared: &[String],
    primary: &'a str,
    alias: &'a str,
) -> Option<&'a str> {
    if declared.is_empty() || declared.iter().any(|d| d == primary) {
        Some(primary)
    } else if declared.iter().any(|d| d == alias) {
        Some(alias)
    } else {
        None
    }
}

fn decode_score_matrix_matches(
    dims: &[usize],
    data: &[f32],
    n: usize,
    m: usize,
    min_score: f32,
) -> Vec<CoeusMatch> {
    let (rows, cols) = match dims {
        [1, r, c] | [r, c] => (*r, *c),
        _ => return Vec::new(),
    };
    if rows < n || cols < m || data.len() < rows * cols {
        return Vec::new();
    }
    let has_dustbin = rows > n || cols > m;
    // Standard SuperGlue / LightGlue `[1, N+1, M+1]` log-assignment matrices store log-probabilities
    // (`<= 0.0`); detect and convert via `exp()` to `[0, 1]` before thresholding against `min_score`.
    let is_log_prob = has_dustbin
        && data[..rows * cols]
            .iter()
            .filter(|v| v.is_finite())
            .all(|&v| v <= 1e-4);

    let mut best_for_row = vec![None::<(usize, f32)>; n];
    let mut best_for_col = vec![None::<(usize, f32)>; m];
    for qi in 0..rows {
        let row_off = qi * cols;
        for ti in 0..cols {
            let sc = data[row_off + ti];
            if !sc.is_finite() {
                continue;
            }
            if let Some(row_best) = best_for_row.get_mut(qi)
                && row_best.is_none_or(|(_, b)| sc > b)
            {
                *row_best = Some((ti, sc));
            }
            if let Some(col_best) = best_for_col.get_mut(ti)
                && col_best.is_none_or(|(_, b)| sc > b)
            {
                *col_best = Some((qi, sc));
            }
        }
    }
    let mut out = Vec::new();
    for (qi, slot) in best_for_row.into_iter().enumerate() {
        // Reject queries whose argmax fell into the dustbin column (`ti >= m`) or whose matched
        // train keypoint preferred a different query or the dustbin row (`owner != qi`).
        if let Some((ti, raw_sc)) = slot
            && ti < m
            && best_for_col[ti].is_some_and(|(owner, _)| owner == qi)
        {
            let sc = if is_log_prob { raw_sc.exp() } else { raw_sc };
            if sc.is_finite() && sc >= min_score {
                out.push(CoeusMatch {
                    query_idx: qi,
                    train_idx: ti,
                    score: sc,
                });
            }
        }
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::FullFrame;

    // Minimal pure-Rust ONNX ModelProto (opset 13) binary encoder for end-to-end tests through
    // Atlas `consus-onnx` + `coeus-nn` without any external fixture files.
    fn pb_varint(buf: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                buf.push(b);
                break;
            }
            buf.push(b | 0x80);
        }
    }

    fn pb_tag(buf: &mut Vec<u8>, field: u32, wire: u32) {
        pb_varint(buf, u64::from((field << 3) | wire));
    }

    fn pb_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_tag(buf, field, 2);
        pb_varint(buf, data.len() as u64);
        buf.extend_from_slice(data);
    }

    fn pb_str(buf: &mut Vec<u8>, field: u32, s: &str) {
        pb_bytes(buf, field, s.as_bytes());
    }

    fn pb_int64(buf: &mut Vec<u8>, field: u32, v: i64) {
        pb_tag(buf, field, 0);
        pb_varint(buf, v as u64);
    }

    fn pb_value_info_f32(name: &str) -> Vec<u8> {
        let mut tensor_type = Vec::new();
        pb_int64(&mut tensor_type, 1, 1); // FLOAT
        let mut type_proto = Vec::new();
        pb_bytes(&mut type_proto, 1, &tensor_type);
        let mut vi = Vec::new();
        pb_str(&mut vi, 1, name);
        pb_bytes(&mut vi, 2, &type_proto);
        vi
    }

    fn pb_tensor_f32(name: &str, dims: &[i64], data: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            pb_int64(&mut t, 1, d);
        }
        pb_int64(&mut t, 2, 1); // FLOAT
        pb_str(&mut t, 8, name);
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        pb_bytes(&mut t, 9, &raw);
        t
    }

    fn pb_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
        let mut a = Vec::new();
        pb_str(&mut a, 1, name);
        for &v in vals {
            pb_int64(&mut a, 8, v); // AttributeProto.ints = field 8
        }
        pb_int64(&mut a, 20, 7); // AttributeType.INTS = 7
        a
    }

    fn pb_node(
        name: &str,
        op_type: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut n = Vec::new();
        for &i in inputs {
            pb_str(&mut n, 1, i);
        }
        for &o in outputs {
            pb_str(&mut n, 2, o);
        }
        pb_str(&mut n, 3, name);
        pb_str(&mut n, 4, op_type);
        for a in attrs {
            pb_bytes(&mut n, 5, a);
        }
        n
    }

    fn pb_model(
        inputs: &[&str],
        outputs: &[&str],
        initializers: &[Vec<u8>],
        nodes: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut graph = Vec::new();
        for n in nodes {
            pb_bytes(&mut graph, 1, n);
        }
        pb_str(&mut graph, 2, "theia_test_graph");
        for init in initializers {
            pb_bytes(&mut graph, 5, init);
        }
        for &i in inputs {
            pb_bytes(&mut graph, 11, &pb_value_info_f32(i));
        }
        for &o in outputs {
            pb_bytes(&mut graph, 12, &pb_value_info_f32(o));
        }
        let mut opset = Vec::new();
        pb_int64(&mut opset, 2, 13);
        let mut model = Vec::new();
        pb_int64(&mut model, 1, 7); // ir_version = 7
        pb_bytes(&mut model, 7, &graph);
        pb_bytes(&mut model, 8, &opset);
        model
    }

    /// Build a genuine dense-head ONNX feature extractor:
    /// `input [1, 1, H, W]` -> `Conv(1->1, 3x3 Laplacian, pad=1)` -> `Relu` -> `scores [1, 1, H, W]`
    ///                      -> `Conv(1->4, 3x3 directional filters, pad=1)` -> `desc [1, 4, H, W]`
    fn build_dense_extractor_onnx() -> Vec<u8> {
        // Peak detector kernel: positive center, negative neighbors.
        let w_score = [
            0.0_f32, -0.25, 0.0, //
            -0.25, 1.0, -0.25, //
            0.0, -0.25, 0.0,
        ];
        // 4-channel directional descriptor filters (identity, dx, dy, diag).
        let w_desc = [
            // ch 0: local intensity
            0.0_f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, // ch 1: horizontal gradient
            0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, // ch 2: vertical gradient
            0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, // ch 3: diagonal gradient
            -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let init_ws = pb_tensor_f32("w_score", &[1, 1, 3, 3], &w_score);
        let init_wd = pb_tensor_f32("w_desc", &[4, 1, 3, 3], &w_desc);
        let pads = pb_attr_ints("pads", &[1, 1, 1, 1]);
        let n_conv_s = pb_node(
            "conv_s",
            "Conv",
            &["input", "w_score"],
            &["s_raw"],
            std::slice::from_ref(&pads),
        );
        let n_relu = pb_node("relu_s", "Relu", &["s_raw"], &["scores"], &[]);
        let n_conv_d = pb_node("conv_d", "Conv", &["input", "w_desc"], &["desc"], &[pads]);
        pb_model(
            &["input"],
            &["scores", "desc"],
            &[init_ws, init_wd],
            &[n_conv_s, n_relu, n_conv_d],
        )
    }

    /// Build a genuine LightGlue-style ONNX neural matcher:
    /// `desc0 [1, N, D]`, `desc1 [1, M, D]` -> `Transpose(desc1, [0, 2, 1])` -> `MatMul` -> `scores [1, N, M]`.
    fn build_neural_matcher_onnx() -> Vec<u8> {
        let perm = pb_attr_ints("perm", &[0, 2, 1]);
        let n_tr = pb_node("tr1", "Transpose", &["desc1"], &["desc1_t"], &[perm]);
        let n_mm = pb_node("mm", "MatMul", &["desc0", "desc1_t"], &["scores"], &[]);
        pb_model(&["desc0", "desc1"], &["scores"], &[], &[n_tr, n_mm])
    }

    #[test]
    fn coeus_dense_extractor_and_neural_matcher_execute_end_to_end() {
        let ext_bytes = build_dense_extractor_onnx();
        let cfg = CoeusExtractorConfig {
            input_format: CoeusInputFormat::GrayscaleF32,
            output_mode: CoeusOutputMode::DenseGrid {
                score_map_name: Some("scores".to_owned()),
                desc_map_name: Some("desc".to_owned()),
                cell_size: 1,
            },
            input_name: Some("input".to_owned()),
            pixel_scale: 1.0 / 255.0,
            max_dim: None,
            divisible_by: 1,
            score_threshold: 0.15,
            nms_radius: 2,
            max_keypoints: 64,
            border_margin: 2,
        };
        let mut extractor = CoeusFeatureExtractor::from_bytes(&ext_bytes, cfg).unwrap();
        assert_eq!(extractor.input_names(), &["input"]);

        // Image 0: three distinct bright peaks with asymmetric local gradients so descriptors differ.
        let (w, h) = (32u32, 32u32);
        let mut raw0 = vec![20u8; (w * h) as usize];
        let peaks = [
            (8usize, 8usize, 180u8, 40u8),
            (22, 10, 40, 180),
            (14, 22, 160, 160),
        ];
        for &(px, py, right_val, down_val) in &peaks {
            raw0[py * w as usize + px] = 240;
            raw0[py * w as usize + (px + 1)] = right_val;
            raw0[(py + 1) * w as usize + px] = down_val;
        }
        let img0 = GrayImage::from_raw(w, h, raw0).unwrap();

        // Image 1: translated by (+2, +1) pixels.
        let mut raw1 = vec![20u8; (w * h) as usize];
        for &(px, py, right_val, down_val) in &peaks {
            let nx = px + 2;
            let ny = py + 1;
            raw1[ny * w as usize + nx] = 240;
            raw1[ny * w as usize + (nx + 1)] = right_val;
            raw1[(ny + 1) * w as usize + nx] = down_val;
        }
        let img1 = GrayImage::from_raw(w, h, raw1).unwrap();

        // Run twice to exercise OnnxWorkspace reuse cleanly.
        let f0 = extractor.extract_gray(&img0, &FullFrame).unwrap();
        let f1 = extractor.extract_gray(&img1, &FullFrame).unwrap();
        assert_eq!(
            f0.len(),
            3,
            "expected 3 detected peaks in img0, got {}",
            f0.len()
        );
        assert_eq!(
            f1.len(),
            3,
            "expected 3 detected peaks in img1, got {}",
            f1.len()
        );
        for f in &f0 {
            let norm: f32 = f.descriptor.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-4,
                "descriptor not L2-normalized: {norm}"
            );
        }

        // Verify descriptor L2 matching recovers all 3 exact translated correspondences.
        let desc_matches = match_learned_descriptors(&f0, &f1, 0.25, 0.9);
        assert_eq!(desc_matches.len(), 3);
        for m in &desc_matches {
            let p0 = f0[m.query_idx].keypoint;
            let p1 = f1[m.train_idx].keypoint;
            assert!((p1.x - p0.x - 2.0).abs() < 1e-6);
            assert!((p1.y - p0.y - 1.0).abs() < 1e-6);
            let fm = m.to_feature_match();
            assert_eq!(fm.query_idx, m.query_idx);
            assert!(fm.distance < 20);
        }

        // Verify Coeus neural matcher executes the ONNX MatMul+Transpose graph via OnnxWorkspace.
        let matcher_bytes = build_neural_matcher_onnx();
        let mut matcher = CoeusFeatureMatcher::from_bytes(
            &matcher_bytes,
            CoeusMatcherConfig {
                min_score: 0.9,
                ..CoeusMatcherConfig::default()
            },
        )
        .unwrap();
        let nn_matches = matcher.match_features(&f0, (w, h), &f1, (w, h)).unwrap();
        assert_eq!(nn_matches.len(), 3);
        for m in &nn_matches {
            let p0 = f0[m.query_idx].keypoint;
            let p1 = f1[m.train_idx].keypoint;
            assert!((p1.x - p0.x - 2.0).abs() < 1e-6);
            assert!((p1.y - p0.y - 1.0).abs() < 1e-6);
            assert!(m.score > 0.99);
        }
    }

    #[test]
    fn coeus_error_paths_and_edge_cases() {
        assert!(
            CoeusFeatureExtractor::from_bytes(b"not-valid-onnx", CoeusExtractorConfig::default())
                .is_err()
        );
        assert!(
            CoeusFeatureMatcher::from_bytes(b"not-valid-onnx", CoeusMatcherConfig::default())
                .is_err()
        );

        let ext_bytes = build_dense_extractor_onnx();
        let mut ext =
            CoeusFeatureExtractor::from_bytes(&ext_bytes, CoeusExtractorConfig::default()).unwrap();
        let empty = GrayImage::try_new(0, 0).unwrap();
        assert!(ext.extract_gray(&empty, &FullFrame).unwrap().is_empty());

        assert!(match_learned_descriptors(&[], &[], 0.5, 0.8).is_empty());
    }

    #[test]
    fn coeus_superpoint_dustbin_and_sparse_decoders_work() {
        // Test SuperPoint [1, 65, 2, 2] dustbin softmax decoder on a 16x16 grid (cell=8).
        let (cell, gh, gw) = (8usize, 2usize, 2usize);
        let mut semi = vec![-10.0_f32; 65 * gh * gw];
        // Set dustbin channel 64 to 0 everywhere so non-peak pixels stay near 0 probability.
        for sp in 0..(gh * gw) {
            semi[64 * gh * gw + sp] = 0.0;
        }
        // Activate pixel (3, 5) in cell (0, 0) -> channel = 5*8 + 3 = 43.
        semi[43 * gh * gw] = 8.0;
        // Activate pixel (10, 12) => cell (1, 1), local (2, 4) -> channel = 4*8 + 2 = 34, sp = 3.
        semi[34 * gh * gw + 3] = 9.0;

        let mut desc = vec![0.0_f32; 4 * gh * gw];
        for c in 0..4 {
            for sp in 0..(gh * gw) {
                desc[c * gh * gw + sp] = (c + 1 + sp) as f32;
            }
        }
        let named = vec![
            ("semi".to_owned(), vec![1, 65, gh, gw], semi),
            ("desc".to_owned(), vec![1, 4, gh, gw], desc),
        ];
        let mut hm_buf = Vec::new();
        let feats = decode_dense_outputs(
            &named,
            None,
            None,
            cell,
            16,
            16,
            16,
            16,
            &FullFrame,
            0.5,
            2,
            0,
            0,
            &mut hm_buf,
        )
        .unwrap();
        assert_eq!(feats.len(), 2);
        let coords: Vec<(u32, u32)> = feats
            .iter()
            .map(|f| (f.keypoint.x.round() as u32, f.keypoint.y.round() as u32))
            .collect();
        assert!(coords.contains(&(3, 5)));
        assert!(coords.contains(&(10, 12)));

        // Test sparse-head [1, N, 2] + [1, N] + [1, N, D] decoder.
        let s_named = vec![
            (
                "keypoints".to_owned(),
                vec![1, 2, 2],
                vec![10.0, 20.0, 30.0, 40.0],
            ),
            ("scores".to_owned(), vec![1, 2], vec![0.9, 0.1]),
            (
                "descriptors".to_owned(),
                vec![1, 2, 2],
                vec![3.0, 4.0, 0.0, 5.0],
            ),
        ];
        let s_feats = decode_sparse_outputs(&s_named, None, None, None, 0.5).unwrap();
        assert_eq!(s_feats.len(), 1);
        assert!((s_feats[0].keypoint.x - 10.0).abs() < 1e-6);
        assert!((s_feats[0].descriptor[0] - 0.6).abs() < 1e-5);
        assert!((s_feats[0].descriptor[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn coeus_resize_half_pixel_alignment_strided_margin_and_truncation_safety() {
        // 1. Half-pixel center alignment on 2x downscale (64x64 -> 32x32):
        // A 2x2 bright block at original pixels [16..18, 24..26] has center (16.5, 24.5) in
        // original coordinates and projects to work pixel (8, 12). Inverse must yield (16.5, 24.5),
        // NOT (16.0, 24.0)!
        let ext_bytes = build_dense_extractor_onnx();
        let cfg = CoeusExtractorConfig {
            input_format: CoeusInputFormat::GrayscaleF32,
            output_mode: CoeusOutputMode::DenseGrid {
                score_map_name: Some("scores".to_owned()),
                desc_map_name: Some("desc".to_owned()),
                cell_size: 1,
            },
            input_name: Some("input".to_owned()),
            pixel_scale: 1.0 / 255.0,
            max_dim: Some(32),
            divisible_by: 1,
            score_threshold: 0.15,
            nms_radius: 2,
            max_keypoints: 16,
            border_margin: 2,
        };
        let mut ext = CoeusFeatureExtractor::from_bytes(&ext_bytes, cfg).unwrap();
        let mut raw = vec![20u8; 64 * 64];
        for dy in 0..2 {
            for dx in 0..2 {
                raw[(24 + dy) * 64 + (16 + dx)] = 240;
            }
        }
        let img = GrayImage::from_raw(64, 64, raw).unwrap();
        let feats = ext.extract_gray(&img, &FullFrame).unwrap();
        assert_eq!(feats.len(), 1);
        assert!(
            (feats[0].keypoint.x - 16.5).abs() < 1e-6 && (feats[0].keypoint.y - 24.5).abs() < 1e-6,
            "expected half-pixel center (16.5, 24.5), got ({}, {})",
            feats[0].keypoint.x,
            feats[0].keypoint.y
        );

        // 2. Strided [1, 1, H/8, W/8] heatmap with border_margin = 4 (working-image pixels) must
        // scale margin by stride (4 / 8 = 0) instead of discarding the entire 8x8 map.
        let mut score_map = vec![0.0_f32; 8 * 8];
        score_map[3 * 8 + 4] = 0.9;
        let desc_map = vec![1.0_f32; 4 * 8 * 8];
        let named = vec![
            ("scores".to_owned(), vec![1, 1, 8, 8], score_map),
            ("desc".to_owned(), vec![1, 4, 8, 8], desc_map),
        ];
        let mut hm_buf = Vec::new();
        let strided = decode_dense_outputs(
            &named,
            None,
            None,
            8,
            64,
            64,
            64,
            64,
            &FullFrame,
            0.5,
            1,
            4,
            0,
            &mut hm_buf,
        )
        .unwrap();
        assert_eq!(strided.len(), 1);
        assert!((strided[0].keypoint.x - 35.5).abs() < 1e-6);
        assert!((strided[0].keypoint.y - 27.5).abs() < 1e-6);

        // 3. Truncated dense descriptor buffer must return Err cleanly (no panic).
        let bad = vec![
            ("scores".to_owned(), vec![1, 1, 4, 4], vec![1.0; 16]),
            ("desc".to_owned(), vec![1, 4, 4, 4], vec![1.0; 8]), // too short!
        ];
        assert!(
            decode_dense_outputs(
                &bad,
                None,
                None,
                1,
                4,
                4,
                4,
                4,
                &FullFrame,
                0.5,
                0,
                0,
                0,
                &mut hm_buf,
            )
            .is_err()
        );

        // 4. Explicit missing name returns Err; 3-output ["kpts", "descs", "conf"] does not alias
        // descriptors as scores.
        let sp = vec![
            ("kpts".to_owned(), vec![1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]),
            ("descs".to_owned(), vec![1, 2, 2], vec![0.0, 1.0, 1.0, 0.0]),
            ("conf".to_owned(), vec![1, 2], vec![0.9, 0.1]),
        ];
        assert!(decode_sparse_outputs(&sp, Some("missing"), None, None, 0.0).is_err());
        let sp_out = decode_sparse_outputs(&sp, Some("kpts"), None, Some("descs"), 0.5).unwrap();
        assert_eq!(sp_out.len(), 1);
        assert!((sp_out[0].keypoint.score - 0.9).abs() < 1e-6);
    }

    #[test]
    fn coeus_matcher_decodes_dustbin_log_assignment_and_int64_k3_matches() {
        // 1. SuperGlue / LightGlue [1, N+1, M+1] dustbin log-assignment matrix:
        // Query 0 matches Train 1 strongly (log p = -0.05 => p = 0.951);
        // Query 1 prefers dustbin col 2 (log p = -0.02 vs -3.0) => MUST be rejected!
        let n = 2usize;
        let m = 2usize;
        let log_assign = vec![
            -4.0_f32, -0.05, -4.0, // q0: matches t1
            -3.0, -3.5, -0.02, // q1: unmatched (dustbin wins!)
            -0.02, -4.0, -0.1, // dustbin row: t0 unmatched (dustbin wins!)
        ];
        let m_dust = decode_score_matrix_matches(&[1, n + 1, m + 1], &log_assign, n, m, 0.5);
        assert_eq!(
            m_dust.len(),
            1,
            "dustbin-dominated keypoints must be rejected, got {m_dust:?}"
        );
        assert_eq!(m_dust[0].query_idx, 0);
        assert_eq!(m_dust[0].train_idx, 1);
        assert!((m_dust[0].score - (-0.05_f32).exp()).abs() < 1e-4);

        // 2. End-to-end Coeus ONNX matcher returning Int64 batched LightGlue `matches [K, 3]`
        // (`[batch_idx, q_idx, t_idx]`) + `scores [K]`.
        let pb_tensor_i64 = |name: &str, dims: &[i64], data: &[i64]| -> Vec<u8> {
            let mut t = Vec::new();
            for &d in dims {
                pb_int64(&mut t, 1, d);
            }
            pb_int64(&mut t, 2, 7); // TensorProto.INT64 = 7
            pb_str(&mut t, 8, name);
            let mut raw = Vec::with_capacity(data.len() * 8);
            for &v in data {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            pb_bytes(&mut t, 9, &raw);
            t
        };
        let pb_vi_i64 = |name: &str| -> Vec<u8> {
            let mut tensor_type = Vec::new();
            pb_int64(&mut tensor_type, 1, 7); // INT64
            let mut type_proto = Vec::new();
            pb_bytes(&mut type_proto, 1, &tensor_type);
            let mut vi = Vec::new();
            pb_str(&mut vi, 1, name);
            pb_bytes(&mut vi, 2, &type_proto);
            vi
        };
        // Graph: inputs `keypoints0`, `descriptors0` (testing alias resolution!), outputs
        // `matches` [2, 3] (batch 0 match (0, 1) and batch 1 match (1, 0) ignored) + `scores` [2].
        let init_m = pb_tensor_i64("m_const", &[2, 3], &[0, 0, 1, 1, 1, 0]);
        let init_s = pb_tensor_f32("s_const", &[2], &[0.92, 0.99]);
        let n_id_m = pb_node("id_m", "Identity", &["m_const"], &["matches"], &[]);
        let n_id_s = pb_node("id_s", "Identity", &["s_const"], &["scores"], &[]);
        let mut graph = Vec::new();
        pb_bytes(&mut graph, 1, &n_id_m);
        pb_bytes(&mut graph, 1, &n_id_s);
        pb_str(&mut graph, 2, "lg_k3_test");
        pb_bytes(&mut graph, 5, &init_m);
        pb_bytes(&mut graph, 5, &init_s);
        pb_bytes(&mut graph, 11, &pb_value_info_f32("keypoints0"));
        pb_bytes(&mut graph, 11, &pb_value_info_f32("descriptors0"));
        pb_bytes(&mut graph, 12, &pb_vi_i64("matches"));
        pb_bytes(&mut graph, 12, &pb_value_info_f32("scores"));
        let mut opset = Vec::new();
        pb_int64(&mut opset, 2, 13);
        let mut model_bytes = Vec::new();
        pb_int64(&mut model_bytes, 1, 7);
        pb_bytes(&mut model_bytes, 7, &graph);
        pb_bytes(&mut model_bytes, 8, &opset);

        let mut matcher =
            CoeusFeatureMatcher::from_bytes(&model_bytes, CoeusMatcherConfig::default()).unwrap();
        let mk = |x: f64| CoeusLearnedFeature {
            keypoint: Keypoint {
                x,
                y: x,
                score: 1.0,
                angle: 0.0,
                octave: 0,
            },
            descriptor: vec![1.0, 0.0],
        };
        let q = [mk(4.0), mk(8.0)];
        let t = [mk(5.0), mk(9.0)];
        let out = matcher.match_features(&q, (32, 32), &t, (32, 32)).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].query_idx, 0);
        assert_eq!(out[0].train_idx, 1);
        assert!((out[0].score - 0.92).abs() < 1e-5);
    }
}
