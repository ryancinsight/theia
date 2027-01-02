//! Keypoint detectors, local descriptors, matching, sparse/dense optical flow, and Kalman tracking.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::indexing_slicing
)]

#[cfg(feature = "coeus")]
pub mod coeus_learned;
pub mod corners;
pub mod descriptors;
pub mod flow;
pub mod matcher;
pub mod tracking;
pub mod vocab;

#[cfg(feature = "coeus")]
pub use coeus_learned::{
    CoeusExtractorConfig, CoeusFeatureExtractor, CoeusFeatureMatcher, CoeusInputFormat,
    CoeusKeypointNorm, CoeusLearnedFeature, CoeusMatch, CoeusMatcherConfig, CoeusOutputMode,
    match_learned_descriptors,
};
pub use corners::{
    Keypoint, corner_subpix, detect_fast9, detect_noble, harris_response, shi_tomasi_corners,
};
pub use descriptors::{
    DogSiftConfig, DogSiftWorkspace, OrbFeature, SiftFeature, extract_dog_sift,
    extract_dog_sift_with_workspace, extract_orb, extract_sift, hamming_distance,
    intensity_centroid_angle, l1_distance_128, root_sift_patch,
};
pub use flow::{
    DisConfig, FarnebackConfig, FloatPlane, Track, calc_optical_flow_dis,
    calc_optical_flow_farneback, calc_optical_flow_pyr_lk, dense_optical_flow_lk,
};
pub use matcher::{
    DescriptorMetric, ExhaustivePairs, ExplicitPairs, FeatureMatch, Hamming256, L1Sift128,
    PairSchedule, SequentialWindowPairs, filter_motion_coherent, generate_vocab_pairs,
    match_descriptors, match_image_pairs, match_orb, match_sift,
};
pub use tracking::KalmanFilter3D;
pub use vocab::{ImageCandidate, VocabIndex};

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use theia_core::{DeterministicRng, FullFrame, GrayImage};

    #[test]
    fn detectors_descriptors_matchers_and_dense_flow_smoke() {
        let (w, h) = (80u32, 64u32);
        let mut rng = DeterministicRng::new(101);
        let mut raw = vec![100u8; (w * h) as usize];
        for _ in 0..25 {
            let cx = 14 + rng.next_index((w - 28) as usize);
            let cy = 14 + rng.next_index((h - 28) as usize);
            let val = if rng.next_u64().is_multiple_of(2) {
                235u8
            } else {
                25u8
            };
            for dy in 0..6 {
                for dx in 0..6 {
                    raw[(cy + dy - 3) * w as usize + (cx + dx - 3)] = val;
                }
            }
        }
        let img = GrayImage::from_raw(w, h, raw).unwrap();
        let plane: Vec<f32> = img.as_raw().iter().map(|&v| f32::from(v)).collect();

        assert!(detect_noble(&plane[..10], w as usize, h as usize, 1.0, 8, &FullFrame).is_empty());
        assert!(!detect_noble(&plane, w as usize, h as usize, 10.0, 10, &FullFrame).is_empty());
        let h_map = harris_response(&img, 0.04, 1);
        assert_eq!(h_map.dimensions(), (w, h));
        let refined = corner_subpix(&img, [20.0, 20.0], 0, 5);
        assert!((refined[0] - 20.0).abs() < 1e-12 && (refined[1] - 20.0).abs() < 1e-12);
        assert!(
            root_sift_patch(&plane[..10], w as usize, h as usize, 20, 20)
                .iter()
                .all(|&b| b == 0)
        );
        let desc = root_sift_patch(&plane, w as usize, h as usize, 40, 32);
        assert_eq!(l1_distance_128(&desc, &desc), 0);
        let angle = intensity_centroid_angle(&GrayImage::try_new(0, 0).unwrap(), 0, 0, 5);
        assert!(angle.abs() < 1e-12);

        let orb = extract_orb(&img, 1, 20, 60, &FullFrame);
        assert!(!orb.is_empty());
        let d_orb: Vec<_> = orb.iter().map(|f| f.descriptor).collect();
        assert_eq!(hamming_distance(&d_orb[0], &d_orb[0]), 0);
        let m_orb = match_orb(&d_orb, &d_orb, 64, 0.8);
        assert!(!m_orb.is_empty());
        assert!(match_orb(&d_orb, &[], u32::MAX, 2.0).is_empty());

        let sift = extract_sift(&img, 1, 10.0, &FullFrame);
        assert!(!sift.is_empty());
        let d_sift: Vec<_> = sift.iter().map(|f| f.descriptor).collect();
        let m_sift = match_sift(&d_sift, &d_sift, 500, 0.8);
        assert!(!m_sift.is_empty());
        assert!(match_sift(&d_sift, &[], u32::MAX, 2.0).is_empty());

        let pts: Vec<_> = orb.iter().map(|f| [f.keypoint.x, f.keypoint.y]).collect();
        let bad = vec![FeatureMatch {
            query_idx: 9999,
            train_idx: 9999,
            distance: 0,
        }];
        assert!(filter_motion_coherent(&bad, &pts, &pts, 30.0, 2).is_empty());

        let flow = dense_optical_flow_lk(&img, &img, 2);
        assert_eq!(flow.len(), (w * h) as usize);
        assert!(flow.iter().all(|&[u, v]| u.abs() < 1e-6 && v.abs() < 1e-6));
    }
}
