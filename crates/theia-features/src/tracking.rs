//! This adapter starts after metric reconstruction. Pixels and camera rays are
//! not metric points. Each feature owns an independent observation schedule.

pub use horae::time::Instant;
use tyche_core::uncertainty::kalman::si::{Filter, observation_variance};
pub use tyche_core::uncertainty::kalman::{
    KalmanError,
    si::{AxisCovariance, Config, Length, Motion, Position},
};

/// A metric feature with a prior at the supplied capture instant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KalmanFilter3D {
    filter: Filter<f64, 3>,
    timestamp: Instant<f64>,
}

impl KalmanFilter3D {
    /// Initialize at the prior's instant. Subsequent captures must be later.
    ///
    /// # Errors
    /// Rejects an invalid initial state or covariance.
    pub fn try_new(
        initial: Motion<f64, 3>,
        config: Config<f64>,
        timestamp: Instant<f64>,
    ) -> Result<Self, KalmanError> {
        Ok(Self {
            filter: Filter::try_new(initial, config)?,
            timestamp,
        })
    }

    /// Update one reconstructed point. A failed capture is safe to retry.
    ///
    /// # Errors
    /// Rejects non-increasing time, invalid sigma, invalid coordinates or arithmetic failure.
    ///
    /// ```compile_fail,E0308
    /// use theia_features::tracking::*;
    /// use tyche_core::uncertainty::kalman::si::Time;
    /// fn bad(track: &mut KalmanFilter3D, p: [Position<f64>;3], s: Length<f64>, dt: Time<f64>) {
    ///     let _ = track.update(p, s, dt);
    /// }
    /// ```
    pub fn update(
        &mut self,
        point: [Position<f64>; 3],
        sigma: Length<f64>,
        timestamp: Instant<f64>,
    ) -> Result<Motion<f64, 3>, KalmanError> {
        let dt = timestamp
            .duration_since(self.timestamp)
            .map_err(|_| KalmanError::InvalidStep)?;
        self.filter
            .step(dt.into_time(), point, observation_variance(sigma)?)?;
        self.timestamp = timestamp;
        Ok(self.filter.motion())
    }

    /// Last successfully committed instant.
    #[must_use]
    pub fn timestamp(&self) -> Instant<f64> {
        self.timestamp
    }

    /// Current metric estimate.
    #[must_use]
    pub fn motion(&self) -> Motion<f64, 3> {
        self.filter.motion()
    }

    /// Common within-feature axis block.
    #[must_use]
    pub fn covariance(&self) -> AxisCovariance<f64> {
        self.filter.covariance()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tyche_core::uncertainty::kalman::si::{
        AccelerationVariance, Area, Time, Velocity, VelocityVariance,
    };

    #[test]
    fn shifted_capture_epoch_and_failed_frame_retry() {
        let at = |t| Instant::new(Time::from_base(t)).expect("finite");
        let config = Config::try_new(
            AccelerationVariance::from_base(0.01),
            Area::from_base(1.0),
            VelocityVariance::from_base(1.0),
        )
        .expect("config");
        let mut track = KalmanFilter3D::try_new(
            Motion {
                position: [Position::from_base(0.0); 3],
                velocity: [Velocity::from_base(0.0); 3],
            },
            config,
            at(-2.0),
        )
        .expect("prior");
        let before = track;
        let point = [Position::from_base(2.0); 3];
        let sigma = Length::from_base(0.5);
        for time in [-2.0, -3.0] {
            assert_eq!(
                track.update(point, sigma, at(time)),
                Err(KalmanError::InvalidStep)
            );
        }
        for noise in [-1.0, f64::NAN, f64::MAX, f64::MIN_POSITIVE] {
            assert!(
                track
                    .update(point, Length::from_base(noise), at(-1.5))
                    .is_err()
            );
        }
        assert!(
            track
                .update([Position::from_base(f64::NAN); 3], sigma, at(-1.5))
                .is_err()
        );
        assert_eq!(track, before);
        let motion = track.update(point, sigma, at(-1.5)).expect("retry");
        assert_eq!(track.timestamp(), at(-1.5));
        assert!((motion.position[0].into_base() - 1.666_701_385_272_367_6).abs() < 1e-14);
    }
}
