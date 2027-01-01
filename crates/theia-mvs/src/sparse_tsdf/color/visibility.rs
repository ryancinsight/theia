//! Visibility common to vertex color and both texture kernels.
use super::{CameraModel, ColorView, Vector3};
use leto::Point2;

impl<C: CameraModel<f64>> ColorView<'_, C> {
    /// Return the continuous RGB projection and unsquared viewing cosine.
    /// Each consumer retains its own sampling and weighting rule.
    #[inline]
    pub(crate) fn visible_projection(
        &self,
        world: Vector3<f64>,
        normal: Option<Vector3<f64>>,
        min_cos: f64,
        depth_tol: f64,
    ) -> Option<(Point2<f64>, f64)> {
        let camera = self.pose.transform_point(world);
        if !camera.z.is_finite() || camera.z <= 1e-3 {
            return None;
        }
        let cosine = if let Some(n) = normal {
            let direction = self.pose.center() - world;
            let distance = direction.norm();
            if !distance.is_finite() || distance <= 1e-6 {
                return None;
            }
            let cosine = n.dot(direction * (1. / distance));
            if !cosine.is_finite() || cosine < min_cos {
                return None;
            }
            cosine
        } else {
            1.
        };
        let uv = self.cam.project(camera)?;
        let dims = self.rgb.dimensions();
        if !uv.x.is_finite() || !uv.y.is_finite() || dims.0 == 0 || dims.1 == 0 {
            return None;
        }
        if let Some(depth) = self.depth {
            let index = depth_index(uv, dims, self.depth_dims, depth.len())?;
            let observed = f64::from(*depth.get(index)?);
            if !observed.is_finite()
                || observed <= 0.
                || depth_tol.is_nan()
                || (camera.z - observed).abs() > depth_tol
            {
                return None;
            }
        }
        Some((uv, cosine))
    }
}

/// Scale then round (ties away from zero) and clamp to the depth plane.
/// For x < w and y < h, y*w+x < h*w. Checking the full extent in usize
/// proves the row offset fits, even when it exceeds the u32 coordinate range.
#[inline]
fn depth_index(
    uv: Point2<f64>,
    (fw, fh): (u32, u32),
    (dw, dh): (u32, u32),
    len: usize,
) -> Option<usize> {
    let width = dw as usize;
    if dw == 0 || dh == 0 || width.checked_mul(dh as usize)? > len {
        return None;
    }
    let nearest = |coord: f64, full: u32, depth: u32| {
        ((coord / f64::from(full)) * f64::from(depth))
            .round()
            .clamp(0., f64::from(depth - 1)) as usize
    };
    let x = nearest(uv.x, fw, dw);
    let y = nearest(uv.y, fh, dh);
    Some(y * width + x)
}

#[cfg(test)]
mod tests;
