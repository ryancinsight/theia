//! Connectivity validation and area-weighted shading on borrowed Gaia geometry.
use gaia::{IndexedMesh, domain::geometry::triangle_cross};
use leto::Vector3;
use theia_core::{Result, TheiaError};

fn validate_vertices(mesh: &IndexedMesh<f64>) -> Result<()> {
    let count = mesh.vertices.len();
    if mesh
        .faces
        .iter()
        .any(|face| face.vertices.iter().any(|id| id.as_usize() >= count))
    {
        return Err(TheiaError::Numerical(
            "mesh face vertex index out of bounds",
        ));
    }
    Ok(())
}

/// Gaia's triangle predicate rejects unreliable directions relative to edge
/// scale. A common scale s multiplies every area contribution by s², which
/// cancels when normalizing the sum. Keep the stored normal on cancellation,
/// matching Gaia's area weighting for OBJ export.
pub(super) fn shading_normals(mesh: &IndexedMesh<f64>) -> Result<Vec<Vector3<f64>>> {
    let mut sums = super::workspace::filled(mesh.vertices.len(), Vector3::zeros())?;
    for face in mesh.faces.iter() {
        let [a, b, c] = face.vertices.map(|id| mesh.vertices.position(id));
        if let Some((cross, _)) = triangle_cross(a, b, c) {
            for id in face.vertices {
                sums[id.as_usize()] += cross;
            }
        }
    }
    for (sum, (_, vertex)) in sums.iter_mut().zip(mesh.vertices.iter()) {
        let length = sum.norm();
        *sum = if length > 0. && length.is_finite() {
            *sum / length
        } else {
            vertex.normal
        };
    }
    Ok(sums)
}

pub(super) fn validate(mesh: &IndexedMesh<f64>, layout: &gaia::UvAtlasLayout) -> Result<()> {
    if layout.face_uvs.len() != mesh.faces.len() {
        return Err(TheiaError::Numerical(
            "UV layout face count does not match mesh face count",
        ));
    }
    if layout
        .face_uvs
        .iter()
        .any(|f| f.iter().any(|&ti| ti >= layout.uvs.len()))
    {
        return Err(TheiaError::Numerical(
            "UV layout face_uvs index out of bounds for layout.uvs",
        ));
    }
    validate_vertices(mesh)
}
