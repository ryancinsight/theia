use super::{Point2, depth_index};
use tracing::info_span;

#[test]
fn depth_plane_crosses_coordinate_word_without_wrapping() {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let dims = info_span!("arrange").in_scope(|| (65536, 65537));
    // The last row starts exactly at 2^32. On a 32-bit host the plane
    // cannot exist and every address must be refused.
    let extent = 65536_u64 * 65537;
    for (x, y, address) in [
        (65535., 65535., (1_u64 << 32) - 1),
        (0., 65536., 1_u64 << 32),
        (1., 65536., (1_u64 << 32) + 1),
        (65535., 65536., extent - 1),
    ] {
        let point = Point2::new(x, y);
        let (full, short) = info_span!("act", x, y).in_scope(|| {
            (
                depth_index(
                    point,
                    dims,
                    dims,
                    usize::try_from(extent).unwrap_or(usize::MAX),
                ),
                depth_index(
                    point,
                    dims,
                    dims,
                    usize::try_from(extent - 1).unwrap_or(usize::MAX),
                ),
            )
        });
        let _assert = info_span!("assert").entered();
        assert_eq!(
            full,
            usize::try_from(extent)
                .ok()
                .map(|_| usize::try_from(address).expect("in plane"))
        );
        assert_eq!(short, None);
    }
}
