//! `AprilTag` `tag36h11` fiducial family: canonical 587-code dictionary, 6×6 bit sampling &
//! rotation-invariant Hamming decoding, dual-pass adaptive detector, renderer, and `IPPE`
//! dual-minimum 6-DOF pose estimation.

use crate::fiducial::{DetectedMarker, square_marker_corners_mm};
use aequitas::systems::si::quantities::Length;
use leto::Vector2;
use theia_calib::{homography_dlt, pnp_ippe};
use theia_core::{CameraModel, CameraPose, GrayImage, Reflect101};
use theia_features::corner_subpix;
use theia_imgproc::{
    adaptive_threshold_mean, connected_components, convex_hull, douglas_peucker, otsu_threshold,
    threshold_binary, warp_perspective_gray,
};

/// Canonical `AprilTag` `tag36h11` dictionary (587 36-bit codewords, row-major MSB-first,
/// minimum Hamming distance `11`, bit-exact with `cv2.aruco.DICT_APRILTAG_36h11`).
#[rustfmt::skip]
#[allow(clippy::unreadable_literal)]
pub const APRILTAG_36H11_CODES: [u64; 587] = [
    0x21A146BAB, 0x92D18FE9B, 0x7089014BB, 0x193979E27, 0x44153D3D7, 0x35CD5B8CF,
    0xA10BA56A0, 0x2B874A608, 0xB57FB8D44, 0x4E20B5A64, 0x61D897F2C, 0xAB3469FFC,
    0x594CA45C2, 0xFA1C2D2E2, 0x97C24B972, 0x75928624A, 0x1CAAFE99A, 0x3236DDC16,
    0x884E527D6, 0x5771A8C7E, 0xF52925B81, 0x2E59CC1A1, 0x7FA58AB31, 0xEB43384F9,
    0x3913D5345, 0xD79B1A3B5, 0x0DFBE768D, 0x5CD7A031D, 0xB9C8F7A4B, 0x46987E06B,
    0x6E0C5D527, 0x5BC567BB4, 0x1E6302BC2, 0x8AC7D046A, 0xA65FE2326, 0x5400EB616,
    0xF7A066836, 0x2DD0AFDF6, 0x3B9CB60B1, 0xAD6A1CAF9, 0x93B62EFB5, 0xBB210D93D,
    0xDEE55094B, 0xA0CD1479B, 0x2A23ABB27, 0x4F67F4B5F, 0x58A815818, 0x743427D64,
    0x1DEC40874, 0x892AB3A02, 0x38D5742EE, 0x0C43567A1, 0x5DB311CB1, 0xC957CA1F9,
    0xA22457823, 0x29ACE98F3, 0xCCC52C528, 0xDA8B3578C, 0xD5B4B9E36, 0xAC9CDD3CE,
    0xCBDAA8391, 0x1986256B1, 0xBAE6CC889, 0xDF91B10E5, 0xA1A9D5A75, 0x2B651AA9D,
    0x4D5C2E19D, 0x5B163736B, 0xF753D60A8, 0x5E84B37D2, 0xFCE43A9F2, 0xBB926D1A6,
    0xED8D236E5, 0x6AF846F37, 0xEA56A5138, 0x5D497146C, 0x470360ECA, 0x8C4BCD67A,
    0x295F3901E, 0xF6B577E97, 0x520602F5A, 0xB5119492E, 0x48E299AB7, 0xB79F5737A,
    0xA814C683E, 0x2DA900583, 0xD4ABA4797, 0x982A0E65C, 0xF480CCC15, 0x0B20EA732,
    0xA9506710A, 0x0486E2EE1, 0xB0A972615, 0xE73F3A257, 0x17E205B98, 0xEC9AB2B24,
    0xD9339E076, 0xEB8874F99, 0x9420A55CC, 0xE364FF992, 0x8A4CB8F0A, 0xF72AEE766,
    0x73CC6B569, 0xC99CA6A59, 0x366A0C535, 0x509E51943, 0xBA6D227D1, 0xD2ACF163B,
    0xD989FEF68, 0x641707BB2, 0xF9BD312AB, 0x77739C207, 0x68BF8D1BF, 0xDEDD84A6E,
    0x42EAEC49B, 0x302B68D53, 0x4EBB930CE, 0x439C5D9B5, 0xE1FC9228D, 0xF8A6A8D4A,
    0xB53902A18, 0xB163475EE, 0xAD2F5AF29, 0xAAB5DC850, 0xB3EC25786, 0x4799C4405,
    0x8BC68DC04, 0x702F15DDE, 0xB42293DA9, 0x1ACAD0382, 0x813363971, 0x0E692AD70,
    0x8AD05C5B9, 0x85E654C1B, 0x3D0AC2B3B, 0x4BBFA0552, 0x722DDE306, 0x369D1ACD2,
    0xA2D994E60, 0x5FAD9139D, 0x57535AE96, 0x5F5EF1D46, 0xEBC3E6ACC, 0x0A99C835D,
    0x5463E49A5, 0x25676893A, 0xABED37064, 0x59BDDED94, 0x64FA04C09, 0x250E44E75,
    0xE58A374BC, 0x24CAA5741, 0xE42CF6588, 0x6EA238538, 0xF75813025, 0x0CEB33BBD,
    0x786AE8670, 0xF0DE8C969, 0x26C81EFE6, 0x69F489086, 0x3FBF92A4D, 0xD6555A760,
    0x9CCAE236D, 0xB256C16A3, 0xD78AC7221, 0x2DC1FE262, 0xAF2051090, 0x932C08AFE,
    0x53FECA775, 0x5D292497A, 0x2F101A22B, 0xC6AD16B14, 0xD2ECA4B20, 0xA6FA603D4,
    0x3057C3B69, 0xE817B54D2, 0x40ABFC3E0, 0xF53AD16E7, 0x36F3A06E8, 0x27782E418,
    0x3E9062146, 0x01FD7AD4E, 0xC8765BC64, 0xAD3D8215F, 0x96317A27E, 0x05F813CA6,
    0x0E7ADC22E, 0xBF52C4A50, 0x724F6AE2E, 0x540FD7EA8, 0x9C962F741, 0x264042B01,
    0x197CB7754, 0x1F2BB850D, 0xC87D6C2AD, 0xDC8D2DEDE, 0xCB6B01738, 0xBE4210368,
    0xBB4622A77, 0x733226EF8, 0x4933ADE39, 0x1F1C896C7, 0x897665ABA, 0x92F46BA12,
    0x297981767, 0xAD702CF8D, 0x473198B90, 0xEC2E8E06B, 0x36A1D6980, 0xA5CE8650F,
    0x637870348, 0xF3AB41D46, 0xE6032A8B5, 0x4C11EEC73, 0x261DE50D6, 0x296616E32,
    0x37CFF1A0A, 0xC457847AB, 0x776E52FF9, 0x980819BB9, 0x50CB2B5D8, 0x8B6918063,
    0x12D9C2CE9, 0x158C2E738, 0x6B84015EA, 0x67695DB9F, 0x3E72745C1, 0x01CA1A571,
    0x22E7036F5, 0xD5DCEDAE1, 0x809532C5B, 0xF7E4E9D54, 0x59D84F9CB, 0xF42ED0851,
    0x5DB4A91FA, 0x0D58E5B1F, 0x69FB9FA43, 0x29BA51F60, 0x587C67427, 0xD8B9021ED,
    0xBB594449E, 0xAA231F35A, 0x0D95943F4, 0xDEC461257, 0x05A16930D, 0xE2512EB58,
    0xAB48E2DC0, 0x0CB68494F, 0x927A6B5B1, 0xBB90F3450, 0x632E8FAD0, 0xC2EEAF2A7,
    0x1EB2AF39D, 0x511548C52, 0x4693D5DE4, 0x888E9161D, 0x68836FF4F, 0x51BD2E441,
    0x7A0AC40E9, 0x8BB762B4A, 0x1CAF83A1A, 0xC2700BBBD, 0xFB2ED09AA, 0xF8520294E,
    0x7AA104CA6, 0x6A96D2BCB, 0x28F2EC75E, 0x607065EB4, 0x7AD9B3A8C, 0x3572D6CBF,
    0xD426EFB8F, 0x64EE4DBAA, 0x983D7A8F1, 0x8CA31F499, 0x025457B46, 0xD53AE4149,
    0x9D3C64396, 0x795332EE5, 0x70884D664, 0x1DD3528D8, 0xD8E51D246, 0xD6029CA38,
    0xD94AB610C, 0x766BB8880, 0xFD0C6B319, 0x3BFF8B9D1, 0xE786F4D4E, 0xD4E6B9B79,
    0xCFA8BB369, 0x20A4366C6, 0x5CEFB9536, 0x0F06B6605, 0xBB51D25E7, 0xF7E262641,
    0x81FDA9855, 0x2241DBC59, 0x56FB4B280, 0xEDA64C6D0, 0xCE7B080F4, 0x6192EE7E9,
    0x943FF5124, 0x88B3BEADF, 0x9B27E58D0, 0xBE0B45FD2, 0x69FB3A72A, 0x61383A832,
    0x6688639B3, 0x54D01C992, 0x90B10C02A, 0xF667FC6D1, 0x7ACD75813, 0x3ABD07F61,
    0x543012473, 0x067794D58, 0xA855B1201, 0x9CB4D7FDB, 0x31A193E6A, 0x3DA3B76D4,
    0x4153F1E04, 0x5544335B5, 0x92F61249D, 0x269A35F8A, 0x042677896, 0x9487CDC6F,
    0x4EA7E7D9C, 0x2E367345B, 0x3A5E8F304, 0x76D9FAA77, 0x64E4EA1DF, 0x12A7B434D,
    0x4973D9553, 0xCDB418975, 0x8BDA76D2E, 0xF54A4DEC8, 0x811616F8A, 0x4036F4E6B,
    0x2736282A6, 0xA413D229F, 0x901FE4C17, 0x9ABFCE56E, 0x2D325B9EF, 0xD9901F6A9,
    0x3AA64FADE, 0x65288D60B, 0x0A53E960B, 0xE9E09C3E4, 0x4D9B7863D, 0xD98BB4833,
    0x34B181ED7, 0x5B373F490, 0x8572B7B91, 0x2C5D056A4, 0xE4671296D, 0x2A08D6F78,
    0x452949C61, 0x2501EC5B7, 0xB8F54779C, 0xA3B7EA4B3, 0x443D6B9B4, 0xBE2DCB848,
    0xB51FC47EC, 0x6F38CF988, 0x90F2FE934, 0x07FD540AB, 0xEE53C3D08, 0xF7098EBCA,
    0x65467C309, 0xAE6FD797E, 0x8BC4739E9, 0x971930FE4, 0x9A752DF57, 0xBD47FE53E,
    0x6F1530928, 0x5DE1CC489, 0x111CE3DCD, 0xA4C7E157C, 0x552691112, 0x9D6511805,
    0x6663C1CB3, 0xBFC594002, 0x3A3500387, 0x76D4F679C, 0x446F2667B, 0x17AE59E97,
    0x36132D63E, 0x8E07492BF, 0x188ACDDF1, 0xED9052D02, 0x5B6BD01F5, 0x84A4D070E,
    0xC9B2A3AF4, 0xAB18852FC, 0x9DE918390, 0x3576EE9E0, 0xE8D00D210, 0x709B5A95C,
    0xA9022A314, 0xA03EA2B9C, 0x1E589EC5E, 0x74470EEDD, 0x36BD44159, 0xB7F8D2516,
    0xDCDE4BFA5, 0x9EDA99C30, 0x8FFB98A8B, 0x9AC777E71, 0x8D0A53CB3, 0xC9ED1DCED,
    0xC238535EA, 0xEE4AA6437, 0xCD8345A1E, 0x5A19E05AE, 0x96D780D25, 0xE2C885185,
    0xC5314F8DB, 0xA47C37EE1, 0x1D82C6F8C, 0x325C5C6C8, 0x5D9D1BAE0, 0x9549E075E,
    0x8A6845C15, 0xADF9F10FE, 0x95CEF30B0, 0x71933B20D, 0x1F0DE3A6F, 0x596F5BBA6,
    0xCD61D9F34, 0xA478AD328, 0xDADE4012F, 0xD15764370, 0x3A2BF5D22, 0x2303E348D,
    0x41B9BF9A9, 0x5A4E93EE3, 0x462B44512, 0x4E01719C1, 0x73A0D9137, 0x932B416DD,
    0xFF4B615A7, 0x2C880F1AC, 0x6F3BB6AA1, 0x476D21AE6, 0xF9C290688, 0x768111210,
    0x623458F55, 0xF31919E1F, 0xEF47A7DD1, 0xC6C777808, 0xEEC96F096, 0x9B3C9BDAF,
    0x6FD432573, 0x60E7D0AA9, 0x0651CDA34, 0xE2ACC04E7, 0x9460D1A22, 0x82B79B177,
    0x4EB189F4B, 0xCBF9C3B1E, 0x6F6C64841, 0xE54E50A2E, 0x632F30F23, 0xB3BB3DE6C,
    0x6331F5383, 0xBCA1DAFE5, 0xD1816CAB9, 0x0D8407ACA, 0x794E1D7E5, 0x92DE65442,
    0x651497949, 0x33F751712, 0x3C9CE9195, 0x7ECB81D7A, 0xEDE140178, 0xC09B0EE2C,
    0x14E61F774, 0x6D336649A, 0x865DD0880, 0xF7214BFB8, 0xD8B9C2E22, 0x99A70737F,
    0xC0ECF90C9, 0xBB8B26E01, 0x05678FCAC, 0x33B483834, 0xEB9D84B83, 0x7CA277EA2,
    0x02AF5F66B, 0x4A678C122, 0x121592BF3, 0xCC82B48C9, 0x77CBE90FC, 0x5EF7D7931,
    0x117947995, 0x344D5F970, 0xDF2F12E72, 0x114277B37, 0x0B8FA73D5, 0x36E16F423,
    0x057402B7E, 0xC342423A7, 0x758C34DAB, 0x67DC61614, 0x29B222068, 0x7101AF0FA,
    0x54D22BC75, 0x908BA3AF9, 0xEB68C9B51, 0x2605D442C, 0x6AB88B7F4, 0x207C7657D,
    0x377940D20, 0xAC2EB77B6, 0x3E87318EC, 0x47AFEA1AA, 0x46DE35B74, 0x48A36BA10,
    0xF0711536B, 0x963F87ED4, 0xD83AB9965, 0x7B2EB5A0F, 0xB6ADFAF32, 0x87E07A4EA,
    0x7B4518F4E, 0x9064A3738, 0x3C242CA12, 0x96B25C4A4, 0x8B01D83AC, 0xE51CCEB25,
    0x480F58DB0, 0xBAE295867, 0x89FC0FBA0, 0xDD06475E9, 0xF7FE46B4C, 0x43CEF026D,
    0x6393585A2, 0x87B404456, 0x4FA47CBEA, 0x7619F955A, 0x51B9A1330, 0x1533637C7,
    0x7587A972A, 0x60DE11622, 0x7D4CE68AE, 0xAF135E81C, 0x31C9B647C, 0xAC43D8155,
    0xD853E1CFB, 0x4FCDC5CF0, 0xEE696FD2D, 0xB71618475, 0xB9B4B8781, 0x328579505,
    0x95E947771, 0x9AA0302E2, 0xEC1828D17, 0xBC5079635, 0x8785C1B79, 0xD37AADB7A,
    0x817F02CE0, 0xFD63DFB0A, 0x510AC1AF2, 0x3D1EDF8D3, 0xF4B73A402, 0x37D789E9C,
    0x8F11C77CA, 0xC4BD036BE, 0x7DFA995C9, 0x7B14E8251, 0xCA070E7F4, 0x5C22DBCD5,
    0xA0DB726C8, 0x6B7776DE2, 0x80F58E748, 0xE1AC1FF4A, 0x1BBAEA85C, 0x26AC557FC,
    0xE5D1EF357, 0x1F29D4E10, 0x459FBB15B, 0xD4B049559, 0x6CB70ACF8, 0xF8617A518,
    0xC391DAC34, 0x51235E2CC, 0x74407C4FE, 0xDF1609A24, 0xCED27DC17,
];

const MASK_36: u64 = (1_u64 << 36) - 1;

/// Rotate a 6×6 bitmask (36-bit row-major MSB-first) 90° clockwise.
#[must_use]
pub fn rotate_6x6_cw(bits: u64) -> u64 {
    let mut out = 0_u64;
    for r in 0..6_u32 {
        for c in 0..6_u32 {
            let bit = (bits >> (35 - (r * 6 + c))) & 1;
            let nr = c;
            let nc = 5 - r;
            out |= bit << (35 - (nr * 6 + nc));
        }
    }
    out
}

/// Decode a sampled 6×6 binary codeword against the full 587-entry `AprilTag` `tag36h11` family,
/// allowing up to `max_hamming` bit errors (recommended `<= 3`; `tag36h11` has minimum distance `11`).
///
/// Returns `Some((id, cw_rotations_needed, hamming_errors))`.
#[must_use]
pub fn decode_apriltag_36h11(sampled: u64, max_hamming: u32) -> Option<(u32, usize, u32)> {
    let masked = sampled & MASK_36;
    let mut rots = [0_u64; 4];
    rots[0] = masked;
    rots[1] = rotate_6x6_cw(rots[0]);
    rots[2] = rotate_6x6_cw(rots[1]);
    rots[3] = rotate_6x6_cw(rots[2]);

    let mut best: Option<(u32, usize, u32)> = None;
    let mut tied = false;
    for (idx, &code) in APRILTAG_36H11_CODES.iter().enumerate() {
        for (rot, &rb) in rots.iter().enumerate() {
            let dist = (rb ^ code).count_ones();
            if dist <= max_hamming {
                match best {
                    None => {
                        best = Some((idx as u32, rot, dist));
                        tied = false;
                    }
                    Some((_, _, bd)) if dist < bd => {
                        best = Some((idx as u32, rot, dist));
                        tied = false;
                    }
                    Some((_, _, bd)) if dist == bd => {
                        tied = true;
                    }
                    _ => {}
                }
                if dist == 0 {
                    return best;
                }
            }
        }
    }
    if tied { None } else { best }
}

/// Sample an 8×8 grid (1-cell black border + 6×6 data payload) inside a rectified square patch.
///
/// Averages the inner 50% of each cell so perspective interpolation blur along cell borders does
/// not flip bits. Rejects patches whose 1-cell border contains white cells.
#[must_use]
pub fn sample_apriltag_bits_6x6(patch: &GrayImage, threshold: u8) -> Option<u64> {
    if patch.width() < 8 || patch.height() < 8 {
        return None;
    }
    let cell_w = f64::from(patch.width()) / 8.0;
    let cell_h = f64::from(patch.height()) / 8.0;
    let thr = f64::from(threshold);
    let mut bits = 0_u64;
    for r in 0..8_u32 {
        let y0 = ((f64::from(r) + 0.25) * cell_h).floor() as u32;
        let y1 = (((f64::from(r) + 0.75) * cell_h).ceil() as u32)
            .max(y0 + 1)
            .min(patch.height());
        for c in 0..8_u32 {
            let x0 = ((f64::from(c) + 0.25) * cell_w).floor() as u32;
            let x1 = (((f64::from(c) + 0.75) * cell_w).ceil() as u32)
                .max(x0 + 1)
                .min(patch.width());
            let mut sum = 0.0_f64;
            let mut count = 0_u32;
            for y in y0..y1 {
                for x in x0..x1 {
                    if let Some(px) = patch.pixel(x, y) {
                        sum += f64::from(px[0]);
                        count += 1;
                    }
                }
            }
            if count == 0 {
                return None;
            }
            let is_white = (sum / f64::from(count)) > thr;
            let is_border = r == 0 || r == 7 || c == 0 || c == 7;
            if is_border && is_white {
                return None;
            }
            if !is_border && is_white {
                let idx = (r - 1) * 6 + (c - 1);
                bits |= 1_u64 << (35 - idx);
            }
        }
    }
    Some(bits)
}

/// Render a canonical `AprilTag` `tag36h11` marker (`id in 0..587`) into a grayscale image.
///
/// The output has side `(8 + 2 * quiet_zone_cells) * cell_px` pixels (white quiet zone surrounding
/// the 1-cell black border and 6×6 payload).
#[must_use]
pub fn render_apriltag_36h11(id: u32, cell_px: u32, quiet_zone_cells: u32) -> Option<GrayImage> {
    let &code = APRILTAG_36H11_CODES.get(id as usize)?;
    if cell_px == 0 {
        return None;
    }
    let total_cells = 8_u32.checked_add(quiet_zone_cells.checked_mul(2)?)?;
    let side = total_cells.checked_mul(cell_px)?;
    let mut raw = vec![255_u8; (side as usize).checked_mul(side as usize)?];
    for r in 0..8_u32 {
        for c in 0..8_u32 {
            let is_border = r == 0 || r == 7 || c == 0 || c == 7;
            let is_white = if is_border {
                false
            } else {
                let idx = (r - 1) * 6 + (c - 1);
                ((code >> (35 - idx)) & 1) != 0
            };
            let val = if is_white { 255_u8 } else { 0_u8 };
            let y_base = (r + quiet_zone_cells) * cell_px;
            let x_base = (c + quiet_zone_cells) * cell_px;
            for dy in 0..cell_px {
                let row = ((y_base + dy) * side) as usize;
                for dx in 0..cell_px {
                    raw[row + (x_base + dx) as usize] = val;
                }
            }
        }
    }
    GrayImage::from_raw(side, side, raw).ok()
}

/// Extract and decode `AprilTag` `tag36h11` quads from an inverted foreground binary mask.
#[allow(clippy::too_many_lines)]
fn detect_apriltag_from_mask(
    img: &GrayImage,
    inv: &GrayImage,
    max_hamming: u32,
    found: &mut Vec<DetectedMarker>,
) {
    let (labels, props) = connected_components(inv);
    let w = img.width() as usize;
    let img_w = f64::from(img.width());
    let img_h = f64::from(img.height());
    for p in props {
        if p.area < 144 {
            continue;
        }
        let [min_x, min_y, max_x, max_y] = p.bbox;
        let mut pts = Vec::new();
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                if labels[y as usize * w + x as usize] == p.label
                    && (x == min_x
                        || x == max_x
                        || y == min_y
                        || y == max_y
                        || labels[y as usize * w + x as usize - 1] != p.label
                        || labels[y as usize * w + x as usize + 1] != p.label
                        || labels[(y as usize - 1) * w + x as usize] != p.label
                        || labels[(y as usize + 1) * w + x as usize] != p.label)
                {
                    pts.push([f64::from(x), f64::from(y)]);
                }
            }
        }
        if pts.len() < 4 {
            continue;
        }
        let mut hull = convex_hull(&pts);
        if hull.len() < 4 {
            continue;
        }
        let inv_h = 1.0 / hull.len() as f64;
        let cx: f64 = hull.iter().map(|q| q[0]).sum::<f64>() * inv_h;
        let cy: f64 = hull.iter().map(|q| q[1]).sum::<f64>() * inv_h;
        if let Some((start_idx, _)) = hull.iter().enumerate().max_by(|(_, a), (_, b)| {
            let da = (a[0] - cx).powi(2) + (a[1] - cy).powi(2);
            let db = (b[0] - cx).powi(2) + (b[1] - cy).powi(2);
            da.total_cmp(&db)
        }) {
            hull.rotate_left(start_idx);
        }
        let mut closed = hull;
        closed.push(closed[0]);
        let diag = f64::from(max_x - min_x).hypot(f64::from(max_y - min_y));
        let mut approx = Vec::new();
        for rel_eps in [0.04_f64, 0.06, 0.025] {
            let mut cand = douglas_peucker(&closed, (rel_eps * diag).max(1.5));
            if cand.len() > 1 {
                cand.pop();
            }
            if cand.len() == 4 {
                approx = cand;
                break;
            }
        }
        if approx.len() != 4 {
            continue;
        }
        let src_quad: Vec<Vector2<f64>> = approx.iter().map(|c| Vector2::new(c[0], c[1])).collect();
        let patch_sz = 64_u32;
        let last = f64::from(patch_sz - 1);
        let dst_quad = [
            Vector2::new(0.0, 0.0),
            Vector2::new(last, 0.0),
            Vector2::new(last, last),
            Vector2::new(0.0, last),
        ];
        let Some(h) = homography_dlt(&src_quad, &dst_quad) else {
            continue;
        };
        let patch = warp_perspective_gray::<Reflect101>(img, &h, patch_sz, patch_sz);
        let (mut p_min, mut p_max) = (255_u8, 0_u8);
        for &v in patch.as_raw() {
            p_min = p_min.min(v);
            p_max = p_max.max(v);
        }
        if p_max.saturating_sub(p_min) < 20 {
            continue;
        }
        let patch_thr = otsu_threshold(&patch);
        if let Some(bits) = sample_apriltag_bits_6x6(&patch, patch_thr)
            && let Some((id, rot, hamming_errors)) = decode_apriltag_36h11(bits, max_hamming)
        {
            let mut corners = [[0.0; 2]; 4];
            let shift = (4 - (rot % 4)) % 4;
            for i in 0..4 {
                corners[i] = approx[(i + shift) % 4];
            }
            let side_px = ((corners[1][0] - corners[0][0]).hypot(corners[1][1] - corners[0][1])
                + (corners[2][0] - corners[1][0]).hypot(corners[2][1] - corners[1][1]))
                * 0.5;
            let sub_r = ((side_px * 0.07).round() as isize).clamp(2, 4);
            let max_jump = (side_px * 0.08).clamp(1.5, 3.0);
            for corner in &mut corners {
                if corner[0] >= 2.0
                    && corner[1] >= 2.0
                    && corner[0] < img_w - 2.0
                    && corner[1] < img_h - 2.0
                {
                    let ref_c = corner_subpix(img, *corner, sub_r, 10);
                    let jump = (ref_c[0] - corner[0]).hypot(ref_c[1] - corner[1]);
                    if jump.is_finite() && jump <= max_jump {
                        *corner = ref_c;
                    }
                }
            }
            let center = [
                0.25 * (corners[0][0] + corners[1][0] + corners[2][0] + corners[3][0]),
                0.25 * (corners[0][1] + corners[1][1] + corners[2][1] + corners[3][1]),
            ];
            let dedup_r = (0.4 * side_px).max(6.0);
            let existing = found.iter_mut().find(|m| {
                let mc = [
                    0.25 * (m.corners[0][0] + m.corners[1][0] + m.corners[2][0] + m.corners[3][0]),
                    0.25 * (m.corners[0][1] + m.corners[1][1] + m.corners[2][1] + m.corners[3][1]),
                ];
                m.id == id && (mc[0] - center[0]).hypot(mc[1] - center[1]) < dedup_r
            });
            let cand = DetectedMarker {
                id,
                corners,
                hamming_errors,
            };
            if let Some(prev) = existing {
                if cand.hamming_errors < prev.hamming_errors {
                    *prev = cand;
                }
            } else {
                found.push(cand);
            }
        }
    }
}

/// Detect `AprilTag` `tag36h11` markers in a grayscale image via dual-pass adaptive mean + Otsu
/// thresholding, quad extraction, homography rectification, 6×6 bit decoding, and subpixel corner
/// refinement (`cv2.aruco.ArucoDetector(DICT_APRILTAG_36h11)` equivalent).
#[must_use]
pub fn detect_apriltag_36h11(img: &GrayImage, max_hamming: u32) -> Vec<DetectedMarker> {
    if img.width() < 20 || img.height() < 20 {
        return Vec::new();
    }
    let invert = |bin: &GrayImage| -> Option<GrayImage> {
        let inv_raw: Vec<u8> = bin
            .as_raw()
            .iter()
            .map(|&v| if v == 0 { 255 } else { 0 })
            .collect();
        GrayImage::from_raw(bin.width(), bin.height(), inv_raw).ok()
    };
    let mut found = Vec::new();
    let min_dim = (img.width().min(img.height()) as usize).max(20);
    let block = ((min_dim / 6) | 1).clamp(15, 51);
    let adapt_bin = adaptive_threshold_mean(img, block, 7.0);
    if let Some(inv_adapt) = invert(&adapt_bin) {
        detect_apriltag_from_mask(img, &inv_adapt, max_hamming, &mut found);
    }
    let thr = otsu_threshold(img);
    let otsu_bin = threshold_binary(img, thr);
    if let Some(inv_otsu) = invert(&otsu_bin) {
        detect_apriltag_from_mask(img, &inv_otsu, max_hamming, &mut found);
    }
    found.sort_by_key(|m| m.id);
    found
}

/// Estimate metric 6-DOF pose hypotheses of a detected `AprilTag` using dual-minimum `IPPE`.
///
/// Returns `1` or `2` `(pose, rms_px)` solutions sorted by ascending pixel reprojection RMS error
/// (in millimeter world units matching `square_marker_corners_mm(tag_size)`).
#[must_use]
pub fn estimate_apriltag_pose<C: CameraModel<f64>>(
    cam: &C,
    marker: &DetectedMarker,
    tag_size: Length<f64>,
) -> Vec<(CameraPose, f64)> {
    let world = square_marker_corners_mm(tag_size);
    let pixels: Vec<Vector2<f64>> = marker
        .corners
        .iter()
        .map(|&c| Vector2::new(c[0], c[1]))
        .collect();
    pnp_ippe(cam, &world, &pixels)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::Millimeter;
    use leto::Vector3;
    use theia_core::{Pinhole, so3_exp};

    #[test]
    fn tag36h11_rotation_hamming_and_bit_error_correction() {
        for &id in &[0_u32, 7, 42, 255, 586] {
            let code = APRILTAG_36H11_CODES[id as usize];
            assert_eq!(
                rotate_6x6_cw(rotate_6x6_cw(rotate_6x6_cw(rotate_6x6_cw(code)))),
                code
            );
            let mut rotated = code;
            for rot_cw in 0..4_usize {
                let (dec_id, dec_rot, err) = decode_apriltag_36h11(rotated, 2).unwrap();
                assert_eq!(dec_id, id);
                assert_eq!(err, 0);
                assert_eq!((rot_cw + dec_rot) % 4, 0);
                rotated = rotate_6x6_cw(rotated);
            }
            // Flip 2 bits: still uniquely decoded with exact hamming_errors == 2.
            let corrupted = code ^ (1_u64 << 5) ^ (1_u64 << 29);
            let (dec_id, dec_rot, err) = decode_apriltag_36h11(corrupted, 2).unwrap();
            assert_eq!((dec_id, dec_rot, err), (id, 0, 2));
            assert!(decode_apriltag_36h11(corrupted, 1).is_none());
        }
    }

    #[test]
    fn render_detect_perspective_gradient_and_ippe_pose_roundtrip() {
        // Render two distinct AprilTags (id=0 and id=586) side-by-side under a lighting gradient.
        let t0 = render_apriltag_36h11(0, 10, 2).unwrap();
        let t1 = render_apriltag_36h11(586, 10, 2).unwrap();
        let w = t0.width() + t1.width();
        let h = t0.height();
        let mut raw = vec![240_u8; (w * h) as usize];
        for y in 0..h {
            for x in 0..t0.width() {
                let grad = 0.45 + 0.55 * (f64::from(x) / f64::from(w));
                let v0 = f64::from(t0.pixel(x, y).unwrap()[0]) * grad;
                raw[(y * w + x) as usize] = v0.round().clamp(0.0, 255.0) as u8;
                let x2 = x + t0.width();
                let grad2 = 0.45 + 0.55 * (f64::from(x2) / f64::from(w));
                let v1 = f64::from(t1.pixel(x, y).unwrap()[0]) * grad2;
                raw[(y * w + x2) as usize] = v1.round().clamp(0.0, 255.0) as u8;
            }
        }
        let img = GrayImage::from_raw(w, h, raw).unwrap();
        let dets = detect_apriltag_36h11(&img, 2);
        assert_eq!(dets.len(), 2, "expected 2 AprilTags, got {dets:?}");
        assert_eq!(dets[0].id, 0);
        assert_eq!(dets[1].id, 586);
        assert_eq!(dets[0].hamming_errors, 0);
        assert_eq!(dets[1].hamming_errors, 0);
        // Verify TL/TR/BR/BL corner accuracy for tag 0 (starts at (20, 20), size 80x80).
        let exp0 = [[20.0, 20.0], [99.0, 20.0], [99.0, 99.0], [20.0, 99.0]];
        for (a, b) in dets[0].corners.iter().zip(exp0.iter()) {
            let err = (a[0] - b[0]).hypot(a[1] - b[1]);
            assert!(err < 1.5, "corner err {err} ({a:?} vs {b:?})");
        }

        // Metric IPPE pose round-trip on synthetic oblique AprilTag corners.
        let cam = Pinhole::try_new(800.0, 800.0, 320.0, 240.0).unwrap();
        let tag_size = Length::from_unit::<Millimeter>(60.0);
        let gt = CameraPose::new(
            so3_exp(Vector3::new(0.28, -0.34, 0.12)),
            Vector3::new(15.0, -10.0, 320.0),
        );
        let world = square_marker_corners_mm(tag_size);
        let mut corners = [[0.0; 2]; 4];
        for (i, &wpt) in world.iter().enumerate() {
            let p = cam.project(gt.transform_point(wpt)).unwrap();
            corners[i] = [p.x, p.y];
        }
        let synth = DetectedMarker {
            id: 42,
            corners,
            hamming_errors: 0,
        };
        let poses = estimate_apriltag_pose(&cam, &synth, tag_size);
        assert!(!poses.is_empty());
        assert!(poses[0].1 < 1e-6);
        assert!(poses[0].0.rotation_angle_rad(&gt) < 1e-6);
        assert!((poses[0].0.t - gt.t).norm() < 1e-4);

        // Tiny / empty images return empty cleanly.
        let tiny = GrayImage::from_raw(8, 8, vec![0; 64]).unwrap();
        assert!(detect_apriltag_36h11(&tiny, 2).is_empty());
        assert!(render_apriltag_36h11(587, 8, 1).is_none());
        assert!(render_apriltag_36h11(0, 0, 1).is_none());
    }
}
