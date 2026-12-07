//! Minimal EXIF edits for export (docs/security.md T7).
//!
//! Only two operations, both in place on a raw EXIF (TIFF-structured) chunk:
//! - reset Orientation to 1, because decoded pixels are already upright;
//! - wipe GPS: every GPS value (inline or pointed-to) is zeroed and the GPS IFD is
//!   emptied, so no location bytes survive in the file.
//!
//! Untrusted input: every offset is bounds-checked; malformed chunks are left as
//! they are and reported, never panicked on.

use image::metadata::Orientation;

const GPS_IFD_POINTER: u16 = 0x8825;

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

struct Tiff<'a> {
    b: &'a mut [u8],
    e: Endian,
}

impl Tiff<'_> {
    fn u16(&self, at: usize) -> Option<u16> {
        let s: [u8; 2] = self.b.get(at..at.checked_add(2)?)?.try_into().ok()?;
        Some(match self.e {
            Endian::Little => u16::from_le_bytes(s),
            Endian::Big => u16::from_be_bytes(s),
        })
    }
    fn u32(&self, at: usize) -> Option<u32> {
        let s: [u8; 4] = self.b.get(at..at.checked_add(4)?)?.try_into().ok()?;
        Some(match self.e {
            Endian::Little => u32::from_le_bytes(s),
            Endian::Big => u32::from_be_bytes(s),
        })
    }
    fn zero(&mut self, at: usize, len: usize) -> Option<()> {
        self.b.get_mut(at..at.checked_add(len)?)?.fill(0);
        Some(())
    }
}

/// Bytes per value for each TIFF field type (1..=13); unknown types → None.
fn type_size(t: u16) -> Option<usize> {
    Some(match t {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 => 8,
        _ => return None,
    })
}

/// Skip an optional "Exif\0\0" prefix; return the TIFF part.
fn tiff_part(chunk: &mut [u8]) -> &mut [u8] {
    if chunk.starts_with(b"Exif\0\0") {
        &mut chunk[6..]
    } else {
        chunk
    }
}

fn open(chunk: &mut [u8]) -> Option<Tiff<'_>> {
    let b = tiff_part(chunk);
    let e = match b.get(0..2)? {
        b"II" => Endian::Little,
        b"MM" => Endian::Big,
        _ => return None,
    };
    let t = Tiff { b, e };
    (t.u16(2)? == 42).then_some(t)
}

/// Set Orientation to 1 (upright). Returns false if the chunk had no valid tag.
pub fn reset_orientation(chunk: &mut [u8]) -> bool {
    Orientation::remove_from_exif_chunk(tiff_part(chunk)).is_some()
}

/// Outcome of [`strip_gps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpsStrip {
    /// No GPS IFD present.
    NoGps,
    /// GPS values zeroed and the IFD emptied.
    Stripped,
    /// The chunk is malformed; caller should drop EXIF entirely to be safe.
    Malformed,
}

/// Wipe all GPS data in place.
pub fn strip_gps(chunk: &mut [u8]) -> GpsStrip {
    let Some(mut t) = open(chunk) else {
        return GpsStrip::Malformed;
    };
    match strip_inner(&mut t) {
        Some(true) => GpsStrip::Stripped,
        Some(false) => GpsStrip::NoGps,
        None => GpsStrip::Malformed,
    }
}

fn strip_inner(t: &mut Tiff<'_>) -> Option<bool> {
    let ifd0 = t.u32(4)? as usize;
    let n0 = usize::from(t.u16(ifd0)?);
    let mut gps = None;
    for i in 0..n0 {
        let e = ifd0 + 2 + i * 12;
        if t.u16(e)? == GPS_IFD_POINTER {
            gps = Some(t.u32(e + 8)? as usize);
        }
    }
    let Some(g) = gps else { return Some(false) };
    let n = usize::from(t.u16(g)?);
    // Validate every entry before touching anything.
    let mut wipes = Vec::with_capacity(n);
    for i in 0..n {
        let e = g + 2 + i * 12;
        let ty = t.u16(e + 2)?;
        let count = t.u32(e + 4)? as usize;
        let size = type_size(ty).unwrap_or(1).checked_mul(count)?;
        if size > 4 {
            let off = t.u32(e + 8)? as usize;
            t.b.get(off..off.checked_add(size)?)?;
            wipes.push((off, size));
        }
    }
    let table = n * 12;
    t.b.get(g + 2..g + 2 + table)?;
    // Nothing we zero may overlap the TIFF header or IFD0 (which holds the GPS
    // pointer): a crafted chunk could otherwise make the strip corrupt the
    // structure around it. Well-formed EXIF never overlaps; treat it as
    // malformed, so the caller drops EXIF entirely.
    let protected = [(0, 8), (ifd0, 2 + n0 * 12 + 4)];
    let overlaps = |(a, alen): (usize, usize)| {
        protected
            .iter()
            .any(|&(b, blen)| a < b.saturating_add(blen) && b < a.saturating_add(alen))
    };
    if overlaps((g, 2 + table)) || wipes.iter().any(|&w| overlaps(w)) {
        return None;
    }
    for (off, size) in wipes {
        t.zero(off, size)?;
    }
    t.zero(g + 2, table)?;
    // Entry count 0; next-IFD offset (after the old table) left as it was.
    t.zero(g, 2)?;
    Some(true)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Little-endian EXIF: IFD0 with Orientation=6 and a GPS pointer; GPS IFD with
    /// GPSLatitudeRef "N" (inline) and GPSLatitude (3 rationals, out of line).
    pub(crate) fn sample() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"II");
        b.extend_from_slice(&42u16.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at 8
        // IFD0: 2 entries
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&0x0112u16.to_le_bytes()); // Orientation
        b.extend_from_slice(&3u16.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&6u32.to_le_bytes());
        b.extend_from_slice(&GPS_IFD_POINTER.to_le_bytes());
        b.extend_from_slice(&4u16.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        let gps_at = 8 + 2 + 2 * 12 + 4;
        b.extend_from_slice(&(gps_at as u32).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes()); // next IFD
        assert_eq!(b.len(), gps_at);
        // GPS IFD: 2 entries
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes()); // GPSLatitudeRef
        b.extend_from_slice(&2u16.to_le_bytes()); // ASCII
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(b"N\0\0\0");
        b.extend_from_slice(&2u16.to_le_bytes()); // GPSLatitude
        b.extend_from_slice(&5u16.to_le_bytes()); // RATIONAL
        b.extend_from_slice(&3u32.to_le_bytes());
        let data_at = gps_at + 2 + 2 * 12 + 4;
        b.extend_from_slice(&(data_at as u32).to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        for v in [52u32, 1, 31, 1, 4512, 100] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    #[test]
    fn strips_gps_values_and_entries() {
        let mut b = sample();
        assert_eq!(strip_gps(&mut b), GpsStrip::Stripped);
        // No latitude bytes left anywhere.
        let lat = 4512u32.to_le_bytes();
        assert!(!b.windows(4).any(|w| w == lat), "latitude survived");
        assert!(!b.windows(2).any(|w| w == b"N\0"), "lat ref survived");
        // Orientation untouched by GPS stripping.
        assert_eq!(Orientation::from_exif_chunk(&b), Orientation::from_exif(6));
        // Idempotent: second pass sees an empty GPS IFD.
        assert_eq!(strip_gps(&mut b), GpsStrip::Stripped);
    }

    #[test]
    fn resets_orientation() {
        let mut b = sample();
        assert!(reset_orientation(&mut b));
        assert_eq!(
            Orientation::from_exif_chunk(&b),
            Some(Orientation::NoTransforms)
        );
    }

    #[test]
    fn no_gps_and_prefix_handled() {
        let mut b = sample();
        b[8 + 2 + 12..8 + 2 + 14].copy_from_slice(&0x0131u16.to_le_bytes()); // not GPS
        assert_eq!(strip_gps(&mut b), GpsStrip::NoGps);
        let mut p = [b"Exif\0\0".as_slice(), &sample()].concat();
        assert_eq!(strip_gps(&mut p), GpsStrip::Stripped);
    }

    #[test]
    fn gps_data_overlapping_header_or_ifd0_is_malformed() {
        // Found by the mutation test: an out-of-line GPS value pointing at the
        // header (or IFD0) got zeroed, leaving a chunk with a broken structure.
        let gps_at = 8 + 2 + 2 * 12 + 4;
        let value_offset_field = gps_at + 2 + 12 + 8; // GPSLatitude's offset
        for target in [0u32, 4, 10, 20] {
            let mut b = sample();
            b[value_offset_field..value_offset_field + 4].copy_from_slice(&target.to_le_bytes());
            let before = b.clone();
            assert_eq!(strip_gps(&mut b), GpsStrip::Malformed, "offset {target}");
            assert_eq!(b, before);
        }
        // GPS IFD pointer aimed at IFD0 itself.
        let mut b = sample();
        b[8 + 2 + 12 + 8..8 + 2 + 12 + 12].copy_from_slice(&8u32.to_le_bytes());
        assert_eq!(strip_gps(&mut b), GpsStrip::Malformed);
    }

    #[test]
    fn malformed_chunks_never_panic_or_half_strip() {
        let full = sample();
        // The GPS data sits at the end, so any truncation fails validation and
        // nothing is modified (validate-then-write).
        for cut in 0..full.len() {
            let mut b = full[..cut].to_vec();
            let before = b.clone();
            assert_ne!(strip_gps(&mut b), GpsStrip::Stripped, "cut {cut}");
            assert_eq!(b, before, "cut {cut}: modified a chunk it rejected");
            let _ = reset_orientation(&mut b);
        }
        // Any single corrupted byte: no panic.
        for i in 0..full.len() {
            for v in [0x00, 0xFF] {
                let mut m = full.clone();
                m[i] = v;
                let _ = strip_gps(&mut m);
                let _ = reset_orientation(&mut m);
            }
        }
    }
}
