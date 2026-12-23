//! The photo's AI masks from scene analysis, for layer masks (#91): Skin and
//! the face parts from face parsing (#103, #152), Subject and Background from
//! the matte (#104).

use crate::cache::Entry;
use crate::face::FaceDetections;
use crate::landmarks::FaceLandmarks;
use crate::matte::{Matte, matte_mask, people_only};
use crate::parsing::{FaceParsing, Region, SKIN, kept_faces, region_mask};
use crate::pose::{Poses, VISIBLE};
use evita_core::mask::Frame;
use evita_core::{AiMasks, AiSource};
use std::sync::OnceLock;

/// Cached analysis results for one photo, as layer-mask sources.
#[derive(Debug, Clone, Default)]
pub struct VisionMasks {
    pub parsing: Option<Entry<FaceParsing>>,
    /// When set, faces the landmarker scores below `min_presence` are left
    /// out of the skin mask.
    pub landmarks: Option<FaceLandmarks>,
    pub min_presence: f32,
    pub matte: Option<Entry<Matte>>,
    /// Faces and poses for "people only" (#131).
    pub faces: Option<FaceDetections>,
    pub poses: Option<Poses>,
    /// The matte with only its people, made on first use.
    pub(crate) people: OnceLock<Option<Entry<Matte>>>,
}

impl VisionMasks {
    /// The matte keeping only regions with a face or pose points in them,
    /// or the whole matte when there are none to go by.
    fn people_matte(&self) -> Option<&Entry<Matte>> {
        let matte = self.matte.as_ref()?;
        self.people
            .get_or_init(|| {
                let faces: Vec<_> = self
                    .faces
                    .as_ref()
                    .map(|d| {
                        crate::people::people(d, matte.meta.width, matte.meta.height)
                            .into_iter()
                            .map(|(f, _)| f)
                            .collect()
                    })
                    .unwrap_or_default();
                let points: Vec<Vec<[f32; 2]>> = self
                    .poses
                    .iter()
                    .flat_map(|p| &p.people)
                    .map(|p| {
                        p.points[..17]
                            .iter()
                            .filter(|q| q[2] >= VISIBLE)
                            .map(|q| [q[0], q[1]])
                            .collect()
                    })
                    .collect();
                people_only(matte, &faces, &points)
            })
            .as_ref()
            .or(Some(matte))
    }
}

impl VisionMasks {
    /// Facial skin for sizing the blemish brush's search
    /// ([`crate::parsing::blemish_area`]), `None` without a usable face parse.
    pub fn blemish_area(&self, frame: Frame) -> Option<Vec<f32>> {
        if !self.has(AiSource::Skin) {
            return None;
        }
        Some(crate::parsing::blemish_area(
            self.parsing.as_ref()?,
            self.landmarks.as_ref(),
            self.min_presence,
            frame,
        ))
    }

    /// Where the blemish brush never heals
    /// ([`crate::parsing::blemish_keep_out`]), `None` without a usable face
    /// parse.
    pub fn blemish_keep_out(&self, frame: Frame) -> Option<Vec<f32>> {
        if !self.has(AiSource::Skin) {
            return None;
        }
        Some(crate::parsing::blemish_keep_out(
            self.parsing.as_ref()?,
            self.landmarks.as_ref(),
            self.min_presence,
            frame,
        ))
    }
}

impl AiMasks for VisionMasks {
    fn raster_people(&self, source: AiSource, frame: Frame) -> Option<Vec<f32>> {
        if !self.has(source) {
            return None;
        }
        match source {
            AiSource::Subject => Some(matte_mask(self.people_matte()?, frame)),
            AiSource::Background => {
                let mut m = matte_mask(self.people_matte()?, frame);
                for v in &mut m {
                    *v = 1.0 - *v;
                }
                Some(m)
            }
            _ => self.raster(source, frame),
        }
    }

    fn has(&self, source: AiSource) -> bool {
        if source.is_face_part() {
            self.parsing.as_ref().is_some_and(|p| {
                kept_faces(p, self.landmarks.as_ref(), self.min_presence)
                    .next()
                    .is_some()
            })
        } else {
            self.matte.as_ref().is_some_and(|m| !m.planes.is_empty())
        }
    }

    fn raster(&self, source: AiSource, frame: Frame) -> Option<Vec<f32>> {
        if !self.has(source) {
            return None;
        }
        Some(match source {
            AiSource::Subject => matte_mask(self.matte.as_ref()?, frame),
            AiSource::Background => {
                let mut m = matte_mask(self.matte.as_ref()?, frame);
                for v in &mut m {
                    *v = 1.0 - *v;
                }
                m
            }
            part => region_mask(
                self.parsing.as_ref()?,
                self.landmarks.as_ref(),
                self.min_presence,
                regions(part),
                frame,
            ),
        })
    }
}

/// The parsing regions behind a face-part source (#152).
pub fn regions(source: AiSource) -> &'static [Region] {
    match source {
        AiSource::Skin => SKIN,
        AiSource::Brows => &[Region::Brows],
        AiSource::Eyes => &[Region::Eyes],
        AiSource::Lips => &[Region::Lips],
        AiSource::Mouth => &[Region::Mouth],
        AiSource::Hair => &[Region::Hair],
        AiSource::Subject | AiSource::Background => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::Rect;
    use crate::mask::MaskPlane;

    #[test]
    fn subject_and_background_come_from_the_matte_and_add_up_to_one() {
        let none = VisionMasks::default();
        assert!(!none.has(AiSource::Subject) && !none.has(AiSource::Background));
        assert!(none.raster(AiSource::Subject, Frame::whole(4, 4)).is_none());

        let data = (0..64u32).map(|i| (i * 4) as u8).collect();
        let masks = VisionMasks {
            matte: Some(Entry {
                meta: Matte {
                    width: 80,
                    height: 80,
                },
                planes: vec![MaskPlane::new(8, 8, data).unwrap()],
            }),
            ..Default::default()
        };
        assert!(masks.has(AiSource::Subject) && masks.has(AiSource::Background));
        assert!(!masks.has(AiSource::Skin));
        let f = Frame::whole(20, 20);
        let s = masks.raster(AiSource::Subject, f).unwrap();
        let b = masks.raster(AiSource::Background, f).unwrap();
        assert!(s.iter().zip(&b).all(|(x, y)| (x + y - 1.0).abs() < 1e-6));
        assert!(s.iter().any(|&v| v > 0.5) && s.iter().any(|&v| v < 0.5));
    }

    /// #131: a person and a mirrored copy of them (a reflection), the face
    /// detected on the person only. "People only" keeps the person with their
    /// soft edge and drops the copy; Background is its complement.
    #[test]
    fn people_only_drops_a_reflection_without_a_face() {
        // 100×50 plane for a 1000×500 photo: person at x 10..30, the copy at
        // x 70..90, each with a soft one-pixel rim.
        let data = (0..50 * 100u32)
            .map(|i| {
                let x = i % 100;
                let body = |a: u32, b: u32| (a..b).contains(&x);
                if body(10, 30) || body(70, 90) {
                    255
                } else if x == 9 || x == 30 || x == 69 || x == 90 {
                    100
                } else {
                    0
                }
            })
            .collect();
        let face = |x: f32| crate::face::Face {
            rect: Rect::new(x, 50.0, 60.0, 60.0),
            keypoints: [crate::geom::Point::new(x, 50.0); 5],
            score: 0.95,
        };
        let masks = VisionMasks {
            matte: Some(Entry {
                meta: Matte {
                    width: 1000,
                    height: 500,
                },
                planes: vec![MaskPlane::new(100, 50, data).unwrap()],
            }),
            faces: Some(FaceDetections {
                width: 1000,
                height: 500,
                faces: vec![face(170.0)],
            }),
            ..Default::default()
        };
        let f = Frame::whole(100, 50);
        let all = masks.raster(AiSource::Subject, f).unwrap();
        let only = masks.raster_people(AiSource::Subject, f).unwrap();
        let at = |m: &[f32], x: usize| m[25 * 100 + x];
        assert!(at(&all, 80) > 0.99, "the plain matte takes the copy");
        assert!(at(&only, 20) > 0.99, "the person stays");
        assert!(at(&only, 9) > 0.3, "with their soft edge");
        assert_eq!(at(&only, 80), 0.0, "the copy goes");
        assert_eq!(at(&only, 90), 0.0, "and its edge");
        let bg = masks.raster_people(AiSource::Background, f).unwrap();
        assert!(
            only.iter()
                .zip(&bg)
                .all(|(a, b)| (a + b - 1.0).abs() < 1e-6)
        );
        // Nothing to go by: the matte as it is.
        let blind = VisionMasks {
            faces: None,
            ..masks.clone()
        };
        let blind = VisionMasks {
            people: OnceLock::new(),
            ..blind
        };
        assert_eq!(blind.raster_people(AiSource::Subject, f).unwrap(), all);
    }
}
