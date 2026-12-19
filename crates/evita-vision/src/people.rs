//! Person boxes from faces (#131, #135), shared by the matte and pose stages.
//!
//! Evita has no person detector. A confident face says where a person's head
//! is, and body-height priors say roughly where the rest of them is: about
//! [`BODY_WIDTH`] face widths across, from a little above the face to
//! [`BODY_HEIGHT`] face heights down. The boxes of people who stand close
//! overlap, as person boxes do; a top-down model (DWPose, a per-person matte)
//! looks at the person centred in its box.

use crate::face::FaceDetections;
use crate::geom::Rect;

/// Faces below this detector score don't make a person box.
pub const FACE_SCORE: f32 = 0.8;
/// Person box width, in face widths (shoulders and arms near the body).
pub const BODY_WIDTH: f32 = 3.0;
/// Person box height from the top of the face, in face heights (a standing
/// adult is about 7.5 heads tall).
pub const BODY_HEIGHT: f32 = 8.0;
/// Room above the face box, in face heights (hair, a hat).
const ABOVE: f32 = 0.5;

/// The person box for a face box, clipped to the `w × h` image.
pub fn person_box(face: &Rect, w: f32, h: f32) -> Rect {
    let c = face.center();
    let bw = face.w * BODY_WIDTH;
    let x0 = (c.x - bw / 2.0).max(0.0);
    let x1 = (c.x + bw / 2.0).min(w);
    let y0 = (face.y - face.h * ABOVE).max(0.0);
    let y1 = (face.y + face.h * BODY_HEIGHT).min(h);
    Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

/// Confident faces, scaled from the detection size to a `w × h` image, with
/// their person boxes: (face box, person box), left to right.
pub fn people(faces: &FaceDetections, w: u32, h: u32) -> Vec<(Rect, Rect)> {
    let fx = w as f32 / faces.width.max(1) as f32;
    let fy = h as f32 / faces.height.max(1) as f32;
    let mut out: Vec<(Rect, Rect)> = faces
        .faces
        .iter()
        .filter(|f| f.score >= FACE_SCORE)
        .map(|f| {
            let r = Rect::new(f.rect.x * fx, f.rect.y * fy, f.rect.w * fx, f.rect.h * fy);
            (r, person_box(&r, w as f32, h as f32))
        })
        .collect();
    out.sort_by(|a, b| a.0.center().x.total_cmp(&b.0.center().x));
    out
}

/// The overlap of two boxes (empty when they don't meet).
pub fn intersect(a: &Rect, b: &Rect) -> Rect {
    let x0 = a.x.max(b.x);
    let y0 = a.y.max(b.y);
    let x1 = (a.x + a.w).min(b.x + b.w);
    let y1 = (a.y + a.h).min(b.y + b.h);
    Rect::new(x0, y0, (x1 - x0).max(0.0), (y1 - y0).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::Face;
    use crate::geom::Point;

    fn face(x: f32, y: f32, s: f32, score: f32) -> Face {
        Face {
            rect: Rect::new(x, y, s, s),
            keypoints: [Point::new(x, y); 5],
            score,
        }
    }

    #[test]
    fn a_person_box_hangs_below_the_face_and_is_clipped() {
        let b = person_box(&Rect::new(100.0, 100.0, 40.0, 50.0), 1000.0, 1000.0);
        assert_eq!(b, Rect::new(60.0, 75.0, 120.0, 425.0));
        // Near the edges it stops at the photo.
        let b = person_box(&Rect::new(0.0, 10.0, 40.0, 50.0), 1000.0, 300.0);
        assert_eq!((b.x, b.y), (0.0, 0.0));
        assert_eq!((b.x + b.w, b.y + b.h), (80.0, 300.0));
    }

    #[test]
    fn close_people_get_overlapping_boxes_left_to_right() {
        let d = FaceDetections {
            width: 500,
            height: 250,
            faces: vec![
                face(170.0, 40.0, 20.0, 0.9),
                face(120.0, 40.0, 20.0, 0.9),
                face(300.0, 40.0, 20.0, 0.5),
            ],
        };
        let p = people(&d, 1000, 500);
        assert_eq!(p.len(), 2, "the weak face makes no person");
        assert_eq!(
            p[0].0,
            Rect::new(240.0, 80.0, 40.0, 40.0),
            "scaled to the image"
        );
        assert!(p[0].0.center().x < p[1].0.center().x);
        let o = intersect(&p[0].1, &p[1].1);
        assert!(o.w > 0.0 && o.h > 0.0, "boxes of close people overlap");
        assert_eq!(
            intersect(&p[0].1, &Rect::new(0.0, 0.0, 1.0, 1.0)).area(),
            0.0
        );
    }
}
