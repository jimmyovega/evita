//! Splitting large images into tiles with a halo, so neighbourhood kernels give the
//! same result as on the whole image while each GPU buffer stays small
//! (4 GB VRAM on Windows, ~1.5 GB on the Vega 10 iGPU).

/// Axis-aligned pixel rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Rect {
    pub fn area(&self) -> u64 {
        u64::from(self.w) * u64::from(self.h)
    }
}

/// One unit of work: `core` is written to the output; `input` is `core` grown by
/// the halo and clamped to the image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub core: Rect,
    pub input: Rect,
}

/// Cover a `width × height` image with cores of at most `tile × tile`, each with
/// `halo` pixels of context. Cores don't overlap and cover every pixel once.
pub fn tiles(width: u32, height: u32, tile: u32, halo: u32) -> Vec<Tile> {
    assert!(tile > 0, "tile size must be positive");
    let mut out = Vec::new();
    let mut y = 0;
    while y < height {
        let h = tile.min(height - y);
        let mut x = 0;
        while x < width {
            let w = tile.min(width - x);
            let x0 = x.saturating_sub(halo);
            let y0 = y.saturating_sub(halo);
            let x1 = (x + w).saturating_add(halo).min(width);
            let y1 = (y + h).saturating_add(halo).min(height);
            out.push(Tile {
                core: Rect { x, y, w, h },
                input: Rect {
                    x: x0,
                    y: y0,
                    w: x1 - x0,
                    h: y1 - y0,
                },
            });
            x += w;
        }
        y += h;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cores_cover_every_pixel_exactly_once() {
        for (w, h, t) in [
            (1, 1, 4),
            (10, 7, 4),
            (64, 64, 64),
            (65, 63, 16),
            (1000, 3, 256),
        ] {
            let mut hits = vec![0u8; (w * h) as usize];
            for tl in tiles(w, h, t, 3) {
                for y in tl.core.y..tl.core.y + tl.core.h {
                    for x in tl.core.x..tl.core.x + tl.core.w {
                        hits[(y * w + x) as usize] += 1;
                    }
                }
            }
            assert!(hits.iter().all(|&c| c == 1), "{w}x{h} tile {t}");
        }
    }

    #[test]
    fn input_is_core_plus_halo_clamped_to_image() {
        let ts = tiles(10, 10, 4, 2);
        // Top-left tile: no room for halo above/left.
        assert_eq!(
            ts[0].input,
            Rect {
                x: 0,
                y: 0,
                w: 6,
                h: 6
            }
        );
        // Middle tile gets halo on every side.
        let mid = ts.iter().find(|t| t.core.x == 4 && t.core.y == 4).unwrap();
        assert_eq!(
            mid.input,
            Rect {
                x: 2,
                y: 2,
                w: 8,
                h: 8
            }
        );
        // Bottom-right tile is clamped at the image edge.
        let last = ts.last().unwrap();
        assert_eq!(
            last.core,
            Rect {
                x: 8,
                y: 8,
                w: 2,
                h: 2
            }
        );
        assert_eq!(
            last.input,
            Rect {
                x: 6,
                y: 6,
                w: 4,
                h: 4
            }
        );
    }

    #[test]
    fn zero_halo_input_equals_core() {
        assert!(tiles(33, 17, 8, 0).iter().all(|t| t.input == t.core));
    }
}
