//! Moving a finished temporary file over an existing one.

use std::{fs, io, path::Path, time::Duration};

/// Waits between tries, about half a second in all: long enough for a virus
/// scanner or indexer to finish, short enough that a file that is really
/// locked still fails promptly.
const WAITS_MS: [u64; 6] = [10, 20, 40, 80, 160, 200];

/// [`fs::rename`], replacing `to` if it exists. On Windows the move is refused
/// while another process holds either file open without delete sharing, as
/// virus scanners and indexers do for a moment after a file is written, so
/// that error is retried briefly before it is returned.
///
/// The move stays atomic: `to` is the old file or the new one, never partial.
/// `from` is still there after an error; removing it is up to the caller.
pub fn rename_over(from: &Path, to: &Path) -> io::Result<()> {
    retry(|| fs::rename(from, to), held_open, std::thread::sleep)
}

/// Whether `e` is what Windows reports for a file that is held open: access
/// denied (5) for the one being replaced, sharing violation (32) for the one
/// being moved. Access denied has lasting causes too (a read-only file, no
/// permission); those only fail half a second later.
fn held_open(e: &io::Error) -> bool {
    cfg!(windows) && matches!(e.raw_os_error(), Some(5 | 32))
}

fn retry(
    mut op: impl FnMut() -> io::Result<()>,
    transient: impl Fn(&io::Error) -> bool,
    sleep: impl Fn(Duration),
) -> io::Result<()> {
    for ms in WAITS_MS {
        match op() {
            Err(e) if transient(&e) => sleep(Duration::from_millis(ms)),
            done => return done,
        }
    }
    op()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    /// Runs `retry` on an operation that fails `failures` times with `kind`;
    /// only `PermissionDenied` counts as transient. Returns tries and time slept.
    fn run(failures: usize, kind: io::ErrorKind) -> (io::Result<()>, usize, Duration) {
        let (tries, slept) = (Cell::new(0), Cell::new(Duration::ZERO));
        let result = retry(
            || {
                tries.set(tries.get() + 1);
                if tries.get() <= failures {
                    Err(kind.into())
                } else {
                    Ok(())
                }
            },
            |e| e.kind() == io::ErrorKind::PermissionDenied,
            |d| slept.set(slept.get() + d),
        );
        (result, tries.get(), slept.get())
    }

    #[test]
    fn retries_only_the_transient_error_and_gives_up() {
        use io::ErrorKind::{NotFound, PermissionDenied};
        let (r, tries, slept) = run(0, PermissionDenied);
        assert!(r.is_ok() && tries == 1 && slept.is_zero());
        let (r, tries, _) = run(3, PermissionDenied);
        assert!(r.is_ok() && tries == 4);
        let (r, tries, slept) = run(usize::MAX, PermissionDenied);
        assert_eq!(r.unwrap_err().kind(), PermissionDenied);
        assert_eq!(tries, WAITS_MS.len() + 1);
        assert!(slept < Duration::from_secs(1), "{slept:?}");
        let (r, tries, slept) = run(usize::MAX, NotFound);
        assert_eq!(r.unwrap_err().kind(), NotFound);
        assert!(tries == 1 && slept.is_zero(), "other errors fail at once");
    }
}
