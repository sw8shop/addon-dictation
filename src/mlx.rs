//! Whisper on the GPU of a Mac, through MLX in mlx.cpp.

use anyhow::{Result, bail};
use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    os::unix::ffi::OsStrExt,
    path::Path,
};

unsafe extern "C" {
    fn dictation_load(model: *const c_char, error: *mut c_char, error_size: usize) -> *mut c_void;
    fn dictation_free(whisper: *mut c_void);
    fn dictation_hear(
        whisper: *mut c_void,
        samples: *const f32,
        size: usize,
        error: *mut c_char,
        error_size: usize,
    ) -> bool;
    fn dictation_next(
        whisper: *mut c_void,
        pieces: *const c_int,
        count: c_int,
        fresh: bool,
        scores: *mut f32,
        scores_size: usize,
        error: *mut c_char,
        error_size: usize,
    ) -> bool;
}

/// The text pieces and the special ones of large-v3 and its turbo.
const PIECES: usize = 51_866;

/// The model in mlx.cpp.
pub struct Whisper(*mut c_void);

impl Drop for Whisper {
    fn drop(&mut self) {
        // SAFETY: the model came from dictation_load, and nobody uses it after this.
        unsafe { dictation_free(self.0) }
    }
}

impl Whisper {
    pub fn load(model: &Path) -> Result<Whisper> {
        let path = CString::new(model.as_os_str().as_bytes())?;
        let mut error = [0u8; 512];
        // SAFETY: the path ends with a zero, and the function writes at most the given size to `error`.
        let model = unsafe { dictation_load(path.as_ptr(), error.as_mut_ptr().cast(), error.len()) };
        done(!model.is_null(), &error)?;
        Ok(Whisper(model))
    }

    pub fn on_chip(&self) -> bool {
        true
    }

    pub fn hear(&mut self, sound: &[f32]) -> Result<()> {
        let mut error = [0u8; 512];
        // SAFETY: the model came from dictation_load, and each pointer goes with the size of its buffer.
        let heard = unsafe {
            dictation_hear(self.0, sound.as_ptr(), sound.len(), error.as_mut_ptr().cast(), error.len())
        };
        done(heard, &error)
    }

    pub fn next(&mut self, pieces: &[i32], past: usize) -> Result<Vec<f32>> {
        let mut scores = vec![0.0; PIECES];
        let mut error = [0u8; 512];
        // SAFETY: as in `hear`.
        let written = unsafe {
            dictation_next(
                self.0,
                pieces.as_ptr(),
                c_int::try_from(pieces.len())?,
                past == 0,
                scores.as_mut_ptr(),
                scores.len(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        done(written, &error)?;
        Ok(scores)
    }
}

fn done(right: bool, error: &[u8]) -> Result<()> {
    if !right {
        bail!("{}", CStr::from_bytes_until_nul(error).unwrap_or_default().to_string_lossy());
    }
    Ok(())
}
