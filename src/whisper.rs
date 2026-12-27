//! Whisper through whisper.cpp, on a graphics chip with Vulkan or else on the processor.

use anyhow::{Context, Result};
use std::{path::Path, thread};
use whisper_rs::{WhisperContext, WhisperContextParameters, WhisperState, whisper_rs_sys as sys};

pub struct Whisper {
    state: WhisperState,
    threads: usize,
    chip: bool,
}

impl Whisper {
    pub fn load(model: &Path, chip: bool) -> Result<Whisper> {
        let mut params = WhisperContextParameters::default();
        let chip = strongest().filter(|_| chip);
        params.use_gpu(chip.is_some()).gpu_device(chip.unwrap_or(0));
        let state = WhisperContext::new_with_params(model, params)?.create_state()?;
        // Without a chip the time falls with each core, and the second thread of a core adds nothing.
        let threads = thread::available_parallelism().map_or(4, |n| n.get() / 2).max(1);
        Ok(Whisper { state, threads, chip: chip.is_some() })
    }

    pub fn on_chip(&self) -> bool {
        self.chip
    }

    pub fn hear(&mut self, sound: &[f32]) -> Result<()> {
        self.state.pcm_to_mel(sound, self.threads)?;
        Ok(self.state.encode(0, self.threads)?)
    }

    pub fn next(&mut self, pieces: &[i32], past: usize) -> Result<Vec<f32>> {
        let (last, before) = pieces.split_last().context("no pieces")?;
        // whisper-rs shows only the scores after the first piece of a call.
        if !before.is_empty() {
            self.state.decode(before, past, self.threads)?;
        }
        self.state.decode(&[*last], past + before.len(), self.threads)?;
        Ok(self.state.get_logits()?.to_vec())
    }
}

/// Which one of the graphics chips: the first that is not a part of the processor.
fn strongest() -> Option<i32> {
    // SAFETY: the functions only read the list of devices, which ggml makes at the first call.
    let chips = (0..unsafe { sys::ggml_backend_dev_count() })
        .map(|i| unsafe { sys::ggml_backend_dev_type(sys::ggml_backend_dev_get(i)) })
        .filter(|kind| {
            [
                sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU,
                sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_IGPU,
            ]
            .contains(kind)
        });
    chips
        .zip(0..)
        .min_by_key(|(kind, _)| *kind != sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU)
        .map(|(_, i)| i)
}

/// A computer without Vulkan, such as a virtual machine, has no vulkan-1.dll. So build.rs lets Windows look for
/// it only at the first call, which is `vkGetInstanceProcAddr`. When it is missing, ggml gets a Vulkan that is too
/// old for it, and uses the processor.
mod vulkan {
    use std::{
        ffi::{CStr, c_char, c_void},
        ptr,
    };

    type Hook = extern "system" fn(u32, *const c_void) -> *const c_void;

    /// Linker of Visual C++, delayimp.h: before the DLL is loaded, and when a function is not in it.
    const BEFORE_LOAD: u32 = 1;
    const NO_FUNCTION: u32 = 4;
    const SEARCH_SYSTEM32: u32 = 0x800;

    #[unsafe(no_mangle)]
    #[used]
    static __pfnDliNotifyHook2: Hook = load;
    #[unsafe(no_mangle)]
    #[used]
    static __pfnDliFailureHook2: Hook = missing;

    unsafe extern "system" {
        fn LoadLibraryExW(name: *const u16, file: *const c_void, flags: u32) -> *const c_void;
        fn GetModuleHandleW(name: *const u16) -> *const c_void;
    }

    extern "system" fn load(what: u32, _: *const c_void) -> *const c_void {
        if what != BEFORE_LOAD {
            return ptr::null();
        }
        let name: Vec<u16> = "vulkan-1.dll\0".encode_utf16().collect();
        // SAFETY: the name ends with a zero, and no name means this program, which has no such function.
        unsafe {
            let found = LoadLibraryExW(name.as_ptr(), ptr::null(), SEARCH_SYSTEM32);
            if found.is_null() { GetModuleHandleW(ptr::null()) } else { found }
        }
    }

    extern "system" fn missing(what: u32, _: *const c_void) -> *const c_void {
        if what == NO_FUNCTION { function as *const c_void } else { ptr::null() }
    }

    extern "system" fn function(_: *const c_void, name: *const c_char) -> *const c_void {
        // SAFETY: Vulkan's callers give a name that ends with a zero.
        match unsafe { CStr::from_ptr(name) }.to_bytes() {
            b"vkEnumerateInstanceVersion" => version as *const c_void,
            _ => ptr::null(),
        }
    }

    extern "system" fn version(version: *mut u32) -> i32 {
        // SAFETY: the caller gives a place for the number. This is Vulkan 1.0, and ggml needs 1.2.
        unsafe { *version = 1 << 22 };
        0
    }
}
