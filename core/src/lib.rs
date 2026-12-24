//! Turns a text into a login code: `cq1.<model version>.<token count>.<vector as base64url>.<CRC-32>`.
//!
//! As WebAssembly it imports nothing: it can only turn the bytes it is given into other bytes.
//!
//! Host protocol: `alloc` a buffer, write into it, then call `load` once with the model file and `run` with a UTF-8
//! text. `run` returns the address of a 4-byte little-endian length followed by the login code.

mod model;
mod tokenizer;

use model::Model;
use std::cell::RefCell;

/// The checksum finds copying mistakes. It is no signature: anyone can compute it.
fn login_code(model: &Model, text: &str) -> String {
    let tokens = model.tokenizer.encode(text);
    let body = format!("cq1.{}.{}.{}", model.id, tokens.len(), base64url(&quantize(&model.embed(&tokens))));
    format!("{body}.{:08x}", crc32(body.as_bytes()))
}

/// Signed bytes, scaled so that the largest component is 127.
fn quantize(vector: &[f32]) -> Vec<u8> {
    let peak = vector.iter().fold(1e-9f32, |m, v| m.max(v.abs()));
    vector.iter().map(|v| libm::rintf(v / peak * 127.0) as i8 as u8).collect()
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/// Unpadded; the vector is a multiple of 3 bytes, so no partial group exists.
fn base64url(bytes: &[u8]) -> String {
    bytes.chunks(3).flat_map(|c| {
        let n = c.iter().fold(0u32, |n, &b| n << 8 | b as u32);
        [18, 12, 6, 0].map(|shift| ALPHABET[(n >> shift) as usize & 63] as char)
    }).collect()
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |sum, &b| {
        (0..8).fold(sum ^ b as u32, |s, _| if s & 1 == 1 { s >> 1 ^ 0xEDB8_8320 } else { s >> 1 })
    })
}

thread_local! {
    static MODEL: RefCell<Option<Model>> = const { RefCell::new(None) };
}

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// # Safety
/// `ptr` and `len` must come from one `alloc(len)` call whose buffer was not taken before.
unsafe fn take(ptr: *mut u8, len: usize) -> Box<[u8]> {
    Box::from_raw(core::ptr::slice_from_raw_parts_mut(ptr, len))
}

/// Returns 1 when the model file was read. Takes the buffer.
///
/// # Safety
/// See [`take`].
#[no_mangle]
pub unsafe extern "C" fn load(ptr: *mut u8, len: usize) -> u32 {
    let model = Model::parse(&take(ptr, len));
    let loaded = model.is_some() as u32;
    MODEL.with(|m| *m.borrow_mut() = model);
    loaded
}

/// Takes the text buffer. The caller releases the result with `release`, or drops the whole instance.
///
/// # Safety
/// See [`take`].
#[no_mangle]
pub unsafe extern "C" fn run(ptr: *mut u8, len: usize) -> *mut u8 {
    let text = take(ptr, len);
    let code = MODEL.with(|m| login_code(m.borrow().as_ref().expect("load the model first"), &String::from_utf8_lossy(&text)));
    let mut out = (code.len() as u32).to_le_bytes().to_vec();
    out.extend(code.as_bytes());
    Box::into_raw(out.into_boxed_slice()).cast()
}

/// Releases a result of `run`; `len` is the length of the code plus 4.
///
/// # Safety
/// See [`take`].
#[no_mangle]
pub unsafe extern "C" fn release(ptr: *mut u8, len: usize) {
    drop(take(ptr, len));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodings_match_their_standards() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(base64url(&[0xfb, 0xff, 0xfe, b'M', b'a', b'n']), "-__-TWFu");
        assert_eq!(quantize(&[0.5, -1.0, 0.0]), [64, (-127i8) as u8, 0]);
    }
}
