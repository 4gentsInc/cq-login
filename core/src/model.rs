//! A BERT encoder that turns text into one unit vector. Weights are 8-bit, word embeddings 4-bit.

use crate::tokenizer::{Tokenizer, BOS, EOS};

/// Rows of signed 8-bit weights with one scale per row, plus a bias per row.
struct Linear {
    inputs: usize,
    weights: Vec<i8>,
    scales: Vec<f32>,
    bias: Vec<f32>,
}

struct Norm {
    gain: Vec<f32>,
    bias: Vec<f32>,
}

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    attended: Linear,
    attended_norm: Norm,
    widen: Linear,
    narrow: Linear,
    output_norm: Norm,
}

pub struct Model {
    pub id: String,
    pub tokenizer: Tokenizer,
    dim: usize,
    heads: usize,
    window: usize,
    prefix: Vec<u32>,
    words: Vec<u8>,
    word_scales: Vec<f32>,
    positions: Vec<f32>,
    input_norm: Norm,
    layers: Vec<Layer>,
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.0.len() {
            return None;
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Some(head)
    }
    fn floats(&mut self, n: usize) -> Option<Vec<f32>> {
        Some(self.bytes(n * 4)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }
    fn size(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.bytes(4)?.try_into().ok()?) as usize)
    }
    /// A string of up to 255 bytes after its length.
    fn short(&mut self) -> Option<&'a [u8]> {
        let n = self.bytes(1)?[0] as usize;
        self.bytes(n)
    }
    fn linear(&mut self, inputs: usize, outputs: usize) -> Option<Linear> {
        Some(Linear {
            inputs,
            scales: self.floats(outputs)?,
            weights: self.bytes(inputs * outputs)?.iter().map(|&b| b as i8).collect(),
            bias: self.floats(outputs)?,
        })
    }
    fn norm(&mut self, dim: usize) -> Option<Norm> {
        Some(Norm { gain: self.floats(dim)?, bias: self.floats(dim)? })
    }
}

impl Model {
    pub fn parse(file: &[u8]) -> Option<Model> {
        let mut r = Reader(file);
        if r.bytes(4)? != b"CQM1" {
            return None;
        }
        let id = core::str::from_utf8(r.short()?).ok()?.into();
        let prefix = core::str::from_utf8(r.short()?).ok()?;
        let (vocab, dim, heads) = (r.size()?, r.size()?, r.size()?);
        let (hidden, depth, window) = (r.size()?, r.size()?, r.size()?);
        let mut vocabulary = Vec::with_capacity(vocab);
        for _ in 0..vocab {
            let piece = r.short()?.into();
            vocabulary.push((piece, r.floats(1)?[0]));
        }
        let tokenizer = Tokenizer::new(vocabulary.into_iter());
        let prefix = tokenizer.encode(prefix);
        let word_scales = r.floats(vocab)?;
        let words = r.bytes(vocab * dim / 2)?.to_vec();
        let positions = r.floats(window * dim)?;
        let input_norm = r.norm(dim)?;
        let mut layers = Vec::with_capacity(depth);
        for _ in 0..depth {
            layers.push(Layer {
                query: r.linear(dim, dim)?,
                key: r.linear(dim, dim)?,
                value: r.linear(dim, dim)?,
                attended: r.linear(dim, dim)?,
                attended_norm: r.norm(dim)?,
                widen: r.linear(dim, hidden)?,
                narrow: r.linear(hidden, dim)?,
                output_norm: r.norm(dim)?,
            });
        }
        r.0.is_empty().then_some(Model {
            id, tokenizer, dim, heads, window, prefix, words, word_scales, positions, input_norm, layers,
        })
    }

    /// One unit vector for a text of any length: windows are embedded apart and averaged by token count.
    pub fn embed(&self, tokens: &[u32]) -> Vec<f32> {
        let mut sum = vec![0f32; self.dim];
        let room = self.window - self.prefix.len() - 2;
        for part in tokens.chunks(room) {
            let mut ids = vec![BOS];
            ids.extend(&self.prefix);
            ids.extend(part);
            ids.push(EOS);
            let vector = unit(self.encode(&ids));
            sum.iter_mut().zip(&vector).for_each(|(s, v)| *s += v * part.len() as f32);
        }
        unit(sum)
    }

    fn encode(&self, ids: &[u32]) -> Vec<f32> {
        let (n, d) = (ids.len(), self.dim);
        let mut x = vec![0f32; n * d];
        for (at, (&id, row)) in ids.iter().zip(x.chunks_exact_mut(d)).enumerate() {
            let (id, scale) = (id as usize, self.word_scales[id as usize]);
            let packed = &self.words[id * d / 2..(id + 1) * d / 2];
            for (i, value) in row.iter_mut().enumerate() {
                let nibble = (packed[i / 2] >> (4 * (i % 2))) & 15;
                *value = (nibble as f32 - 8.0) * scale + self.positions[at * d + i];
            }
        }
        normalize(&mut x, &self.input_norm);
        for layer in &self.layers {
            let attended = apply(&layer.attended, &self.attend(layer, &x, n));
            x.iter_mut().zip(&attended).for_each(|(a, b)| *a += b);
            normalize(&mut x, &layer.attended_norm);
            let mut wide = apply(&layer.widen, &x);
            wide.iter_mut().for_each(|v| *v = gelu(*v));
            x.iter_mut().zip(&apply(&layer.narrow, &wide)).for_each(|(a, b)| *a += b);
            normalize(&mut x, &layer.output_norm);
        }
        let mut mean = vec![0f32; d];
        for row in x.chunks_exact(d) {
            mean.iter_mut().zip(row).for_each(|(m, v)| *m += v / n as f32);
        }
        mean
    }

    fn attend(&self, layer: &Layer, x: &[f32], n: usize) -> Vec<f32> {
        let (d, size) = (self.dim, self.dim / self.heads);
        let (q, k, v) = (apply(&layer.query, x), apply(&layer.key, x), apply(&layer.value, x));
        let scale = 1.0 / (size as f32).sqrt();
        let mut out = vec![0f32; n * d];
        let mut weights = vec![0f32; n];
        for head in 0..self.heads {
            let span = head * size..(head + 1) * size;
            for i in 0..n {
                let query = &q[i * d..][span.clone()];
                for (j, w) in weights.iter_mut().enumerate() {
                    *w = dot(query, &k[j * d..][span.clone()]) * scale;
                }
                softmax(&mut weights);
                let target = &mut out[i * d..][span.clone()];
                for (j, &w) in weights.iter().enumerate() {
                    target.iter_mut().zip(&v[j * d..][span.clone()]).for_each(|(t, s)| *t += w * s);
                }
            }
        }
        out
    }
}

/// Each input row is scaled to 8 bits, multiplied in integers, and scaled back.
fn apply(layer: &Linear, x: &[f32]) -> Vec<f32> {
    let outputs = layer.bias.len();
    let mut out = vec![0f32; x.len() / layer.inputs * outputs];
    let mut row16 = vec![0i16; layer.inputs];
    for (row, target) in x.chunks_exact(layer.inputs).zip(out.chunks_exact_mut(outputs)) {
        let peak = row.iter().fold(1e-9f32, |m, v| m.max(v.abs()));
        let step = peak / 127.0;
        row16.iter_mut().zip(row).for_each(|(r, v)| *r = libm::rintf(v / step) as i16);
        for (o, weights) in layer.weights.chunks_exact(layer.inputs).enumerate() {
            target[o] = dot_quantized(&row16, weights) as f32 * step * layer.scales[o] + layer.bias[o];
        }
    }
    out
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn dot_quantized(a: &[i16], b: &[i8]) -> i32 {
    use core::arch::wasm32::*;
    assert_eq!(a.len(), b.len());
    let blocks = a.len() / 16;
    let mut sum = i32x4_splat(0);
    for i in 0..blocks {
        // SAFETY: the 16 lanes read from both slices end at (i + 1) * 16 <= len; v128_load allows any alignment.
        let (low, high, w) = unsafe {
            let p = a.as_ptr().add(i * 16);
            (v128_load(p.cast()), v128_load(p.add(8).cast()), v128_load(b.as_ptr().add(i * 16).cast()))
        };
        sum = i32x4_add(sum, i32x4_dot_i16x8(low, i16x8_extend_low_i8x16(w)));
        sum = i32x4_add(sum, i32x4_dot_i16x8(high, i16x8_extend_high_i8x16(w)));
    }
    let head = i32x4_extract_lane::<0>(sum) + i32x4_extract_lane::<1>(sum) + i32x4_extract_lane::<2>(sum) + i32x4_extract_lane::<3>(sum);
    head + a[blocks * 16..].iter().zip(&b[blocks * 16..]).map(|(&x, &y)| x as i32 * y as i32).sum::<i32>()
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn dot_quantized(a: &[i16], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Four running sums let the compiler use vector instructions without reordering the arithmetic.
    let mut sums = [0f32; 4];
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for i in 0..4 {
            sums[i] += x[i] * y[i];
        }
    }
    sums.iter().sum()
}

fn unit(mut v: Vec<f32>) -> Vec<f32> {
    let length = dot(&v, &v).sqrt().max(1e-12);
    v.iter_mut().for_each(|x| *x /= length);
    v
}

fn normalize(x: &mut [f32], norm: &Norm) {
    let d = norm.gain.len();
    for row in x.chunks_exact_mut(d) {
        let mean = row.iter().sum::<f32>() / d as f32;
        let variance = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let scale = 1.0 / (variance + 1e-12).sqrt();
        for (v, (g, b)) in row.iter_mut().zip(norm.gain.iter().zip(&norm.bias)) {
            *v = (*v - mean) * scale * g + b;
        }
    }
}

fn softmax(x: &mut [f32]) {
    let peak = x.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
    let mut sum = 0f32;
    for v in x.iter_mut() {
        *v = libm::expf(*v - peak);
        sum += *v;
    }
    x.iter_mut().for_each(|v| *v /= sum);
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x * core::f32::consts::FRAC_1_SQRT_2))
}
