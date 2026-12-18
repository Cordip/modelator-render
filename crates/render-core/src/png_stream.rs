use std::io::Write;

use fdeflate::Compressor;

/// Zero-bloat, streaming 24-bit RGB PNG encoder backed by `fdeflate` + `crc32fast`.
///
/// Writes compressed `IDAT` bytes directly into the final output `Vec<u8>` one scanline at a time,
/// avoiding any full-image uncompressed buffer and skipping filter math completely on solid
/// background scanlines.
pub struct StreamingPngEncoder {
    width: usize,
    row_bytes: usize,
    idat_len_pos: usize,
    compressor: Compressor<Vec<u8>>,
    bg_filtered_row: Vec<u8>,
    scratch_row: Vec<u8>,
}

impl StreamingPngEncoder {
    pub fn new(width: u32, height: u32, background: [u8; 3]) -> Result<Self, String> {
        let w = width as usize;
        let row_bytes = w * 3;
        // Modest initial capacity: flat-shaded 512x512 PNGs are typically 8-25 KB.
        let mut out = Vec::with_capacity(((w * height as usize) / 16).clamp(8 * 1024, 256 * 1024));

        // PNG magic signature.
        out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

        // IHDR chunk (13 bytes).
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&height.to_be_bytes());
        ihdr[8] = 8; // bit depth
        ihdr[9] = 2; // color type: Truecolor RGB
        ihdr[10] = 0; // compression: deflate
        ihdr[11] = 0; // filter: standard
        ihdr[12] = 0; // interlace: none
        write_chunk(&mut out, b"IHDR", &ihdr);

        // Start IDAT chunk directly in `out`.
        let idat_len_pos = out.len();
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(b"IDAT");

        let compressor =
            Compressor::new(out).map_err(|e| format!("PNG deflate init error: {e}"))?;

        // Precompute Sub-filtered solid background scanline: [1, bg_r, bg_g, bg_b, 0, 0, ...].
        let mut bg_filtered_row = vec![0u8; row_bytes + 1];
        bg_filtered_row[0] = 1; // FilterType::Sub
        if w > 0 {
            bg_filtered_row[1] = background[0];
            bg_filtered_row[2] = background[1];
            bg_filtered_row[3] = background[2];
        }

        let mut scratch_row = vec![0u8; row_bytes + 1];
        scratch_row[0] = 1; // FilterType::Sub

        Ok(Self {
            width: w,
            row_bytes,
            idat_len_pos,
            compressor,
            bg_filtered_row,
            scratch_row,
        })
    }

    /// Emit `count` identical solid-background scanlines with zero per-pixel work.
    #[inline]
    pub fn write_background_rows(&mut self, count: usize) -> Result<(), String> {
        for _ in 0..count {
            self.compressor
                .write_data(&self.bg_filtered_row)
                .map_err(|e| format!("PNG write error: {e}"))?;
        }
        Ok(())
    }

    /// Filter and emit a single RGB scanline of length `width * 3`.
    #[inline]
    pub fn write_rgb_row(&mut self, rgb_row: &[u8]) -> Result<(), String> {
        debug_assert_eq!(rgb_row.len(), self.row_bytes);
        if self.width == 0 {
            return Ok(());
        }
        let dst = &mut self.scratch_row;
        dst[0] = 1; // Sub filter
        dst[1] = rgb_row[0];
        dst[2] = rgb_row[1];
        dst[3] = rgb_row[2];

        // Sub filter: dst[i + 1] = row[i] - row[i - 3]
        let dst_tail = &mut dst[4..=self.row_bytes];
        let curr = &rgb_row[3..self.row_bytes];
        let prev = &rgb_row[0..self.row_bytes - 3];
        for ((d, &c), &p) in dst_tail.iter_mut().zip(curr.iter()).zip(prev.iter()) {
            *d = c.wrapping_sub(p);
        }

        self.compressor
            .write_data(&self.scratch_row)
            .map_err(|e| format!("PNG write error: {e}"))?;
        Ok(())
    }

    /// Finalize IDAT chunk, write IEND, and return the complete PNG byte buffer.
    pub fn finish(self) -> Result<Vec<u8>, String> {
        let mut out = self
            .compressor
            .finish()
            .map_err(|e| format!("PNG deflate finish error: {e}"))?;

        let idat_data_start = self.idat_len_pos + 8;
        let idat_len = (out.len() - idat_data_start) as u32;
        out[self.idat_len_pos..self.idat_len_pos + 4].copy_from_slice(&idat_len.to_be_bytes());

        let crc = crc32fast::hash(&out[self.idat_len_pos + 4..]);
        out.extend_from_slice(&crc.to_be_bytes());

        // IEND chunk.
        write_chunk(&mut out, b"IEND", &[]);
        Ok(out)
    }
}

fn write_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    let _ = out.write_all(&(data.len() as u32).to_be_bytes());
    let _ = out.write_all(chunk_type);
    let _ = out.write_all(data);
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(chunk_type);
    hasher.update(data);
    let _ = out.write_all(&hasher.finalize().to_be_bytes());
}
