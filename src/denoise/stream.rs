//! Adapts arbitrary chunks to DFN3 hops, without audio history.
use super::{DeepFilterNet3, DfStream, FFT_SIZE, HOP_SIZE};
use crate::{InferError, Result};

/// Mono 48 kHz stream, delay-compensated, independent of how calls are split.
/// Only the returned vector depends on the chunk size supplied by the caller.
pub struct DenoiseStream<'a> {
    buffered: Buffered<DfStream<'a>>,
}

impl<'a> DenoiseStream<'a> {
    /// Opens an independent GRU/STFT state that shares the model weights.
    #[must_use]
    pub fn new(model: &'a DeepFilterNet3) -> Self {
        Self::from_stream(model.stream())
    }

    pub(crate) fn from_stream(stream: DfStream<'a>) -> Self {
        Self {
            buffered: Buffered::new(stream),
        }
    }

    /// Like [`Self::new`], with the network running on `threads` cores in blocks
    /// of hops. The output stays bit-identical to the single-core path; only the
    /// latency changes, since a block is returned only once complete.
    #[must_use]
    pub fn with_threads(model: &'a DeepFilterNet3, threads: usize) -> Self {
        let mut stream = model.stream();
        // Low-latency variant: stateful internal convolutions, multi-core step not ported.
        stream.threads = if model.net.is_std() {
            threads.max(1)
        } else {
            1
        };
        Self::from_stream(stream)
    }

    #[cfg_attr(
        not(gpu_metal),
        allow(dead_code, reason = "only the Metal path reads the stream back")
    )]
    pub(crate) fn stream_mut(&mut self) -> &mut DfStream<'a> {
        &mut self.buffered.processor
    }

    /// Feeds a chunk and immediately returns the samples that are available.
    ///
    /// # Errors
    /// Rejects a call after `finish` and propagates model errors.
    pub fn push(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        self.buffered.push(samples)
    }

    /// Drains the delay once, without adding samples to the signal.
    /// Later calls return an empty vector.
    ///
    /// # Errors
    /// Propagates model errors.
    pub fn finish(&mut self) -> Result<Vec<f32>> {
        self.buffered.finish()
    }
}

/// Hops processed per block in multi-core mode: 2.56 s of signal.
const BLOCK_HOPS: usize = 256;

trait Hops {
    fn hop(&mut self, input: &[f32], output: &mut [f32]) -> Result<()>;
    fn tail(&mut self) -> Vec<f32>;
    /// Delay samples to drop from the head of the output.
    fn delay(&self) -> usize {
        DfStream::DELAY_SAMPLES
    }
    /// Number of whole hops that [`Self::hops`] wants to process at once (1: hop by hop).
    fn block(&self) -> usize {
        1
    }
    /// Several consecutive hops, same result as `hop` on each.
    fn hops(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        let mut pairs = input
            .chunks_exact(HOP_SIZE)
            .zip(output.chunks_exact_mut(HOP_SIZE));
        pairs.try_for_each(|(i, o)| self.hop(i, o))
    }
}

impl Hops for DfStream<'_> {
    fn hop(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        self.process_hop(input, output)
    }
    fn block(&self) -> usize {
        if self.threads > 1 {
            BLOCK_HOPS
        } else {
            1
        }
    }
    fn hops(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
        if self.threads <= 1 {
            let mut pairs = input
                .chunks_exact(HOP_SIZE)
                .zip(output.chunks_exact_mut(HOP_SIZE));
            return pairs.try_for_each(|(i, o)| self.process_hop(i, o));
        }
        self.process_hops(input, output)
    }
    fn tail(&mut self) -> Vec<f32> {
        self.finish()
    }
    fn delay(&self) -> usize {
        self.delay_samples()
    }
}

struct Buffered<P> {
    processor: P,
    /// A block of `processor.block()` hops; the first `used` samples are valid.
    pending: Vec<f32>,
    /// Outputs of `run`, reused from one call to the next.
    hops: Vec<f32>,
    used: usize,
    skip: usize,
    owed: usize,
    finished: bool,
}

impl<P: Hops> Buffered<P> {
    fn new(processor: P) -> Self {
        Self {
            pending: vec![0.0; processor.block() * HOP_SIZE],
            skip: processor.delay(),
            processor,
            hops: Vec::new(),
            used: 0,
            owed: 0,
            finished: false,
        }
    }

    fn emit(&mut self, hop: &[f32], out: &mut Vec<f32>) {
        let skip = self.skip.min(hop.len());
        self.skip -= skip;
        let count = self.owed.min(hop.len() - skip);
        out.extend_from_slice(&hop[skip..skip + count]);
        self.owed -= count;
    }

    /// Processes whole hops and returns each one in order.
    fn run(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<()> {
        let mut hops = std::mem::take(&mut self.hops);
        hops.resize(input.len(), 0.0);
        let result = self.processor.hops(input, &mut hops);
        if result.is_ok() {
            for hop in hops.chunks_exact(HOP_SIZE) {
                self.emit(hop, out);
            }
        }
        self.hops = hops;
        result
    }

    fn push(&mut self, mut input: &[f32]) -> Result<Vec<f32>> {
        if self.finished {
            return Err(InferError::Config("denoise stream closed".into()));
        }
        let mut out = Vec::new();
        while !input.is_empty() {
            let n = input.len().min(self.pending.len() - self.used);
            self.pending[self.used..self.used + n].copy_from_slice(&input[..n]);
            self.used += n;
            self.owed += n;
            input = &input[n..];
            if self.used == self.pending.len() {
                let block = std::mem::take(&mut self.pending);
                self.used = 0;
                let result = self.run(&block, &mut out);
                self.pending = block;
                result?;
            }
        }
        Ok(out)
    }

    fn finish(&mut self) -> Result<Vec<f32>> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        let mut out = Vec::new();
        // Same padding as the historical batch: ceil((n + FFT_SIZE) / HOP).
        let hops = FFT_SIZE / HOP_SIZE + self.used.div_ceil(HOP_SIZE);
        let mut rest = self.pending[..self.used].to_vec();
        rest.resize(hops * HOP_SIZE, 0.0);
        self.used = 0;
        self.run(&rest, &mut out)?;
        let tail = self.processor.tail();
        self.emit(&tail, &mut out);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Identity;
    impl Hops for Identity {
        fn hop(&mut self, input: &[f32], output: &mut [f32]) -> Result<()> {
            output.copy_from_slice(input);
            Ok(())
        }
        fn tail(&mut self) -> Vec<f32> {
            vec![0.0; 2 * HOP_SIZE]
        }
    }

    #[test]
    fn one_hour_keeps_fixed_buffer_and_bounded_debt() {
        // Same production adapter, with the kernel swapped out so it does not run
        // 360,000 inferences: the GRU/STFT states have a fixed size.
        let mut stream = Buffered::new(Identity);
        let chunk = [0.125; 4800];
        let mut produced = 0;
        for _ in 0..36_000 {
            produced += stream.push(&chunk).unwrap().len();
            assert!(stream.used < HOP_SIZE);
            assert!(stream.owed <= DfStream::DELAY_SAMPLES + HOP_SIZE);
            assert_eq!(stream.pending.len(), HOP_SIZE);
        }
        produced += stream.finish().unwrap().len();
        assert_eq!(produced, 3600 * 48_000);
        assert!(stream.finish().unwrap().is_empty());
        assert!(stream.push(&[0.0]).is_err());
    }
}
