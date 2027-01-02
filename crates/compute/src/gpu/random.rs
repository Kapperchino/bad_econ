use super::buffer::Shape;
use super::floats;
use crate::Device;
use crate::GpuBuffer;
use crate::{
    storage::tiles::Words,
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use anyhow::Result;
use bad_econ_compute::kernel::prelude::*;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use sha2::{Digest, Sha256};

#[derive(Clone, Copy)]
#[repr(u8)]
pub enum Stream {
    Research = 0,
    Strikes = 1,
    Demography = 2,
}

#[device_fn]
pub fn mix(mut value: u32) -> u32 {
    value = (value ^ (value >> 16)) * 0x85ebca6bu32;
    value = (value ^ (value >> 13)) * 0xc2b2ae35u32;
    value ^ (value >> 16)
}

pub fn samples(
    device: &Device,
    seed: u64,
    day: u64,
    stream: Stream,
    shape: impl Into<Shape>,
) -> Result<GpuBuffer> {
    let mut hash = Sha256::new();
    hash.update(b"bad-econ/cubek-random/v1");
    hash.update(seed.to_le_bytes());
    hash.update(day.to_le_bytes());
    hash.update([stream as u8]);
    let digest = hash.finalize();
    let seed = u64::from_le_bytes(digest[..8].try_into()?);
    let output = floats::empty(device, shape);
    let count = output.meta.num_elements();
    let [a, b, c, d] = StdRng::seed_from_u64(seed).random::<[u32; 4]>();
    let width = 32 * (1usize << count.trailing_zeros().min(2));
    if count > 0 {
        dispatch(
            device,
            uniform,
            Tiling::items(count.div_ceil(4096) * width),
            UniformLaunch {
                output: output.buffer_arg(),
                count: count.try_into()?,
                width: width as u32,
                a,
                b,
                c,
                d,
            },
        );
    }
    Ok(output)
}

#[derive(KernelType, KernelArgs)]
struct Uniform {
    output: Words,
    count: u32,
    width: u32,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

#[system(threads)]
fn uniform(input: Config<Uniform>, members: Members) {
    let mut p = input.value;
    let stream = members.item;
    let offset = stream * 1000000007u32;
    let mut a = p.a + offset;
    let mut b = p.b + offset;
    let mut c = p.c + offset;
    let mut d = p.d + offset;
    let start = stream / p.width * 4096u32;
    let mut index = start + stream % p.width;
    while index < p.count && index - start < 4096u32 {
        a = ((a & 4294967294u32) << 12) ^ (((a << 13) ^ a) >> 19);
        b = ((b & 4294967288u32) << 4) ^ (((b << 2) ^ b) >> 25);
        c = ((c & 4294967280u32) << 17) ^ (((c << 3) ^ c) >> 11);
        d = d * 1664525u32 + 1013904223u32;
        let unit = ((a ^ b ^ c ^ d) >> 8) as f32 / 16777216.0f32;
        p.output.set(index, u32::reinterpret(unit));
        index += p.width;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draws(device: &Device, seed: u64, day: u64, stream: Stream) -> Result<Vec<u32>> {
        let output = samples(device, seed, day, stream, [1027])?;
        let bytes = device.client.read_one(output.handle)?;
        let values = bytemuck::cast_slice::<u8, f32>(&bytes);
        assert!(values.iter().all(|value| (0.0..1.0).contains(value)));
        Ok(values.iter().map(|value| value.to_bits()).collect())
    }

    #[test]
    fn gpu_random_streams_replay_across_workgroups_and_concurrent_launches() -> Result<()> {
        let device = crate::testing::device(64)?;
        let expected = draws(&device, 42, 9, Stream::Research)?;
        assert_eq!(
            expected,
            draws(&crate::testing::device(128)?, 42, 9, Stream::Research)?
        );
        assert_ne!(expected, draws(&device, 43, 9, Stream::Research)?);
        assert_ne!(expected, draws(&device, 42, 10, Stream::Research)?);
        assert_ne!(expected, draws(&device, 42, 9, Stream::Strikes)?);
        assert_ne!(expected, draws(&device, 42, 9, Stream::Demography)?);
        std::thread::scope(|scope| -> Result<()> {
            let workers = (0..4)
                .map(|seed| {
                    let device = &device;
                    scope.spawn(move || draws(device, seed, 9, Stream::Research))
                })
                .collect::<Vec<_>>();
            for (seed, worker) in workers.into_iter().enumerate() {
                assert_eq!(
                    worker.join().expect("GPU random worker")?,
                    draws(&device, seed as u64, 9, Stream::Research)?
                );
            }
            Ok(())
        })?;
        Ok(())
    }
    #[test]
    fn random_replay_matches_archived_streams_on_gpu() -> Result<()> {
        let device = crate::testing::device(64)?;
        for (count, expected) in [
            (
                1,
                "2e0f7a59487b22f331f2045118540c684fed3065790ab6989de50cc4518045af",
            ),
            (
                127,
                "059f24980983b5d7bbc4fb57482c7d03d17782b485559659136772dd79993871",
            ),
            (
                1027,
                "c8614a9b374a9b6fd5916663a6f014571b246f4b7c45fbd09311301a25e29dd2",
            ),
            (
                32768,
                "fdeaadb074d2df024c7a2370b9899fa90b74153823a4fbe412acadbdb66ef6b0",
            ),
            (
                1000000,
                "2e9658d3184257c271fab6fffb87cf466b45762c2677c0a37a286a8a0cefcd75",
            ),
        ] {
            let values = device.read(&samples(&device, 42, 9, Stream::Research, [count])?)?;
            let digest = Sha256::digest(bytemuck::cast_slice(&values));
            let observed = digest
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            assert_eq!(observed, expected, "stream length {count}");
        }
        Ok(())
    }
}
