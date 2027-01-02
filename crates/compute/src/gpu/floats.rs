use super::buffer::{DType, Shape};
use crate::Device;
use crate::GpuBuffer;
use crate::{
    storage::tiles::Words,
    system,
    system::{AsBufferArg, Config, Members, Tiling, dispatch},
};
use anyhow::{Context, Result};
use bad_econ_compute::kernel::prelude::*;
pub fn upload(device: &Device, shape: impl Into<Shape>, values: &[f32]) -> GpuBuffer {
    let shape = shape.into();
    assert_eq!(
        shape.num_elements(),
        values.len(),
        "float upload shape mismatch"
    );
    let handle = match values.len() {
        0 => device.client.empty(size_of::<f32>()),
        _ => device
            .client
            .create_from_slice(bytemuck::cast_slice(values)),
    };
    device.contiguous(shape, handle, DType::F32)
}

pub fn empty(device: &Device, shape: impl Into<Shape>) -> GpuBuffer {
    let shape = shape.into();
    let handle = device
        .client
        .empty(shape.num_elements().max(1) * size_of::<f32>());
    device.contiguous(shape, handle, DType::F32)
}

pub fn reshape(tensor: &GpuBuffer, shape: impl Into<Shape>) -> GpuBuffer {
    let shape = shape.into();
    assert_eq!(
        shape.num_elements(),
        tensor.meta.num_elements(),
        "reshape size mismatch"
    );
    GpuBuffer::new_contiguous(
        tensor.client.clone(),
        shape,
        tensor.handle.clone(),
        tensor.dtype,
    )
}

pub fn matmul(
    device: &Device,
    left: &GpuBuffer,
    right: &GpuBuffer,
    output: &GpuBuffer,
) -> Result<()> {
    let [batches, rows, inner] =
        <[usize; 3]>::try_from(left.meta.shape()).context("expected a batch of matrices")?;
    let [_, _, columns] =
        <[usize; 3]>::try_from(right.meta.shape()).context("expected a batch of matrices")?;
    (right.meta.shape() == [batches, inner, columns]
        && output.meta.shape() == [batches, rows, columns]
        && [left, right, output].iter().all(|buffer| {
            buffer.dtype == DType::F32 && buffer.meta.num_elements() <= u32::MAX as usize
        }))
    .then_some(())
    .context("incompatible GPU matrix product")?;
    let count = output.meta.num_elements();
    if count > 0 {
        dispatch(
            device,
            product,
            Tiling::items(count),
            ProductLaunch {
                left: left.buffer_arg(),
                right: right.buffer_arg(),
                output: output.buffer_arg(),
                inner: inner.try_into()?,
                rows: rows.try_into()?,
                columns: columns.try_into()?,
            },
        );
    }
    Ok(())
}

#[derive(KernelType, KernelArgs)]
struct Product {
    left: Words,
    right: Words,
    output: Words,
    inner: u32,
    rows: u32,
    columns: u32,
}

#[system(threads)]
fn product(input: Config<Product>, members: Members) {
    let mut p = input.value;
    let at = members.item;
    if at < p.output.len() {
        let row = at / p.columns;
        let column = at % p.columns;
        let batch = row / p.rows;
        let mut sum = 0.0f32;
        for k in 0..p.inner {
            let a = f32::reinterpret(p.left.get(row * p.inner + k));
            let b = f32::reinterpret(p.right.get((batch * p.inner + k) * p.columns + column));
            sum += a * b;
        }
        p.output.set(at, u32::reinterpret(sum));
    }
}
