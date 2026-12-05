use super::kernels::SignedIntervalWords;
use super::*;

pub trait SignedOperand: Sized {
    const MISMATCH: &'static str;

    fn agrees(&self, other: &Self) -> bool;

    fn sum(&self, device: &Device, other: &Self) -> Result<Self>;
}

impl SignedOperand for DeviceVector {
    const MISMATCH: &'static str = "signed vector dimensions disagree";

    fn agrees(&self, other: &Self) -> bool {
        self.length == other.length
    }

    fn sum(&self, device: &Device, other: &Self) -> Result<Self> {
        self.add(device, other)
    }
}

impl SignedOperand for DeviceMatrix {
    const MISMATCH: &'static str = "signed matrix dimensions or scales disagree";

    fn agrees(&self, other: &Self) -> bool {
        self.rows == other.rows && self.columns == other.columns && self.scale == other.scale
    }

    fn sum(&self, device: &Device, other: &Self) -> Result<Self> {
        self.add(device, other)
    }
}

pub struct Signed<T> {
    pub(super) positive: T,
    pub(super) negative: T,
}

pub type DeviceSignedVector = Signed<DeviceVector>;
pub type DeviceSignedMatrix = Signed<DeviceMatrix>;

impl<T: SignedOperand> Signed<T> {
    pub fn difference(positive: T, negative: T) -> Result<Self> {
        positive
            .agrees(&negative)
            .then_some(Self { positive, negative })
            .context(T::MISMATCH)
    }

    pub fn map<U: SignedOperand>(
        &self,
        mut part: impl FnMut(&T) -> Result<U>,
    ) -> Result<Signed<U>> {
        Signed::difference(part(&self.positive)?, part(&self.negative)?)
    }

    pub fn zip<U: SignedOperand>(
        &self,
        other: &Self,
        mut parts: impl FnMut(&T, &T) -> Result<U>,
    ) -> Result<Signed<U>> {
        Signed::difference(
            parts(&self.positive, &other.positive)?,
            parts(&self.negative, &other.negative)?,
        )
    }

    pub fn add(&self, device: &Device, right: &Self) -> Result<Self> {
        self.zip(right, |left, right| left.sum(device, right))
    }
}

impl Signed<DeviceMatrix> {
    pub fn rows(&self) -> usize {
        self.positive.rows
    }

    pub fn columns(&self) -> usize {
        self.positive.columns
    }

    pub fn scale(&self) -> u32 {
        self.positive.scale()
    }

    pub fn read(&self, device: &Device) -> Result<Vec<SignedInterval>> {
        self.map(|part| Ok(part.flattened()))?.read(device)
    }

    pub fn left_product(&self, device: &Device, left: &DeviceMatrix) -> Result<Self> {
        self.map(|part| left.product(device, part))
    }

    pub fn right_product(&self, device: &Device, right: &DeviceMatrix) -> Result<Self> {
        self.map(|part| part.product(device, right))
    }

    pub fn transpose(&self, device: &Device) -> Result<Self> {
        self.map(|part| part.transpose(device))
    }

    pub fn apply(&self, device: &Device, vector: &DeviceVector) -> Result<DeviceSignedVector> {
        self.map(|part| part.apply(device, vector))
    }
}

impl Signed<DeviceVector> {
    pub fn apply(&self, device: &Device, matrix: &DeviceMatrix) -> Result<Self> {
        self.map(|part| matrix.apply(device, part))
    }

    pub fn scale_units(&self, device: &Device, factors: &[UnitFactor]) -> Result<Self> {
        self.map(|part| part.scale_units(device, factors))
    }

    pub fn read(&self, device: &Device) -> Result<Vec<SignedInterval>> {
        let length = self.positive.length;
        let output =
            device.empty((length * SignedIntervalWords::WORDS).max(SignedIntervalWords::WORDS));
        let control = AnalyticControl::new(device, length);
        SignedVectorRead::launch_tiled(
            device,
            items(device, length).axis(FIELD, SignedIntervalWords::WORDS),
            |binder| SignedReadTilesLaunch {
                positive: intervals(binder, &self.positive.data, ITEM, length),
                negative: intervals(binder, &self.negative.data, ITEM, length),
                output: binder.bind(
                    &output,
                    &[ITEM, FIELD],
                    &[length, SignedIntervalWords::WORDS],
                ),
                overflow: control.overflow(binder, length),
                length: length as u32,
            },
        );
        control.check(device)?;
        Ok(device
            .read(&output)?
            .chunks_exact(SignedIntervalWords::WORDS)
            .take(self.positive.length)
            .map(|words| {
                SignedInterval::from(bytemuck::pod_read_unaligned::<SignedIntervalWords>(
                    bytemuck::cast_slice(words),
                ))
            })
            .collect())
    }
}
