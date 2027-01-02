use super::{Column, ColumnLoad, Measure};
use crate::gift::{AtomicWords, DECIMAL_LIMBS, Giveable, Given, add_decimal, in_range};
use bad_econ_compute::kernel::prelude::*;
use bad_econ_compute::{storage::tiles::Words, system::GiftKind};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

#[device_fn]
pub trait Spot: ColumnLoad {
    fn lifted(&self) -> Vec3;
    fn between(origin: &Self, spot: &Self) -> Self;
}

macro_rules! vector {
    ($vector:ident, $expand:ident, $words:literal; $($axis:ident = $at:literal),+) => {
        #[derive(KernelType, Clone, Copy, Debug, Default, PartialEq)]
        #[expand(derive(Clone, Copy))]
        pub struct $vector {
            $(pub $axis: f32,)+
        }

        #[device_fn]
        impl $vector {
            pub fn new($($axis: f32),+) -> $vector {
                $vector { $($axis),+ }
            }

            pub fn zero() -> $vector {
                $vector { $($axis: 0.0f32),+ }
            }

            pub fn dot(self, other: $vector) -> f32 {
                let mut sum = 0.0f32;
                $(sum += self.$axis * other.$axis;)+
                sum
            }

            pub fn inside(self, extent: $vector) -> bool {
                true $(&& self.$axis.abs() <= extent.$axis)+
            }

            pub fn length_squared(self) -> f32 {
                self.dot(self)
            }

            pub fn length(self) -> f32 {
                self.length_squared().sqrt()
            }

            pub fn distance(self, other: $vector) -> f32 {
                (self - other).length()
            }

            pub fn direction(self) -> $vector {
                let length = self.length();
                self * select(length > 0.0f32, 1.0f32 / length, 0.0f32)
            }

            pub fn limited(self, longest: f32) -> $vector {
                let length = self.length();
                self * select(length > longest, longest / length, 1.0f32)
            }

            pub fn wrapped(self, size: f32) -> $vector {
                $vector { $($axis: self.$axis - (self.$axis / size).floor() * size),+ }
            }
        }

        impl Assign for $expand {
            fn __expand_assign_method(&mut self, scope: &Scope, value: Self) {
                $(self.$axis.__expand_assign_method(scope, value.$axis);)+
            }
        }

        impl $expand {
            pub fn __expand_add_method(self, scope: &Scope, other: Self) -> Self {
                Self { $($axis: self.$axis.__expand_add_method(scope, other.$axis)),+ }
            }

            pub fn __expand_sub_method(self, scope: &Scope, other: Self) -> Self {
                Self { $($axis: self.$axis.__expand_sub_method(scope, other.$axis)),+ }
            }

            pub fn __expand_mul_method(self, scope: &Scope, scale: NativeExpand<f32>) -> Self {
                Self { $($axis: self.$axis.__expand_mul_method(scope, scale)),+ }
            }

            pub fn __expand_div_method(self, scope: &Scope, scale: NativeExpand<f32>) -> Self {
                let one = 1.0f32.into_expand(scope);
                self.__expand_mul_method(scope, one.__expand_div_method(scope, scale))
            }

            pub fn __expand_neg_method(self, scope: &Scope) -> Self {
                self.__expand_mul_method(scope, (-1.0f32).into_expand(scope))
            }

            pub fn __expand_add_assign_method(&mut self, scope: &Scope, other: Self) {
                $(self.$axis.__expand_add_assign_method(scope, other.$axis);)+
            }

            pub fn __expand_sub_assign_method(&mut self, scope: &Scope, other: Self) {
                $(self.$axis.__expand_sub_assign_method(scope, other.$axis);)+
            }
        }

        impl Add for $vector {
            type Output = Self;

            fn add(self, other: Self) -> Self {
                Self { $($axis: self.$axis + other.$axis),+ }
            }
        }

        impl Sub for $vector {
            type Output = Self;

            fn sub(self, other: Self) -> Self {
                Self { $($axis: self.$axis - other.$axis),+ }
            }
        }

        impl Mul<f32> for $vector {
            type Output = Self;

            fn mul(self, scale: f32) -> Self {
                Self { $($axis: self.$axis * scale),+ }
            }
        }

        impl Div<f32> for $vector {
            type Output = Self;

            fn div(self, scale: f32) -> Self {
                Self { $($axis: self.$axis / scale),+ }
            }
        }

        impl Neg for $vector {
            type Output = Self;

            fn neg(self) -> Self {
                self * -1.0
            }
        }

        impl AddAssign for $vector {
            fn add_assign(&mut self, other: Self) {
                *self = *self + other;
            }
        }

        impl SubAssign for $vector {
            fn sub_assign(&mut self, other: Self) {
                *self = *self - other;
            }
        }

        #[device_fn]
        impl ColumnLoad for $vector {
            fn load(words: &Words, at: u32) -> $vector {
                $vector { $($axis: f32::reinterpret(words.get(at + $at))),+ }
            }

            fn store(words: &mut Words, at: u32, value: $vector) {
                $(words.set(at + $at, u32::reinterpret(value.$axis));)+
            }

            fn vacant(value: &$vector) -> bool {
                let mut bits = 0u32;
                $(bits |= u32::reinterpret(value.$axis);)+
                bits == 0
            }
        }

        #[device_fn]
        impl Given for $vector {
            fn fits(amount: &$vector) -> bool {
                let mut fits = true;
                $(fits = fits && in_range(amount.$axis);)+
                fits
            }

            fn give(amount: &$vector, words: &AtomicWords, at: u32) {
                $(
                    add_decimal(
                        words,
                        at + comptime!($at * DECIMAL_LIMBS as u32),
                        amount.$axis,
                    );
                )+
            }
        }

        impl Giveable for $vector {
            const KIND: GiftKind = GiftKind::Decimal;
        }

        impl Column for $vector {
            const WORDS: usize = $words;
            const MEASURE: Measure = Measure::Reading;
            type Host = $vector;

            fn encode(host: $vector, words: &mut Vec<u32>) {
                words.extend([$(host.$axis.to_bits()),+]);
            }

            fn decode(words: &[u32]) -> $vector {
                $vector { $($axis: f32::from_bits(words[$at])),+ }
            }
        }
    };
}

vector!(Vec2, Vec2Expand, 2; x = 0, y = 1);
vector!(Vec3, Vec3Expand, 3; x = 0, y = 1, z = 2);

#[device_fn]
impl Spot for Vec2 {
    fn lifted(&self) -> Vec3 {
        Vec3 {
            x: self.x,
            y: self.y,
            z: 0.0f32,
        }
    }

    fn between(origin: &Vec2, spot: &Vec2) -> Vec2 {
        *spot - *origin
    }
}

#[device_fn]
impl Spot for Vec3 {
    fn lifted(&self) -> Vec3 {
        *self
    }

    fn between(origin: &Vec3, spot: &Vec3) -> Vec3 {
        *spot - *origin
    }
}
