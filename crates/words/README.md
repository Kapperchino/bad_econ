# bad_econ_words

What host code and GPU code share: enums stored as `u32` codes, 64-bit amounts stored as two `u32` words, and the attributes by which things are grouped. It holds no GPU code. [bad_econ_compute](../compute/README.md), [bad_econ_core](../core/README.md) and the economy crates build on it.

## Codes

`word_codes!` in [codes.rs](src/codes.rs) declares an enum whose variants each have a fixed `u32`:

- Every variant needs its number. `=> NAME` after it also declares a `u32` constant for the variant.
- The numbers end up in saved worlds and in GPU code, so do not change the number of a variant that is in use.
- The macro adds `ALL`, conversions to `u32` and `u64`, and `TryFrom` back. An unknown number is an error that names the enum.
- You write the derives. The enum has to be `Copy`, because `WordCode` requires it.
- `WordCode::optional` reads 0 as nothing. Only use it for an enum that has no variant 0.

A column holds such an enum as `Code<E>` from `bad_econ_core`.

## Ticks

`TickLayout` in [ticks.rs](src/ticks.rs) splits a `u64` into `low` and `high`. In a buffer the low word comes first, at `LOW`, and the high word at `HIGH`. Host code that packs amounts for the GPU should convert through it.

## Attributes

`attributes!` in [attributes.rs](src/attributes.rs) declares what the members of a group have in common:

```rust
attributes! {
    pub enum Likeness {
        Town: Strict,
        Landlord: Loose,
        Wealth: Fine,
    }
}
```

- `Strict`: members who differ in it are never in one group.
- `Loose`: members who differ in it share a group only when room runs short.
- `Fine`: divides groups further, as far as the number of groups allows.
- List the strict ones first and the fine ones last. Another order does not compile. Within a kind, the most important comes first.
- To add an attribute, add a line and give its value wherever the compiler asks for one. The grouping itself needs no change.

`grouped` divides a list of `Member`s on the host, for a world that is being made. On the GPU, [bad_econ_core](../core/README.md) does it.
