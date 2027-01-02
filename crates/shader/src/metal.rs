use anyhow::{Context, Result};
use naga::{
    AddressSpace, Module,
    back::msl,
    proc::{BoundsCheckPolicies, BoundsCheckPolicy},
    valid::{GlobalUse, ValidationFlags, Validator},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    ReadWrite,
    Unused,
}

impl From<GlobalUse> for Access {
    fn from(usage: GlobalUse) -> Self {
        match (
            usage.intersects(GlobalUse::READ | GlobalUse::ATOMIC),
            usage.intersects(GlobalUse::WRITE | GlobalUse::ATOMIC),
        ) {
            (true, false) => Self::Read,
            (false, true) => Self::Write,
            (true, true) => Self::ReadWrite,
            (false, false) => Self::Unused,
        }
    }
}

pub struct Metal {
    pub entry: String,
    pub source: String,
    pub access: Vec<Access>,
}

impl Metal {
    pub fn compile(module: Module, buffers: usize) -> Result<Self> {
        let info = Validator::new(ValidationFlags::all(), msl::supported_capabilities())
            .validate(&module)?;
        let usage = info.get_entry_point(0);
        let mut bindings = msl::EntryPointResources::default();
        let mut access = vec![Access::ReadWrite; buffers];
        for (id, variable) in module.global_variables.iter() {
            if let Some(binding) = variable.binding {
                let used = Access::from(usage[id]);
                bindings.resources.insert(
                    binding,
                    msl::BindTarget {
                        buffer: Some(binding.binding.try_into()?),
                        mutable: matches!(used, Access::Write | Access::ReadWrite),
                        ..Default::default()
                    },
                );
                if let Some(slot) = access.get_mut(binding.binding as usize) {
                    *slot = used;
                }
            }
        }
        bindings.sizes_buffer = Some(bindings.resources.len().try_into()?);
        let name = module.entry_points[0].name.clone();
        let options = msl::Options {
            lang_version: (3, 0),
            per_entry_point_map: [(name, bindings)].into(),
            fake_missing_bindings: false,
            zero_initialize_workgroup_memory: false,
            bounds_check_policies: BoundsCheckPolicies {
                buffer: BoundsCheckPolicy::ReadZeroSkipWrite,
                ..Default::default()
            },
            ..Default::default()
        };
        let (source, translation) =
            msl::write_string(&module, &info, &options, &Default::default())?;
        let entry = translation
            .entry_point_names
            .into_iter()
            .next()
            .context("no compute entry point")??;
        let shared = module
            .global_variables
            .iter()
            .filter(|(id, variable)| {
                variable.space == AddressSpace::WorkGroup && !usage[*id].is_empty()
            })
            .count();
        let source = interface(&source, &entry, buffers, shared)?.replace(
            "metal::select(rhs, 1u, rhs == 0u)",
            "metal::select(rhs, decltype(rhs)(1), rhs == 0u)",
        );
        Ok(Self {
            entry,
            source,
            access,
        })
    }
}

fn interface(source: &str, entry: &str, buffers: usize, shared: usize) -> Result<String> {
    let start = format!("kernel void {entry}(");
    let (prefix, kernel) = source.split_once(&start).context("missing Metal kernel")?;
    let (header, attributes) = prefix.rsplit_once('\n').context("missing Metal header")?;
    let (arguments, body) = kernel.split_once(") {").context("missing Metal body")?;
    let scalar_binding = format!(" [[buffer({buffers})]]");
    let mut parameters = Vec::new();
    let mut locals = Vec::new();
    let mut scalars = None;
    let mut sizes = None;
    for parameter in arguments
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        match parameter {
            value if value.starts_with("threadgroup ") => {
                let (ty, name) = value
                    .split_once("& ")
                    .context("expected threadgroup reference")?;
                locals.push(format!("    {ty} {name};"));
            }
            value if value.starts_with("constant _mslBufferSizes& ") => {
                sizes = value.split_whitespace().nth(2);
            }
            value if value.ends_with(&scalar_binding) => {
                let declaration = value
                    .strip_prefix("device ")
                    .and_then(|value| value.strip_suffix(&scalar_binding))
                    .context("expected a scalar block")?;
                scalars = Some(
                    declaration
                        .split_once(" const& ")
                        .context("expected read-only scalar data")?,
                );
            }
            value => parameters.push(value.to_owned()),
        }
    }
    (locals.len() == shared)
        .then_some(())
        .context("unexpected Metal workgroup layout")?;
    let sizes = match sizes {
        Some(name) => {
            locals.push(format!("    constant auto& {name} = arguments.sizes;"));
            "_mslBufferSizes sizes;".to_owned()
        }
        None if buffers > 0 => format!("uint sizes[{buffers}];"),
        None => String::new(),
    };
    let fields = match scalars {
        Some((ty, name)) => {
            locals.push(format!("    constant auto& {name} = arguments.words;"));
            format!("{ty} words;")
        }
        None => String::new(),
    };
    parameters.push(format!(
        "constant EngineArguments& arguments{scalar_binding}"
    ));
    let parameters = parameters.join(", ");
    let locals = locals.join("\n");
    Ok(format!(
        "{header}
using namespace metal;
struct EngineArguments {{ {sizes} {fields} }};
{attributes}[[kernel]] void {entry}({parameters}) {{
{locals}{body}"
    ))
}
