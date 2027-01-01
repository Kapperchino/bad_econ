use super::{
    artifact::{MslCacheEntry, PipelineBuilder},
    pipelines::MetalCompiledKernel,
    shelf::SourceHash,
};
use bad_econ_timing::{LaneCapture, LaneCount, Tag};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLResourceOptions,
};
use std::{
    borrow::Cow,
    cmp::Reverse,
    fmt::Write,
    sync::{Arc, OnceLock},
};

const SLOT: usize = 30;
const STRIPES: usize = 256;
const LIMIT: usize = 128;
const FIELDS: usize = 4;

const HELPER: &str = r#"inline void count_lane_word(device atomic_uint *p, uint amount) {
    uint old = atomic_fetch_add_explicit(p, amount, memory_order_relaxed);
    if (old + amount < old) {
        atomic_fetch_add_explicit(p + 1u, 1u, memory_order_relaxed);
    }
}
inline void count_lane_visit(device atomic_uint *p) {
    uint n = simd_sum(1u);
    if (simd_is_first()) {
        count_lane_word(p, n);
        count_lane_word(p + 2u, 1u);
    }
}
"#;

#[derive(Debug)]
struct Site {
    line: usize,
    lines: usize,
    kind: &'static str,
    logs: usize,
}

impl Site {
    fn kind(line: &str) -> Option<&'static str> {
        match line.trim() {
            s if s.contains("[[kernel]]") => Some("entry"),
            s if s.starts_with("for(") => Some("for"),
            "}()) {" => Some("while"),
            s if s.starts_with("if(") => Some("if"),
            "else {" | "} else {" => Some("else"),
            _ => None,
        }
    }

    fn select(lines: &[&str], entry: usize) -> Vec<Self> {
        let mut stack = Vec::new();
        let mut sites = Vec::new();
        for (at, line) in lines.iter().enumerate().skip(entry) {
            for ch in line.bytes() {
                match ch {
                    b'{' => stack.push(at),
                    b'}' if let Some(start) = stack.pop()
                        && lines[start].trim_end().ends_with('{')
                        && let Some(kind) = Self::kind(lines[start]) =>
                    {
                        let logs = lines[start + 1..=at]
                            .iter()
                            .take_while(|s| !s.contains(['{', '}']))
                            .map(|s| s.matches(" log(").count())
                            .sum();
                        sites.push(Self {
                            line: start,
                            lines: at - start + 1,
                            kind,
                            logs,
                        });
                    }
                    _ => (),
                }
            }
        }
        sites.sort_by_key(|s| {
            (
                match s.kind {
                    "entry" => 0,
                    _ if s.logs > 0 => 1,
                    "for" | "while" => 2,
                    _ => 3,
                },
                Reverse(s.lines),
            )
        });
        sites.truncate(LIMIT);
        sites.sort_by_key(|s| s.line);
        sites
    }
}

#[derive(Debug)]
enum Source {
    Cached(SourceHash),
    Retained(String),
}

#[derive(Debug)]
pub(crate) struct Probe {
    entry: String,
    source: Source,
    loaded: OnceLock<Result<Instrumented, String>>,
}

#[derive(Debug)]
struct Instrumented {
    pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    shader: Arc<str>,
    sites: Arc<[Site]>,
}

impl Probe {
    pub(crate) fn retain(entry: &MslCacheEntry, cached: Option<SourceHash>) -> Arc<Self> {
        let source = match cached {
            Some(key) if !LaneCapture::enabled() => Source::Cached(key),
            _ => Source::Retained(entry.source.clone()),
        };
        Arc::new(Self {
            entry: entry.entrypoint_name.clone(),
            source,
            loaded: OnceLock::new(),
        })
    }

    fn build(
        &self,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        kernel: &MetalCompiledKernel,
    ) -> Result<Instrumented, String> {
        let builder = PipelineBuilder {
            device: device.clone(),
        };
        let original = match &self.source {
            Source::Retained(text) => Cow::Borrowed(text.as_str()),
            Source::Cached(key) => {
                Cow::Owned(key.source(&builder.device_name()).ok_or_else(|| {
                    format!("{} is missing from the Metal source cache", self.entry)
                })?)
            }
        };
        let lines = original.lines().collect::<Vec<_>>();
        let entry = lines
            .iter()
            .position(|line| line.contains("[[kernel]]"))
            .ok_or_else(|| format!("{} has no Metal entry point", self.entry))?;
        let signature = lines[entry]
            .trim_end()
            .strip_suffix(") {")
            .filter(|s| !s.contains(&format!("[[buffer({SLOT})]]")))
            .ok_or_else(|| format!("{} has no free probe binding", self.entry))?;
        let sites = Site::select(&lines, entry);
        sites
            .first()
            .filter(|s| s.kind == "entry")
            .ok_or_else(|| format!("{} has an unsupported entry", self.entry))?;
        let group = signature
            .split_once("[[threadgroup_position_in_grid]]")
            .and_then(|(prefix, _)| prefix.split_whitespace().last())
            .map_or_else(|| "0u".to_owned(), |name| format!("{name}.x"));
        let mut source = String::with_capacity(original.len() + 8192);
        let mut remaining = sites.iter().enumerate().peekable();
        for (at, line) in lines.iter().enumerate() {
            if at == entry {
                source.push_str(HELPER);
                writeln!(
                    source,
                    "{signature}, device atomic_uint *lane_records [[buffer({SLOT})]]) {{"
                )
                .unwrap();
                writeln!(
                    source,
                    "uint lane_stripe = ({group} % {STRIPES}u) * {}u;",
                    sites.len() * FIELDS
                )
                .unwrap();
            } else {
                writeln!(source, "{line}").unwrap();
            }
            if let Some((index, _)) = remaining.next_if(|(_, site)| site.line == at) {
                writeln!(
                    source,
                    "count_lane_visit(lane_records + lane_stripe + {}u);",
                    index * FIELDS
                )
                .unwrap();
            }
        }
        let pipeline = builder
            .create_pipeline(&source, &self.entry, kernel.cube_dim)
            .map_err(|error| format!("{}: {error:?}", self.entry))?;
        Ok(Instrumented {
            pipeline,
            shader: format!("{}_{}", self.entry, original.len()).into(),
            sites: sites.into(),
        })
    }
}

pub(crate) struct Counters {
    tag: Tag,
    shader: Arc<str>,
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    sites: Arc<[Site]>,
    width: usize,
}

impl Counters {
    pub(crate) fn bind(
        tag: Tag,
        kernel: &mut MetalCompiledKernel,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        slots: usize,
    ) -> Result<Self, String> {
        let probe = &kernel.probe;
        (slots <= SLOT)
            .then_some(())
            .ok_or_else(|| format!("{} uses all Metal buffer slots", probe.entry))?;
        let instrumented = probe
            .loaded
            .get_or_init(|| probe.build(device, kernel))
            .as_ref()
            .map_err(Clone::clone)?;
        let bytes = STRIPES * FIELDS * instrumented.sites.len() * size_of::<u32>();
        let buffer = device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or("lane counter allocation")?;
        unsafe {
            buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .write_bytes(0, bytes);
            encoder.setBuffer_offset_atIndex(Some(&buffer), 0, SLOT);
        }
        kernel.pipeline = instrumented.pipeline.clone();
        Ok(Self {
            tag,
            shader: instrumented.shader.clone(),
            buffer,
            sites: instrumented.sites.clone(),
            width: kernel.pipeline.threadExecutionWidth(),
        })
    }

    pub(crate) fn read(self) -> Vec<LaneCount> {
        let rows = unsafe {
            std::slice::from_raw_parts(
                self.buffer.contents().as_ptr().cast::<[u32; FIELDS]>(),
                STRIPES * self.sites.len(),
            )
        };
        let value = |lo: u32, hi: u32| (u64::from(hi) << 32) | u64::from(lo);
        self.sites
            .iter()
            .enumerate()
            .map(|(at, site)| {
                let records = rows.iter().skip(at).step_by(self.sites.len());
                LaneCount {
                    tag: self.tag,
                    shader: self.shader.clone(),
                    width: self.width,
                    line: site.line + 1,
                    lines: site.lines,
                    logs: site.logs,
                    kind: site.kind,
                    active: records.clone().map(|r| value(r[0], r[1])).sum(),
                    visits: records.map(|r| value(r[2], r[3])).sum(),
                }
            })
            .collect()
    }
}
