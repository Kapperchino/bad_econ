use bad_econ_timing::{Log, Tag};
#[cfg(target_os = "macos")]
use {
    anyhow::{Context, Result},
    bad_econ_timing::LaneCount,
    std::sync::Arc,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Recording {
    Off,
    Lanes,
}
impl Recording {
    pub fn current() -> Self {
        match Log::current().is_some_and(|log| log.probes(Tag::current())) {
            true => Self::Lanes,
            false => Self::Off,
        }
    }
}

#[cfg(target_os = "macos")]
pub(super) struct Probes {
    shader: Arc<str>,
    sites: Vec<Site>,
}
#[cfg(target_os = "macos")]
struct Site {
    line: usize,
    kind: &'static str,
}
#[cfg(target_os = "macos")]
struct Loop {
    depth: usize,
    offset: usize,
}
#[cfg(target_os = "macos")]
impl Probes {
    const STRIDE: usize = 5;
    pub fn insert(source: &str, entry: &str, binding: usize) -> Result<(Self, String)> {
        let mut probes = Self {
            shader: entry.into(),
            sites: Vec::new(),
        };
        let (head, kernel) = source
            .split_once(&format!("kernel]] void {entry}("))
            .context("Metal entry for lane measurement")?;
        let (args, body) = kernel.split_once(") {").context("Metal kernel body")?;
        let mut code = format!(
            "{head}kernel]] void {entry}({args}, device atomic_uint* activity [[buffer({binding})]]) {{\n"
        );
        let first = head.lines().count();
        let entry = probes.site(first, "entry");
        Self::visit(&mut code, entry);
        let mut loops = Vec::<Loop>::new();
        for (index, line) in body.lines().enumerate() {
            let depth = line.len() - line.trim_start().len();
            let trimmed = line.trim();
            match trimmed {
                "while(true) {" => {
                    let offset = probes.site(first + index, "while");
                    loops.push(Loop { depth, offset });
                    code.push_str(&format!("uint trips{offset}=0u;\n{line}\n"));
                }
                "}" if loops.last().is_some_and(|current| current.depth == depth) => {
                    let offset = loops.pop().unwrap().offset;
                    Self::visit(&mut code, offset);
                    code.push_str(&format!("trips{offset}++;\n{line}\n"));
                    Self::count(&mut code, offset + 2, "1u");
                    Self::count(&mut code, offset + 3, &format!("uint(trips{offset}>=1u)"));
                    Self::count(&mut code, offset + 4, &format!("uint(trips{offset}>=2u)"));
                }
                test if test.starts_with("if (") && test.ends_with('{') => {
                    let offset = probes.site(first + index, "if");
                    Self::count(&mut code, offset + 2, "1u");
                    code.push_str(line);
                    code.push('\n');
                    Self::visit(&mut code, offset);
                }
                _ => {
                    code.push_str(line);
                    code.push('\n');
                }
            }
        }
        loops
            .is_empty()
            .then_some(())
            .context("unclosed Metal loop")?;
        Ok((probes, code))
    }
    fn site(&mut self, line: usize, kind: &'static str) -> usize {
        let offset = self.words();
        self.sites.push(Site { line, kind });
        offset
    }
    fn visit(code: &mut String, offset: usize) {
        Self::count(code, offset, "1u");
        code.push_str(&format!("if(simd_is_first()){{atomic_fetch_add_explicit(activity+{},1u,memory_order_relaxed);}}\n",offset+1));
    }
    fn count(code: &mut String, at: usize, value: &str) {
        code.push_str(&format!("{{uint lanes=simd_sum({value}); if(simd_is_first()){{atomic_fetch_add_explicit(activity+{at},lanes,memory_order_relaxed);}}}}\n"));
    }
    pub fn words(&self) -> usize {
        self.sites.len() * Self::STRIDE
    }
    pub fn record(&self, values: &[u32]) {
        if let Some(log) = Log::current() {
            let counts = self
                .sites
                .iter()
                .zip(values.chunks_exact(Self::STRIDE))
                .map(|(site, words)| LaneCount {
                    tag: Tag::current(),
                    shader: self.shader.clone(),
                    width: 32,
                    line: site.line,
                    lines: 1,
                    kind: site.kind,
                    logs: 1,
                    active: words[0].into(),
                    visits: words[1].into(),
                    reached: (site.kind != "entry").then_some(words[2].into()),
                    first: (site.kind == "while").then_some(words[3].into()),
                    second: (site.kind == "while").then_some(words[4].into()),
                    divisions: 0,
                    statements: 1,
                })
                .collect();
            log.record_lanes(Ok(counts));
        }
    }
}
