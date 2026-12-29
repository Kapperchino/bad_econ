use crate::write_output;
use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use serde::Serialize;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Clone, Copy, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
enum Tool {
    Portable,
    Nsight,
    Instruments,
    Custom,
}

#[derive(Args)]
pub(super) struct CaptureArgs {
    #[arg(long, value_enum, default_value_t = Tool::Portable)]
    tool: Tool,
    #[arg(
        long,
        help = "New directory for the launch plan, portable reports and native capture"
    )]
    directory: PathBuf,
    #[arg(long, help = "Executable for custom or an override for a native tool")]
    program: Option<PathBuf>,
    #[arg(
        long,
        help = "Instruments template name or file (default Metal System Trace)"
    )]
    template: Option<String>,
    #[arg(
        long = "tool-arg",
        help = "Repeat for each profiler argument. Use {dir} for the output directory"
    )]
    tool_args: Vec<String>,
    #[arg(long, help = "Print the launch plan without running it")]
    dry_run: bool,
    #[arg(last = true, help = "Options for profile, after --")]
    profile_args: Vec<String>,
}

#[derive(Serialize)]
struct Launch {
    tool: Tool,
    program: PathBuf,
    arguments: Vec<String>,
}

impl CaptureArgs {
    fn launch(&self, directory: &Path) -> Result<Launch> {
        (matches!(self.tool, Tool::Instruments) || self.template.is_none())
            .then_some(())
            .context("--template requires --tool instruments")?;
        let executable = std::env::current_exe()?;
        let mut arguments = Vec::new();
        let native = match self.tool {
            Tool::Portable => {
                (self.program.is_none() && self.tool_args.is_empty())
                    .then_some(())
                    .context("choose a native tool or custom to pass profiler options")?;
                None
            }
            Tool::Nsight => {
                arguments.extend(
                    ["profile", "--trace=vulkan", "--sample=none", "--output"].map(String::from),
                );
                arguments.push(directory.join("native").display().to_string());
                Some(PathBuf::from("nsys"))
            }
            Tool::Instruments => {
                arguments.extend(
                    [
                        "xctrace",
                        "record",
                        "--template",
                        self.template.as_deref().unwrap_or("Metal System Trace"),
                        "--output",
                    ]
                    .map(String::from),
                );
                arguments.push(directory.join("native.trace").display().to_string());
                Some(PathBuf::from("xcrun"))
            }
            Tool::Custom => Some(
                self.program
                    .clone()
                    .context("--tool custom requires --program")?,
            ),
        };
        let program = self.program.clone().or(native);
        let directory_name = directory
            .to_str()
            .context("capture directory must be UTF-8")?;
        arguments.extend(
            self.tool_args
                .iter()
                .map(|arg| arg.replace("{dir}", directory_name)),
        );
        if matches!(self.tool, Tool::Instruments) {
            arguments.extend(["--launch", "--"].map(String::from));
        }
        if program.is_some() {
            arguments.push(
                executable
                    .to_str()
                    .context("executable path must be UTF-8")?
                    .to_string(),
            );
        }
        arguments.extend(["profile", "--submissions"].map(String::from));
        arguments.push(directory.join("submissions.json").display().to_string());
        arguments.push("--timeline".into());
        arguments.push(directory.join("timeline.json").display().to_string());
        arguments.extend(self.profile_args.iter().cloned());
        Ok(Launch {
            tool: self.tool,
            program: program.unwrap_or(executable),
            arguments,
        })
    }

    pub(super) fn run(self) -> Result<()> {
        let directory = std::path::absolute(&self.directory)?;
        let launch = self.launch(&directory)?;
        match self.dry_run {
            true => write_output(None, &launch),
            false => {
                if let Some(parent) = directory.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::create_dir(&directory).with_context(|| {
                    format!("choose a new capture directory at {}", directory.display())
                })?;
                write_output(Some(&directory.join("launch.json")), &launch)?;
                let status = Command::new(&launch.program)
                    .args(&launch.arguments)
                    .status()
                    .with_context(|| {
                        format!(
                            "could not start {}. Use --tool portable for built-in profiling",
                            launch.program.display()
                        )
                    })?;
                status
                    .success()
                    .then_some(())
                    .with_context(|| format!("capture failed with {status}"))?;
                for name in ["submissions.json", "timeline.json"] {
                    let path = directory.join(name);
                    path.is_file()
                        .then_some(())
                        .with_context(|| format!("capture did not produce {}", path.display()))?;
                }
                Ok(())
            }
        }
    }
}
