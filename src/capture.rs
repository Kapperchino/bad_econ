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
    Nsight,
    Instruments,
    Custom,
}

#[derive(Args)]
pub(super) struct CaptureArgs {
    #[command(flatten)]
    diagnostics: bad_econ::cli::Diagnostics,
    #[arg(long, value_enum)]
    tool: Tool,
    #[arg(long, help = "New directory for the native capture")]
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
            Tool::Nsight => {
                arguments.extend(
                    ["profile", "--trace=vulkan", "--sample=none", "--output"].map(String::from),
                );
                arguments.push(directory.join("native").display().to_string());
                PathBuf::from("nsys")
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
                PathBuf::from("xcrun")
            }
            Tool::Custom => self
                .program
                .clone()
                .context("--tool custom requires --program")?,
        };
        let program = self.program.clone().unwrap_or(native);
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
        arguments.push(
            executable
                .to_str()
                .context("executable path must be UTF-8")?
                .to_string(),
        );
        arguments.extend([
            "profile".to_owned(),
            "--database".to_owned(),
            std::path::absolute(self.diagnostics.db().path())?
                .to_string_lossy()
                .into_owned(),
        ]);
        if let Some(label) = &self.diagnostics.label {
            arguments.extend(["--label".into(), label.clone()]);
        }
        arguments.extend(self.profile_args.iter().cloned());
        Ok(Launch {
            tool: self.tool,
            program,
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
                let status = Command::new(&launch.program)
                    .env("BAD_ECON_CAPTURE", serde_json::to_string(&launch)?)
                    .args(&launch.arguments)
                    .status()
                    .with_context(|| {
                        format!(
                            "could not start {}. Use profile for built-in profiling",
                            launch.program.display()
                        )
                    })?;
                status
                    .success()
                    .then_some(())
                    .with_context(|| format!("capture failed with {status}"))?;
                Ok(())
            }
        }
    }
}
