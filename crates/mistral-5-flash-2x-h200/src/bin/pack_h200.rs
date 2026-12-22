use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use mistral_5_flash_2x_h200::model_config::{ParallelMode, PrecisionProfile};
use mistral_5_flash_2x_h200::packer::{PackOptions, pack_model};

fn print_help() {
    println!(
        "pack_h200 --model-dir DIR --out-dir DIR [--precision tier-b|tier-a2|baseline|s1|smart-s2|smart-s2-fp8-lmhead] [--mode tp2|dcp2] [--split-vision] [--verify] [--no-verify]"
    );
}

fn parse_args<I>(args: I) -> Result<PackOptions>
where
    I: IntoIterator<Item = String>,
{
    let mut model_dir = None;
    let mut out_dir = None;
    let mut precision = PrecisionProfile::TierB;
    let mut mode = ParallelMode::Tp2;
    let mut split_vision = false;
    let mut verify = true;
    let mut args = args.into_iter();
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--model-dir" => {
                model_dir = Some(PathBuf::from(
                    args.next().context("--model-dir needs a value")?,
                ))
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(
                    args.next().context("--out-dir needs a value")?,
                ))
            }
            "--precision" => {
                precision = args.next().context("--precision needs a value")?.parse()?
            }
            "--mode" => mode = args.next().context("--mode needs a value")?.parse()?,
            "--split-vision" => split_vision = true,
            "--verify" => verify = true,
            "--no-verify" => verify = false,
            _ => bail!("unknown argument {argument}"),
        }
    }
    Ok(PackOptions {
        model_dir: model_dir.context("--model-dir is required")?,
        out_dir: out_dir.context("--out-dir is required")?,
        precision,
        mode,
        split_vision,
        verify,
        census_profile: None,
    })
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    if args
        .iter()
        .any(|argument| argument == "--help" || argument == "-h")
    {
        print_help();
        return Ok(());
    }
    let options = parse_args(args)?;
    let report = pack_model(&options)?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments() -> Vec<String> {
        ["--model-dir", "model", "--out-dir", "out"]
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn verification_defaults_on() {
        let options = parse_args(arguments()).unwrap();
        assert!(options.verify);
        assert!(options.census_profile.is_none());
    }

    #[test]
    fn verification_has_explicit_opt_out() {
        let mut args = arguments();
        args.push("--no-verify".into());
        let options = parse_args(args).unwrap();
        assert!(!options.verify);
    }
}
