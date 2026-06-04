use anyhow::Result;
use clap::Parser;

fn main() -> Result<()> {
    let args = wgpu_compute_demo::Args::parse();
    let stats = pollster::block_on(wgpu_compute_demo::run(args))?;

    if stats
        .iter()
        .any(|stats| matches!(stats.verified, Some(false)))
    {
        std::process::exit(2);
    }

    Ok(())
}
