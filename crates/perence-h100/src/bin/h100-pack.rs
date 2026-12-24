use perence_a100::weights::Format;

fn main() -> anyhow::Result<()> {
    Format::Fp8.run_packer(env!("CARGO_BIN_NAME"))
}
