use perence_a100::weights::Format;

fn main() -> anyhow::Result<()> {
    perence_a100::eval::execute(Format::Fp8, "H100")
}
