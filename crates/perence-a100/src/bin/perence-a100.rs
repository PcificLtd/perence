use perence_a100::weights::Format;

fn main() -> anyhow::Result<()> {
    perence_a100::runtime::start(Format::Int8)
}
