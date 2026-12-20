#[path = "../../perence-pro6000/src/main.rs"]
mod pro;

fn main() -> anyhow::Result<()> {
    for (name, default) in [
        ("QWEN4_PRO6000_SOLO_WINDOW", "1"),
        ("QWEN4_L2_ARENA_MODE", "ssm-shared"),
    ] {
        if std::env::var_os(name).is_none() {
            unsafe { std::env::set_var(name, default) };
        }
    }
    eprintln!(
        "V5.1 trial | solo_window={:?} arena={:?}",
        std::env::var_os("QWEN4_PRO6000_SOLO_WINDOW"),
        std::env::var_os("QWEN4_L2_ARENA_MODE")
    );
    pro::main()
}
