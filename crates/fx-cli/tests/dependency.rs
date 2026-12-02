//! The filter layer is opt-in: `fastconv-cli` must not depend on it, while
//! `fastconv-fx` must depend on it for its validation wiring.

use std::process::Command;

const CLI_MANIFEST: &str = include_str!("../../cli/Cargo.toml");

fn dependency_tree(package: &str) -> Result<String, String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let output = Command::new(cargo)
        .args([
            "tree", "-p", package, "--edges", "normal", "--depth", "1", "--prefix", "none",
        ])
        .output()
        .map_err(|err| format!("failed to run cargo tree: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "cargo tree -p {package} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

#[test]
fn fastconv_cli_manifest_has_no_filter_dependency() {
    assert!(
        !CLI_MANIFEST.contains("fastconv-filters"),
        "crates/cli/Cargo.toml must not depend on fastconv-filters"
    );
    for dependency in ["fastconv-domain", "fastconv-probe", "fastconv-pipeline"] {
        assert!(
            CLI_MANIFEST.contains(dependency),
            "crates/cli/Cargo.toml must still declare {dependency}"
        );
    }
}

#[test]
fn dependency_graph_matches_the_filter_layering() -> Result<(), String> {
    let cli = dependency_tree("fastconv-cli")?;
    assert!(
        !cli.contains("fastconv-filters"),
        "fastconv-cli dependency tree contains fastconv-filters: {cli}"
    );
    let fx = dependency_tree("fastconv-fx")?;
    assert!(
        fx.contains("fastconv-filters"),
        "fastconv-fx must wire fastconv-filters: {fx}"
    );
    Ok(())
}
