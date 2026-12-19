//! The filter layer is opt-in: `fastconv-cli` must not depend on it, while
//! `fastconv-fx` wires both the validation crate and the resize kernel.

use std::process::Command;

const CLI_MANIFEST: &str = include_str!("../../cli/Cargo.toml");
const FX_MANIFEST: &str = include_str!("../Cargo.toml");

fn dependency_tree(package: &str, depth: Option<usize>) -> Result<String, String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_owned());
    let mut args = vec![
        "tree".to_owned(),
        "-p".to_owned(),
        package.to_owned(),
        "--edges".to_owned(),
        "normal".to_owned(),
        "--prefix".to_owned(),
        "none".to_owned(),
    ];
    if let Some(depth) = depth {
        args.push("--depth".to_owned());
        args.push(depth.to_string());
    }
    let output = Command::new(cargo)
        .args(&args)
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

/// True when the tree actually contains the package, not just a path that
/// happens to spell its name (cargo tree prints local checkout paths).
fn tree_contains_package(tree: &str, package: &str) -> bool {
    tree.lines()
        .any(|line| line.split_whitespace().next() == Some(package))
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
    let cli = dependency_tree("fastconv-cli", Some(1))?;
    assert!(
        !cli.contains("fastconv-filters"),
        "fastconv-cli dependency tree contains fastconv-filters: {cli}"
    );
    let fx = dependency_tree("fastconv-fx", Some(1))?;
    assert!(
        fx.contains("fastconv-filters"),
        "fastconv-fx must wire fastconv-filters: {fx}"
    );
    Ok(())
}

#[test]
fn manifests_keep_resize_out_of_every_non_filter_crate() {
    for (manifest, package) in [
        (CLI_MANIFEST, "fastconv-cli"),
        (include_str!("../../domain/Cargo.toml"), "fastconv-domain"),
        (include_str!("../../probe/Cargo.toml"), "fastconv-probe"),
        (
            include_str!("../../pipeline/Cargo.toml"),
            "fastconv-pipeline",
        ),
    ] {
        assert!(
            !manifest.contains("fc-resize"),
            "{package} must not declare fc-resize"
        );
    }
    assert!(
        include_str!("../../filters/Cargo.toml").contains("fc-resize"),
        "fastconv-filters owns the resize kernel"
    );
    // `fastconv-fx` reaches the kernel transitively through `fastconv-filters`;
    // it must never redeclare it locally (one implementation of the bridge).
    assert!(
        !FX_MANIFEST.contains("fc-resize"),
        "fastconv-fx must use fastconv-filters' resizers, not the kernel directly"
    );
}

#[test]
fn resize_kernel_is_absent_from_the_default_binary_trees() -> Result<(), String> {
    for package in [
        "fastconv-cli",
        "fastconv-domain",
        "fastconv-probe",
        "fastconv-pipeline",
    ] {
        let tree = dependency_tree(package, None)?;
        assert!(
            !tree_contains_package(&tree, "fc-resize"),
            "{package} pulled in fc-resize: {tree}"
        );
    }
    Ok(())
}

#[test]
fn resize_kernel_is_present_only_in_the_filter_and_fx_trees() -> Result<(), String> {
    for package in ["fastconv-filters", "fastconv-fx"] {
        let tree = dependency_tree(package, None)?;
        assert!(
            tree_contains_package(&tree, "fc-resize"),
            "{package} is missing fc-resize: {tree}"
        );
    }
    Ok(())
}
