//! GPU selection for hardware decoding.
//!
//! `gpu_device` in the config is an explicit render node (`/dev/dri/renderD129`).
//! If empty, the GPU the compositor draws with comes first when it is known: frames
//! decoded there can be shown without leaving video memory, and that GPU is awake
//! anyway. Then the other render nodes, lowest number first. No environment variables.

use std::path::{Path, PathBuf};

/// The GPU behind a DRM device number, as its sysfs path: the same for a GPU's card
/// node and its render node.
pub fn device_of_dev(dev: u64) -> Option<PathBuf> {
    if dev == 0 {
        return None;
    }
    let (major, minor) = (libc::major(dev), libc::minor(dev));
    std::fs::canonicalize(format!("/sys/dev/char/{major}:{minor}/device")).ok()
}

/// The GPU behind a DRM node (`/dev/dri/renderD128`), see [`device_of_dev`].
pub fn device_of_node(node: &Path) -> Option<PathBuf> {
    use std::os::unix::fs::MetadataExt;
    device_of_dev(std::fs::metadata(node).ok()?.rdev())
}

/// Whether the render node (or a link to it) belongs to an NVIDIA device (vendor 0x10de).
/// Only reads sysfs, never opens the device node.
pub fn node_is_nvidia(node: &Path) -> bool {
    device_of_node(node)
        .and_then(|dev| std::fs::read_to_string(dev.join("vendor")).ok())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("0x10de"))
}

/// Whether the GPU behind `node` is currently runtime-suspended (for example a hybrid
/// laptop dGPU in D3cold). Only reads sysfs (`power/runtime_status`), never opens the
/// device node.
pub fn node_is_suspended(node: &Path) -> bool {
    device_of_node(node).is_some_and(|dev| device_is_suspended(&dev))
}

fn device_is_suspended(sysfs_dev: &Path) -> bool {
    std::fs::read_to_string(sysfs_dev.join("power/runtime_status"))
        .ok()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("suspended"))
}

/// The render nodes to decode on, in the order to try them: only `explicit` if it is
/// set, otherwise the compositor's GPU (`compositor`, see [`device_of_dev`]) and then
/// the others. Never empty.
pub fn render_node_order(
    explicit: Option<&Path>,
    compositor: Option<&Path>,
) -> Result<Vec<PathBuf>, String> {
    if let Some(p) = explicit {
        use std::os::unix::fs::FileTypeExt;
        let meta = std::fs::metadata(p).map_err(|e| match e.kind() {
            std::io::ErrorKind::NotFound => format!("no such device: {}", p.display()),
            _ => format!("{}: {e}", p.display()),
        })?;
        if !meta.file_type().is_char_device() {
            return Err(format!("not a character device: {}", p.display()));
        }
        return Ok(vec![p.to_path_buf()]);
    }
    let mut nodes = render_nodes(Path::new("/dev/dri"))?;
    if nodes.is_empty() {
        return Err("no render node found".into());
    }
    if let Some(c) = compositor
        && let Some(own) = nodes
            .iter()
            .position(|n| device_of_node(n).as_deref() == Some(c))
    {
        let node = nodes.remove(own);
        nodes.insert(0, node);
    }
    Ok(nodes)
}

/// The render nodes in `dir`, lowest number first.
fn render_nodes(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let entries =
        std::fs::read_dir(dir).map_err(|_| format!("no {} (GPU unavailable)", dir.display()))?;
    let mut nodes: Vec<(u32, PathBuf)> = entries
        .filter_map(Result::ok)
        .filter_map(|e| {
            let name = e.file_name().into_string().ok()?;
            let n = name.strip_prefix("renderD")?.parse().ok()?;
            Some((n, e.path()))
        })
        .collect();
    nodes.sort_by_key(|(n, _)| *n);
    Ok(nodes.into_iter().map(|(_, p)| p).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_missing_device_is_error() {
        assert!(render_node_order(Some(Path::new("/nonexistent/renderD128")), None).is_err());
    }

    #[test]
    fn explicit_non_char_device_is_rejected() {
        let dir = std::env::temp_dir().join(format!("nsc-nonchar-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("renderD128");
        std::fs::write(&file, b"").unwrap();
        let err_file = render_node_order(Some(&file), None).unwrap_err();
        assert!(err_file.contains("character device"), "{err_file}");
        let err_dir = render_node_order(Some(&dir), None).unwrap_err();
        assert!(err_dir.contains("character device"), "{err_dir}");
        // /dev/null is a real char device everywhere on Linux.
        if Path::new("/dev/null").exists() {
            assert_eq!(
                render_node_order(Some(Path::new("/dev/null")), None).unwrap(),
                vec![PathBuf::from("/dev/null")]
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn runtime_status_detects_suspended_gpu_without_opening_dri() {
        let dir = std::env::temp_dir().join(format!("nsc-rtpm-{}", std::process::id()));
        let power = dir.join("power");
        std::fs::create_dir_all(&power).unwrap();
        assert!(!device_is_suspended(&dir));
        std::fs::write(power.join("runtime_status"), "suspended\n").unwrap();
        assert!(device_is_suspended(&dir));
        std::fs::write(power.join("runtime_status"), "active\n").unwrap();
        assert!(!device_is_suspended(&dir));
        std::fs::write(power.join("runtime_status"), "unsupported\n").unwrap();
        assert!(!device_is_suspended(&dir));
        assert!(!node_is_suspended(Path::new("/nonexistent/renderD128")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn picks_lowest_render_node() {
        let dir = std::env::temp_dir().join(format!("nsc-dri-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for n in ["renderD129", "renderD128", "card0"] {
            std::fs::write(dir.join(n), b"").unwrap();
        }
        assert_eq!(
            render_nodes(&dir).unwrap(),
            [dir.join("renderD128"), dir.join("renderD129")]
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_gpu_is_the_same_through_any_of_its_nodes() {
        assert_eq!(device_of_dev(0), None);
        assert_eq!(device_of_node(Path::new("/nonexistent/renderD128")), None);
        // on a machine with a GPU: its render node leads to a device, and with that device
        // as the compositor's, its node is tried first and the others still follow
        let Ok(nodes) = render_nodes(Path::new("/dev/dri")) else {
            return;
        };
        for node in &nodes {
            let Some(dev) = device_of_node(node) else {
                continue;
            };
            let order = render_node_order(None, Some(&dev)).unwrap();
            assert_eq!(device_of_node(&order[0]).as_deref(), Some(dev.as_path()));
            assert_eq!(order.len(), nodes.len());
            // an explicit node is the only one
            assert_eq!(
                render_node_order(Some(node), Some(&dev)).unwrap(),
                std::slice::from_ref(node)
            );
        }
        if let Ok(order) = render_node_order(None, None) {
            assert_eq!(order, nodes, "nothing known: lowest number first");
        }
    }
}
