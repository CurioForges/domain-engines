//! vision.cpp adapter: backend-type selection only (cpu/gpu/vulkan); the
//! high-level API exposes no device-index or sharding controls.

use serde_json::{json, Value};

use super::interface::{
    config_object, unsupported_control, BackendCapabilities, BackendControl, ControlError,
    Placement, ShardCapabilities,
};
use super::BackendId;

pub struct VisionControl;
pub static ADAPTER: VisionControl = VisionControl;

impl BackendControl for VisionControl {
    fn id(&self) -> BackendId {
        BackendId::Vision
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            device_selection: true,
            sharding: ShardCapabilities {
                layer: false,
                tensor: false,
            },
            unit_control: false,
            unit_actions: vec!["infer".to_string()],
        }
    }

    fn apply_placement(
        &self,
        placement: &Placement,
        native_config: &mut Value,
    ) -> Result<(), ControlError> {
        if placement.shard.is_some() {
            return Err(unsupported_control(
                BackendId::Vision,
                "sharding",
                "vision.cpp exposes a single backend_device; cross-card sharding is unavailable",
            ));
        }
        if placement.devices.is_empty() {
            return Ok(());
        }
        if placement.devices.len() != 1 {
            return Err(unsupported_control(
                BackendId::Vision,
                "device_selection",
                "vision.cpp selects one backend device",
            ));
        }
        let device = &placement.devices[0];
        let kind = device.kind.to_ascii_lowercase();
        if device.index != 0 && kind != "cpu" {
            return Err(unsupported_control(
                BackendId::Vision,
                "device_index",
                "vision.cpp backend_init(type) cannot select a device index",
            ));
        }
        let backend = match kind.as_str() {
            "cpu" => "cpu",
            "vulkan" => "vulkan",
            "gpu" | "cuda" | "metal" => "gpu",
            _ => {
                return Err(unsupported_control(
                    BackendId::Vision,
                    "device_kind",
                    format!("vision.cpp has no backend for device kind {kind}"),
                ));
            }
        };
        let config = config_object(native_config, "vision native_config")?;
        config.insert("backend".to_string(), json!(backend));
        Ok(())
    }
}
