//! whisper.cpp adapter: GPU toggle plus single gpu_device index; no sharding.

use serde_json::{json, Value};

use super::interface::{
    config_object, unsupported_control, BackendCapabilities, BackendControl, ControlError,
    Placement, ShardCapabilities,
};
use super::BackendId;

pub struct WhisperControl;
pub static ADAPTER: WhisperControl = WhisperControl;

impl BackendControl for WhisperControl {
    fn id(&self) -> BackendId {
        BackendId::Whisper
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
                BackendId::Whisper,
                "sharding",
                "whisper.cpp context exposes only use_gpu/gpu_device; model sharding is unavailable",
            ));
        }
        if placement.devices.is_empty() {
            return Ok(());
        }
        if placement.devices.len() != 1 {
            return Err(unsupported_control(
                BackendId::Whisper,
                "device_selection",
                "whisper.cpp supports one device per context",
            ));
        }
        let config = config_object(native_config, "whisper native_config")?;
        let device = &placement.devices[0];
        if device.kind.eq_ignore_ascii_case("cpu") {
            config.insert("use_gpu".to_string(), json!(false));
        } else {
            config.insert("use_gpu".to_string(), json!(true));
            config.insert("gpu_device".to_string(), json!(device.index));
        }
        Ok(())
    }
}
