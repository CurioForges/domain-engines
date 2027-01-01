//! audio.cpp adapter: single-device backend selection (no native sharding in
//! the audio.cpp C ABI used here).

use serde_json::{json, Value};

use super::interface::{
    config_object, unsupported_control, BackendCapabilities, BackendControl, ControlError,
    Placement, ShardCapabilities,
};
use super::BackendId;

pub struct AudioControl;
pub static ADAPTER: AudioControl = AudioControl;

impl BackendControl for AudioControl {
    fn id(&self) -> BackendId {
        BackendId::Audio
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
                BackendId::Audio,
                "sharding",
                "audio.cpp C ABI selects one backend/device per session; cross-card sharding is unavailable",
            ));
        }
        if placement.devices.is_empty() {
            return Ok(());
        }
        if placement.devices.len() != 1 {
            return Err(unsupported_control(
                BackendId::Audio,
                "device_selection",
                "audio.cpp supports one device per session",
            ));
        }
        let config = config_object(native_config, "audio native_config")?;
        let device = &placement.devices[0];
        config.insert("backend".to_string(), json!(device.kind));
        config.insert("device".to_string(), json!(device.index));
        Ok(())
    }
}
