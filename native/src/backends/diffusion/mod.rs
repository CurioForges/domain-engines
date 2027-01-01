//! stable-diffusion.cpp adapter: module device assignment and layer/row split.

use serde_json::{json, Value};

use super::interface::{
    config_object, invalid_native_config, unsupported_control, BackendCapabilities, BackendControl,
    ControlError, Placement, ShardCapabilities, ShardMode,
};
use super::BackendId;

pub struct DiffusionControl;
pub static ADAPTER: DiffusionControl = DiffusionControl;

impl BackendControl for DiffusionControl {
    fn id(&self) -> BackendId {
        BackendId::Diffusion
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            device_selection: true,
            sharding: ShardCapabilities {
                layer: true,
                tensor: true,
            },
            unit_control: true,
            unit_actions: vec!["infer".to_string()],
        }
    }

    fn apply_placement(
        &self,
        placement: &Placement,
        native_config: &mut Value,
    ) -> Result<(), ControlError> {
        if placement.devices.is_empty() && placement.shard.is_none() {
            return Ok(());
        }
        let config = config_object(native_config, "diffusion native_config")?;
        if !config
            .get("context_options")
            .map(Value::is_object)
            .unwrap_or(true)
        {
            return Err(invalid_native_config(
                "diffusion context_options must be a JSON object",
            ));
        }
        let mut options = config
            .get("context_options")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let options = config_object(&mut options, "diffusion context_options")?;
        let mut devices = placement.devices.clone();
        if let Some(shard) = &placement.shard {
            if !shard.native.is_null() && !shard.native.is_object() {
                return Err(invalid_native_config(
                    "diffusion shard.native must be a JSON object",
                ));
            }
            if !shard.tensor_split.is_empty() {
                return Err(unsupported_control(
                    BackendId::Diffusion,
                    "shard:tensor_split",
                    "sd.cpp chooses relative split by available memory; tensor_split weights are not exposed by this adapter",
                ));
            }
            if let Some(native) = shard.native.as_object() {
                for (key, value) in native {
                    options.insert(key.clone(), value.clone());
                }
            }
            if let Some(main_device) = shard.main_device {
                if (main_device as usize) < devices.len() {
                    let main = devices.remove(main_device as usize);
                    devices.insert(0, main);
                }
            }
            let names: Vec<String> = devices.iter().map(|device| device.native_name()).collect();
            options.insert(
                "backend".to_string(),
                json!(format!("diffusion={}", names.join("&"))),
            );
            options.insert(
                "split_mode".to_string(),
                json!(match shard.mode {
                    ShardMode::Layer => "layer",
                    ShardMode::Tensor => "row",
                }),
            );
        } else {
            if devices.len() != 1 {
                return Err(unsupported_control(
                    BackendId::Diffusion,
                    "device_selection",
                    "single-device selection requires exactly one device",
                ));
            }
            options.insert(
                "backend".to_string(),
                json!(format!("diffusion={}", devices[0].native_name())),
            );
        }
        config.insert(
            "context_options".to_string(),
            Value::Object(options.clone()),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::interface::{DeviceRef, ShardPlan};

    #[test]
    fn shard_plan_maps_to_sd_backend_assignment() {
        let placement = Placement {
            devices: vec![DeviceRef::new("cuda", 0), DeviceRef::new("cuda", 1)],
            shard: Some(ShardPlan {
                mode: ShardMode::Tensor,
                tensor_split: vec![],
                main_device: Some(1),
                native: json!({}),
            }),
        };
        let mut config = json!({"model_path": "m.gguf", "context_options": {"n_threads": 2}});
        ADAPTER.apply_placement(&placement, &mut config).unwrap();
        assert_eq!(
            config["context_options"]["backend"],
            "diffusion=cuda1&cuda0"
        );
        assert_eq!(config["context_options"]["split_mode"], "row");
        assert_eq!(config["context_options"]["n_threads"], 2);
    }
}
