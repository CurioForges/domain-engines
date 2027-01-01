//! llama.cpp adapter: device selection, layer split and tensor/row split.

use serde_json::{json, Value};

use super::interface::{
    config_object, invalid_native_config, unsupported_control, BackendCapabilities, BackendControl,
    ControlError, DeviceMemory, DeviceRef, Placement, PlacementPolicy, ShardCapabilities,
    ShardMode,
};
use super::BackendId;

pub struct LlamaControl;
pub static ADAPTER: LlamaControl = LlamaControl;

impl BackendControl for LlamaControl {
    fn id(&self) -> BackendId {
        BackendId::Llama
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            device_selection: true,
            sharding: ShardCapabilities {
                layer: true,
                tensor: true,
            },
            unit_control: false,
            unit_actions: vec!["infer".to_string()],
        }
    }

    fn placement_policy(&self) -> Option<PlacementPolicy> {
        Some(select_cuda)
    }

    fn apply_placement(
        &self,
        placement: &Placement,
        native_config: &mut Value,
    ) -> Result<(), ControlError> {
        if placement.devices.is_empty() && placement.shard.is_none() {
            return Ok(());
        }
        let config = config_object(native_config, "llama native_config")?;
        if let Some(shard) = &placement.shard {
            if !shard.native.is_null() && !shard.native.is_object() {
                return Err(invalid_native_config(
                    "llama shard.native must be a JSON object",
                ));
            }
        }
        let devices: Vec<Value> = placement
            .devices
            .iter()
            .map(|device| json!(device.native_name()))
            .collect();
        if !devices.is_empty() {
            config.insert("devices".to_string(), Value::Array(devices));
            if placement
                .devices
                .iter()
                .any(|device| !device.kind.eq_ignore_ascii_case("cpu"))
            {
                config.entry("n_gpu_layers").or_insert_with(|| json!(-1));
            }
        }
        if let Some(shard) = &placement.shard {
            if let Some(native) = shard.native.as_object() {
                for (key, value) in native {
                    config.insert(key.clone(), value.clone());
                }
            }
            let split = match shard.mode {
                ShardMode::Layer => "layer",
                ShardMode::Tensor => "row",
            };
            config.insert("split_mode".to_string(), json!(split));
            if shard.tensor_split.is_empty() {
                let weights: Vec<f32> =
                    vec![1.0 / placement.devices.len() as f32; placement.devices.len()];
                config.insert("tensor_split".to_string(), json!(weights));
            } else {
                config.insert("tensor_split".to_string(), json!(shard.tensor_split));
            }
            if let Some(main_device) = shard.main_device {
                config.insert("main_gpu".to_string(), json!(main_device));
            }
        } else if placement.devices.len() > 1 {
            return Err(unsupported_control(
                BackendId::Llama,
                "placement",
                "multiple devices require a shard plan",
            ));
        }
        Ok(())
    }
}

fn select_cuda(devices: &[DeviceMemory]) -> Result<Placement, ControlError> {
    let (device, index) = devices
        .iter()
        .filter_map(|device| {
            let name = device.name.to_ascii_lowercase();
            let index = name.strip_prefix("cuda")?.parse::<u32>().ok()?;
            Some((device, index))
        })
        .max_by_key(|(device, _)| device.free_bytes)
        .ok_or_else(|| {
            unsupported_control(
                BackendId::Llama,
                "automatic_placement",
                "no CUDA device is visible to the bridge",
            )
        })?;
    Ok(Placement {
        devices: vec![DeviceRef::named("cuda", index, &device.name)],
        shard: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::interface::{DeviceRef, ShardPlan};

    fn placement() -> Placement {
        Placement {
            devices: vec![DeviceRef::new("cuda", 0), DeviceRef::new("cuda", 1)],
            shard: Some(ShardPlan {
                mode: ShardMode::Layer,
                tensor_split: vec![0.6, 0.4],
                main_device: Some(1),
                native: json!({"n_gpu_layers": -1}),
            }),
        }
    }

    #[test]
    fn placement_becomes_native_llama_split_fields() {
        let mut config = json!({"model_path": "m.gguf", "n_gpu_layers": 0});
        ADAPTER.apply_placement(&placement(), &mut config).unwrap();
        assert_eq!(config["split_mode"], "layer");
        assert_eq!(config["devices"], json!(["cuda0", "cuda1"]));
        let split = config["tensor_split"].as_array().unwrap();
        assert!((split[0].as_f64().unwrap() - 0.6).abs() < 1e-5);
        assert!((split[1].as_f64().unwrap() - 0.4).abs() < 1e-5);
        assert_eq!(config["main_gpu"], 1);
        assert_eq!(config["n_gpu_layers"], -1);
        assert_eq!(config["model_path"], "m.gguf");
    }
}
