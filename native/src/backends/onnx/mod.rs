//! ONNX Runtime adapter: current C ABI uses the default CPU execution
//! provider; explicit EP/device placement and sharding are not exposed yet.

mod discovery;

use serde_json::Value;

use super::interface::{
    unsupported_control, BackendCapabilities, BackendControl, BackendController, ControlError,
    ModelPlan, Placement, ShardCapabilities,
};
use super::BackendId;

pub struct OnnxControl;
pub static ADAPTER: OnnxControl = OnnxControl;

impl BackendControl for OnnxControl {
    fn id(&self) -> BackendId {
        BackendId::Onnx
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            device_selection: false,
            sharding: ShardCapabilities {
                layer: false,
                tensor: false,
            },
            unit_control: true,
            unit_actions: vec!["infer".to_string()],
        }
    }

    fn discover_model_plan(
        &self,
        controller: &BackendController,
        request: &crate::backends::ModelDiscoveryRequest,
    ) -> Result<ModelPlan, ControlError> {
        discovery::discover_onnx_chain(controller, request)
    }

    fn apply_placement(
        &self,
        placement: &Placement,
        _native_config: &mut Value,
    ) -> Result<(), ControlError> {
        if placement.shard.is_some() {
            return Err(unsupported_control(
                BackendId::Onnx,
                "sharding",
                "ONNX Runtime session in this adapter has no sharding plan",
            ));
        }
        if !placement.devices.is_empty() {
            return Err(unsupported_control(
                BackendId::Onnx,
                "device_selection",
                "this ONNX bridge does not configure Execution Providers yet",
            ));
        }
        Ok(())
    }
}
