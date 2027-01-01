//! Model-plan discovery and manifest fallback.
//!
//! `ExecutionSession` executes a `ModelPlan` but does not guess one from a
//! model file. This module is the explicit boundary between "the model
//! package/backend tells us its units" and the generic control runtime.
//!
//! - ONNX adapter: when a model is already exported as a directory of unit
//!   `.onnx` files, query each unit through the optional native
//!   `atelier_backend_describe_model` export, match output tensor names to the
//!   next unit's input tensor name, and build the plan + input bindings.
//! - Manifest fallback: `load_model_plan_manifest` reads a caller-supplied
//!   `ModelPlan` JSON. The manifest is validated by `BackendController::prepare`.
//! - Backends without a native model-contract provider return
//!   `UnsupportedModelContract`, never a guessed plan.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

use super::{adapter, BackendController, BackendId, ControlError, ModelPlan};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDiscoveryRequest {
    pub model_id: String,
    pub backend: BackendId,
    /// For ONNX chain discovery this is a directory containing unit `.onnx`
    /// files. For fallback paths it is the caller's model path.
    pub model_path: PathBuf,
    #[serde(default)]
    pub options: Value,
}

/// Discover a model's `ModelPlan` from a native model contract.
///
/// This is the only entry point a scheduler needs: it hands a
/// `ModelDiscoveryRequest` to the provider. For ONNX it scans a directory of
/// unit files, calls the native metadata probe and links units by their actual
/// output→input tensor names. Other adapters currently have no auto provider
/// and return `UnsupportedModelContract`; they can still execute an explicitly
/// supplied manifest through `load_model_plan_manifest`.
pub fn discover_model_plan(
    controller: &BackendController,
    request: &ModelDiscoveryRequest,
) -> Result<ModelPlan, ControlError> {
    adapter(request.backend).discover_model_plan(controller, request)
}

/// Manifest fallback: a model package can ship a `ModelPlan` JSON when no
/// native discovery provider exists. It is parsed here and fully validated by
/// `BackendController::prepare`.
pub fn load_model_plan_manifest(path: &Path) -> Result<ModelPlan, ControlError> {
    let raw = std::fs::read_to_string(path).map_err(|error| ControlError::Library {
        message: format!("read model plan manifest {}: {error}", path.display()),
    })?;
    serde_json::from_str(&raw).map_err(|error| ControlError::InvalidPlan {
        message: format!("parse model plan manifest {}: {error}", path.display()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn manifest_fallback_rejects_invalid_json_shape() {
        let temporary = std::env::temp_dir().join("atelier-model-plan-invalid.json");
        std::fs::write(&temporary, b"not-json").unwrap();
        assert!(matches!(
            load_model_plan_manifest(&temporary),
            Err(ControlError::InvalidPlan { .. })
        ));
        let _ = std::fs::remove_file(temporary);
    }

    #[test]
    fn discovery_request_round_trips() {
        let request: ModelDiscoveryRequest = serde_json::from_value(json!({
            "model_id": "mnist",
            "backend": "onnxruntime",
            "model_path": "fixtures/onnx/mnist_split",
            "options": {"threads": 2}
        }))
        .unwrap();
        assert_eq!(request.backend, BackendId::Onnx);
        assert_eq!(request.options["threads"], 2);
    }
}
