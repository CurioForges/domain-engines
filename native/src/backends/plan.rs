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
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::interface::{
    BackendController, BackendId, ComputeUnitSpec, ControlError, ModelPlan, Placement, StepSpec,
};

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

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorInfo {
    name: String,
    dtype: String,
    shape: Vec<i64>,
}

#[derive(Debug, Clone)]
struct UnitInfo {
    id: String,
    path: PathBuf,
    input: TensorInfo,
    output: TensorInfo,
}

fn parse_tensor_infos(section: &Value, label: &str) -> Result<Vec<TensorInfo>, ControlError> {
    let items = section
        .as_array()
        .ok_or_else(|| ControlError::UnsupportedModelContract {
            backend: BackendId::Onnx,
            message: format!("metadata field {label} is not an array"),
        })?;
    let mut result = Vec::with_capacity(items.len());
    for item in items {
        let name = item.get("name").and_then(Value::as_str).ok_or_else(|| {
            ControlError::UnsupportedModelContract {
                backend: BackendId::Onnx,
                message: format!("metadata {label} entry has no string name"),
            }
        })?;
        let dtype = item
            .get("dtype")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let shape = item
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| ControlError::UnsupportedModelContract {
                backend: BackendId::Onnx,
                message: format!("metadata {label} entry {name} has no shape"),
            })?
            .iter()
            .map(|value| value.as_i64().unwrap_or(-1))
            .collect::<Vec<_>>();
        result.push(TensorInfo {
            name: name.to_string(),
            dtype,
            shape,
        });
    }
    Ok(result)
}

fn discover_onnx_chain(
    controller: &BackendController,
    request: &ModelDiscoveryRequest,
) -> Result<ModelPlan, ControlError> {
    let backend = BackendId::Onnx;
    let model_dir = &request.model_path;
    if !model_dir.is_dir() {
        return Err(ControlError::UnsupportedModelContract {
            backend,
            message: format!(
                "ONNX chain discovery needs a directory of unit .onnx files, got {}",
                model_dir.display()
            ),
        });
    }
    let mut unit_paths: Vec<PathBuf> = std::fs::read_dir(model_dir)
        .map_err(|error| ControlError::Library {
            message: format!("read model directory {}: {error}", model_dir.display()),
        })?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("onnx"))
                    .unwrap_or(false)
        })
        .collect();
    unit_paths.sort();
    if unit_paths.len() < 2 {
        return Err(ControlError::UnsupportedModelContract {
            backend,
            message: format!(
                "expected at least two unit .onnx files in {}, found {}",
                model_dir.display(),
                unit_paths.len()
            ),
        });
    }

    let mut seen_ids = HashSet::new();
    let mut units = Vec::with_capacity(unit_paths.len());
    for path in unit_paths {
        let id = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("")
            .to_string();
        if id.is_empty() || !seen_ids.insert(id.clone()) {
            return Err(ControlError::UnsupportedModelContract {
                backend,
                message: format!(
                    "unit file stems must be non-empty and unique: {}",
                    path.display()
                ),
            });
        }
        let metadata = controller.describe_native_model(&path)?;
        let inputs = parse_tensor_infos(metadata.get("inputs").unwrap_or(&Value::Null), "inputs")?;
        let outputs =
            parse_tensor_infos(metadata.get("outputs").unwrap_or(&Value::Null), "outputs")?;
        if inputs.len() != 1 || outputs.len() != 1 {
            return Err(ControlError::UnsupportedModelContract {
                backend,
                message: format!(
                    "unit {id} has {} inputs and {} outputs; automatic ONNX chain discovery currently requires 1 input and 1 output per unit",
                    inputs.len(),
                    outputs.len()
                ),
            });
        }
        let input = inputs.into_iter().next().expect("one input");
        let output = outputs.into_iter().next().expect("one output");
        if input.dtype != "float32" || output.dtype != "float32" {
            return Err(ControlError::UnsupportedModelContract {
                backend,
                message: format!(
                    "unit {id} tensor dtype is {}/{}; current ONNX C ABI handles float32",
                    input.dtype, output.dtype
                ),
            });
        }
        if input.shape.is_empty()
            || output.shape.is_empty()
            || input.shape.contains(&0)
            || output.shape.contains(&0)
        {
            return Err(ControlError::UnsupportedModelContract {
                backend,
                message: format!("unit {id} has empty or zero-size shape metadata"),
            });
        }
        units.push(UnitInfo {
            id,
            path,
            input,
            output,
        });
    }

    let mut by_input: HashMap<&str, usize> = HashMap::new();
    for (index, unit) in units.iter().enumerate() {
        if by_input.insert(unit.input.name.as_str(), index).is_some() {
            return Err(ControlError::UnsupportedModelContract {
                backend,
                message: format!("multiple units consume input tensor {}", unit.input.name),
            });
        }
    }
    let mut successor: HashMap<usize, usize> = HashMap::new();
    let mut predecessor: HashMap<usize, usize> = HashMap::new();
    for (index, unit) in units.iter().enumerate() {
        if let Some(&next) = by_input.get(unit.output.name.as_str()) {
            if next == index {
                return Err(ControlError::UnsupportedModelContract {
                    backend,
                    message: format!("unit {} consumes its own output", unit.id),
                });
            }
            if successor.insert(index, next).is_some() || predecessor.insert(next, index).is_some()
            {
                return Err(ControlError::UnsupportedModelContract {
                    backend,
                    message: format!("ambiguous tensor-name link at unit {}", unit.id),
                });
            }
            let next_input = &units[next].input;
            let same_rank = unit.output.shape.len() == next_input.shape.len();
            let compatible_fixed = unit.output.shape.iter().zip(next_input.shape.iter()).all(
                |(output_dim, input_dim)| {
                    *output_dim <= 0 || *input_dim <= 0 || output_dim == input_dim
                },
            );
            if !same_rank || !compatible_fixed {
                return Err(ControlError::UnsupportedModelContract {
                    backend,
                    message: format!(
                        "shape metadata of {} output is incompatible with {} input",
                        unit.id, units[next].id
                    ),
                });
            }
        }
    }
    let roots: Vec<usize> = (0..units.len())
        .filter(|index| !predecessor.contains_key(index))
        .collect();
    if roots.len() != 1 {
        return Err(ControlError::UnsupportedModelContract {
            backend,
            message: format!(
                "automatic ONNX chain discovery expects one root unit, found {}",
                roots.len()
            ),
        });
    }
    let mut order = Vec::with_capacity(units.len());
    let mut current = Some(roots[0]);
    while let Some(index) = current {
        order.push(index);
        current = successor.get(&index).copied();
    }
    if order.len() != units.len() {
        return Err(ControlError::UnsupportedModelContract {
            backend,
            message: format!(
                "ONNX unit graph is not one connected chain ({} of {} units reached)",
                order.len(),
                units.len()
            ),
        });
    }

    let threads = request
        .options
        .get("threads")
        .and_then(Value::as_u64)
        .unwrap_or(4)
        .clamp(1, 256);
    let mut plan_units = Vec::with_capacity(order.len());
    let mut steps = Vec::with_capacity(order.len());
    for (position, index) in order.iter().enumerate() {
        let unit = &units[*index];
        plan_units.push(ComputeUnitSpec {
            id: unit.id.clone(),
            placement: Placement::default(),
            native_config: json!({
                "model_path": unit.path.to_string_lossy(),
                "threads": threads
            }),
            estimated_bytes: None,
        });
        let previous = position.checked_sub(1).map(|prev| &units[order[prev]]);
        let binding = previous.map(|previous| {
            json!({
                "input_name": format!("${}.outputs.0.name", previous.id),
                "shape": format!("${}.outputs.0.shape", previous.id),
                "data": format!("${}.outputs.0.values", previous.id)
            })
        });
        steps.push(StepSpec {
            id: unit.id.clone(),
            unit: unit.id.clone(),
            action: "infer".to_string(),
            depends_on: previous
                .map(|prev| vec![prev.id.clone()])
                .unwrap_or_default(),
            native_input: None,
            input_binding: binding,
        });
    }
    Ok(ModelPlan {
        model_id: request.model_id.clone(),
        backend,
        units: plan_units,
        steps,
    })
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
    match request.backend {
        BackendId::Onnx => discover_onnx_chain(controller, request),
        backend => Err(ControlError::UnsupportedModelContract {
            backend,
            message: "no native model-contract provider is implemented for this backend"
                .to_string(),
        }),
    }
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
