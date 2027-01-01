//! Unified compute-unit control for multi-component models.
//!
//! A model is managed as one `ModelPlan`: one backend, a set of independently
//! loadable compute units (for example an encoder, a transformer and VAEs),
//! and an ordered set of steps that invoke those units. A unit is a native
//! session with its own config, placement and residency state. A step only
//! references a unit; it never owns another model or another backend.
//!
//! The scheduler decides which unit to load, run and unload. This module only
//! provides the generic state machine and the per-backend control capability
//! checks. Native parameter objects stay opaque and backend-specific.

use libloading::Library;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::{adapter, BackendId, ModelDiscoveryRequest};

pub const CONTROL_INTERFACE_VERSION: u32 = 3;
pub const BACKEND_ABI_VERSION: u32 = 2;

impl Serialize for BackendId {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(self.label())
    }
}

impl<'de> Deserialize<'de> for BackendId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        BackendId::parse(&value)
            .ok_or_else(|| serde::de::Error::custom(format!("unknown backend id: {value}")))
    }
}

impl fmt::Display for BackendId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

impl FromStr for BackendId {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::parse(value).ok_or_else(|| format!("unknown backend id: {value}"))
    }
}

/// A device reference used by the control layer: `kind` is the native backend
/// family (`cpu`, `cuda`, `vulkan`, `metal`, ...), `index` is its index.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceRef {
    pub kind: String,
    #[serde(default)]
    pub index: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl DeviceRef {
    pub fn new(kind: impl Into<String>, index: u32) -> Self {
        Self {
            kind: kind.into().trim().to_ascii_lowercase(),
            index,
            name: None,
        }
    }

    pub fn named(kind: impl Into<String>, index: u32, name: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            ..Self::new(kind, index)
        }
    }

    pub fn native_name(&self) -> String {
        self.name.clone().unwrap_or_else(|| {
            if self.kind.eq_ignore_ascii_case("cpu") {
                "cpu".to_string()
            } else {
                format!("{}{}", self.kind.to_ascii_lowercase(), self.index)
            }
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShardMode {
    /// Split model layers/transformers across devices.
    Layer,
    /// Split tensors/rows across devices (tensor-parallel-style).
    Tensor,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardPlan {
    pub mode: ShardMode,
    /// Optional per-device proportions (same order as `Placement::devices`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tensor_split: Vec<f32>,
    /// Optional index into `Placement::devices` used as the main device.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main_device: Option<u32>,
    /// Backend-native sharding options preserved as-is.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub native: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub devices: Vec<DeviceRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard: Option<ShardPlan>,
}

/// One independently loadable compute unit of a model.
///
/// The unit owns a native session configuration (`native_config`) and its
/// device/sharding placement. No model-level schema is imposed here: an H3
/// encoder, an H3 VAE or a whole llama model are all represented the same way.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComputeUnitSpec {
    pub id: String,
    #[serde(default)]
    pub placement: Placement,
    /// Backend-native configuration for loading this unit (model path, load
    /// options, ...), preserved verbatim.
    pub native_config: Value,
    /// Optional scheduler hint; never used for correctness decisions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub estimated_bytes: Option<u64>,
}

/// One invocation of an already identified compute unit.
///
/// `unit` must name a unit in the same `ModelPlan`; a step does not carry a
/// backend or a model config. `action` is the backend-native action name
/// (the six current C ABI bridges expose only `infer`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepSpec {
    pub id: String,
    pub unit: String,
    pub action: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
    /// Optional default native invocation payload; an explicit `run_step`
    /// input takes precedence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_input: Option<Value>,
    /// Optional template resolved against completed step outputs.
    /// Strings of the form `$<step_id>.<dot.path>` are replaced by the
    /// referenced value; arrays/objects are resolved recursively.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_binding: Option<Value>,
}

/// Control description of **one model instance** and the steps that use its
/// compute units. All units share the same backend and belong to this model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPlan {
    pub model_id: String,
    pub backend: BackendId,
    pub units: Vec<ComputeUnitSpec>,
    pub steps: Vec<StepSpec>,
}

impl ModelPlan {
    /// Convenience for a whole-model adapter: one unit and one `infer` step.
    pub fn single(
        model_id: impl Into<String>,
        backend: BackendId,
        placement: Placement,
        native_config: Value,
        native_input: Value,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            backend,
            units: vec![ComputeUnitSpec {
                id: "native".to_string(),
                placement,
                native_config,
                estimated_bytes: None,
            }],
            steps: vec![StepSpec {
                id: "infer".to_string(),
                unit: "native".to_string(),
                action: "infer".to_string(),
                depends_on: Vec::new(),
                native_input: Some(native_input),
                input_binding: None,
            }],
        }
    }
}

/// Static control capabilities declared by a backend adapter.
///
/// `unit_control` means the adapter supports a model plan with multiple
/// unit sessions. `unit_actions` lists the native unit actions the current
/// adapter can dispatch. These are API-level declarations, not a promise that
/// a required GPU build exists on this host.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardCapabilities {
    pub layer: bool,
    pub tensor: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendCapabilities {
    pub device_selection: bool,
    pub sharding: ShardCapabilities,
    /// Multiple independently loadable unit sessions for one model plan.
    pub unit_control: bool,
    /// Actions the adapter can dispatch at the unit boundary.
    pub unit_actions: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackendDescriptor {
    pub id: BackendId,
    pub module_dir: String,
    pub library: String,
    pub abi_version: u32,
    pub reported_name: String,
    pub reported_version: String,
    pub capabilities: BackendCapabilities,
    pub inference: InferenceCapabilities,
    pub native_parameters: Value,
    pub automatic_placement: bool,
    pub device_inventory: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InferenceCapabilities {
    pub progress: bool,
    pub cooperative_stop: bool,
    pub stream: bool,
}

#[derive(Deserialize)]
struct NativeContract {
    inference: InferenceCapabilities,
    parameters: Value,
}

pub type PlacementPolicy = fn(&[DeviceMemory]) -> Result<Placement, ControlError>;

/// The six-backend control trait implemented by each `src/backends/<dir>`.
///
/// Only control/placement translation is abstracted here. Native units and
/// parameters are never translated into a common business schema.
pub trait BackendControl: Sync {
    fn id(&self) -> BackendId;
    fn capabilities(&self) -> BackendCapabilities;

    fn placement_policy(&self) -> Option<PlacementPolicy> {
        None
    }

    fn discover_model_plan(
        &self,
        _controller: &BackendController,
        _request: &ModelDiscoveryRequest,
    ) -> Result<ModelPlan, ControlError> {
        Err(ControlError::UnsupportedModelContract {
            backend: self.id(),
            message: "adapter has no native model-plan provider".into(),
        })
    }
    fn apply_placement(
        &self,
        placement: &Placement,
        native_config: &mut Value,
    ) -> Result<(), ControlError>;

    /// Map a declared unit action onto the backend's native invocation. The
    /// default bridge accepts a single infer operation with the request intact.
    fn invocation<'a>(
        &self,
        action: &str,
        request: &'a Value,
    ) -> Result<std::borrow::Cow<'a, Value>, ControlError> {
        if action == "infer" {
            Ok(std::borrow::Cow::Borrowed(request))
        } else {
            Err(unsupported_control(
                self.id(),
                action,
                "no native invocation mapping for this action",
            ))
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlError {
    InvalidPlan {
        message: String,
    },
    UnknownUnit {
        unit: String,
    },
    UnknownStep {
        step: String,
    },
    UnitNotLoaded {
        unit: String,
    },
    MissingStepInput {
        step: String,
    },
    InvalidBinding {
        message: String,
    },
    UnsupportedModelContract {
        backend: BackendId,
        message: String,
    },
    DependencyNotCompleted {
        step: String,
        dependency: String,
    },
    UnsupportedControl {
        backend: BackendId,
        control: String,
        message: String,
    },
    InvalidNativeConfig {
        message: String,
    },
    Library {
        message: String,
    },
    Native {
        backend: BackendId,
        unit: Option<String>,
        step: Option<String>,
        message: String,
    },
    Closed,
    Cancelled,
    ObserverPanicked,
}

impl fmt::Display for ControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ControlError::InvalidPlan { message } => write!(f, "invalid model plan: {message}"),
            ControlError::UnknownUnit { unit } => write!(f, "unknown compute unit: {unit}"),
            ControlError::UnknownStep { step } => write!(f, "unknown step: {step}"),
            ControlError::UnitNotLoaded { unit } => {
                write!(f, "compute unit {unit} is not loaded")
            }
            ControlError::MissingStepInput { step } => {
                write!(f, "step {step} has no native_input and no explicit input")
            }
            ControlError::InvalidBinding { message } => {
                write!(f, "invalid step input binding: {message}")
            }
            ControlError::UnsupportedModelContract { backend, message } => {
                write!(
                    f,
                    "{backend} does not expose a machine-readable model contract: {message}"
                )
            }
            ControlError::DependencyNotCompleted { step, dependency } => {
                write!(f, "step {step} requires completed step {dependency}")
            }
            ControlError::UnsupportedControl {
                backend,
                control,
                message,
            } => write!(f, "{backend} does not support control {control}: {message}"),
            ControlError::InvalidNativeConfig { message } => {
                write!(f, "invalid native backend config: {message}")
            }
            ControlError::Library { message } => write!(f, "backend library error: {message}"),
            ControlError::Native {
                backend,
                unit,
                step,
                message,
            } => match (unit, step) {
                (Some(unit), Some(step)) => {
                    write!(
                        f,
                        "{backend} native error in unit {unit}, step {step}: {message}"
                    )
                }
                (Some(unit), None) => {
                    write!(
                        f,
                        "{backend} native error while loading unit {unit}: {message}"
                    )
                }
                _ => write!(f, "{backend} native error: {message}"),
            },
            ControlError::Cancelled => write!(f, "execution was stopped"),
            ControlError::ObserverPanicked => write!(f, "inference observer panicked"),
            ControlError::Closed => write!(f, "execution session is closed"),
        }
    }
}

impl std::error::Error for ControlError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnitState {
    Unloaded,
    Loaded,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepOutput {
    pub step_id: String,
    pub unit_id: String,
    pub action: String,
    pub data: Value,
}

fn validate_unit_placement(
    unit: &ComputeUnitSpec,
    capabilities: &BackendCapabilities,
    backend: BackendId,
) -> Result<(), ControlError> {
    let placement = &unit.placement;
    if !placement.devices.is_empty() && !capabilities.device_selection {
        return Err(ControlError::UnsupportedControl {
            backend,
            control: "device_selection".to_string(),
            message: format!("unit {} cannot select an explicit device", unit.id),
        });
    }
    if placement.devices.len() > 1 && placement.shard.is_none() {
        return Err(ControlError::InvalidPlan {
            message: format!("unit {} has multiple devices but no shard plan", unit.id),
        });
    }
    if let Some(shard) = &placement.shard {
        if placement.devices.len() < 2 {
            return Err(ControlError::InvalidPlan {
                message: format!(
                    "unit {} requests sharding but needs at least two devices",
                    unit.id
                ),
            });
        }
        let allowed = match shard.mode {
            ShardMode::Layer => capabilities.sharding.layer,
            ShardMode::Tensor => capabilities.sharding.tensor,
        };
        if !allowed {
            return Err(ControlError::UnsupportedControl {
                backend,
                control: format!("shard:{}", shard_mode_name(shard.mode)),
                message: format!("unit {} shard mode is not declared by the adapter", unit.id),
            });
        }
        if !shard.tensor_split.is_empty() {
            if shard.tensor_split.len() != placement.devices.len() {
                return Err(ControlError::InvalidPlan {
                    message: format!(
                        "unit {}: tensor_split length must equal devices length",
                        unit.id
                    ),
                });
            }
            if shard
                .tensor_split
                .iter()
                .any(|weight| !weight.is_finite() || *weight < 0.0)
                || shard.tensor_split.iter().all(|weight| *weight == 0.0)
            {
                return Err(ControlError::InvalidPlan {
                    message: format!(
                        "unit {}: tensor_split must contain finite non-negative weights with positive sum",
                        unit.id
                    ),
                });
            }
        }
        if let Some(main_device) = shard.main_device {
            if main_device as usize >= placement.devices.len() {
                return Err(ControlError::InvalidPlan {
                    message: format!("unit {}: main_device index is out of range", unit.id),
                });
            }
        }
    }
    let mut seen = HashSet::new();
    for device in &placement.devices {
        if !seen.insert((device.kind.to_ascii_lowercase(), device.index)) {
            return Err(ControlError::InvalidPlan {
                message: format!("unit {}: duplicate device reference", unit.id),
            });
        }
    }
    Ok(())
}

fn shard_mode_name(mode: ShardMode) -> &'static str {
    match mode {
        ShardMode::Layer => "layer",
        ShardMode::Tensor => "tensor",
    }
}

/// Validate one model plan and return the topological order of its steps.
///
/// This checks only the control contract: unit/step identities, dependencies,
/// placement capability flags and action names. Native loading errors are
/// reported at `load_unit` time by the native backend.
fn validate_model_plan(plan: &ModelPlan) -> Result<Vec<String>, ControlError> {
    if plan.model_id.trim().is_empty() {
        return Err(ControlError::InvalidPlan {
            message: "model_id must not be empty".to_string(),
        });
    }
    let capabilities = adapter(plan.backend).capabilities();
    if plan.units.is_empty() {
        return Err(ControlError::InvalidPlan {
            message: "model plan has no compute units".to_string(),
        });
    }
    if plan.units.len() > 1 && !capabilities.unit_control {
        return Err(ControlError::UnsupportedControl {
            backend: plan.backend,
            control: "unit_control".to_string(),
            message: format!(
                "{} adapter manages a single whole-model unit; it does not declare independent multi-unit control",
                plan.backend
            ),
        });
    }
    let mut unit_ids = HashSet::new();
    for unit in &plan.units {
        if unit.id.trim().is_empty() {
            return Err(ControlError::InvalidPlan {
                message: "unit id must not be empty".to_string(),
            });
        }
        if !unit.native_config.is_object() {
            return Err(invalid_native_config(format!(
                "unit {}: native_config must be a JSON object",
                unit.id
            )));
        }
        if !unit_ids.insert(unit.id.as_str()) {
            return Err(ControlError::InvalidPlan {
                message: format!("duplicate unit id: {}", unit.id),
            });
        }
        validate_unit_placement(unit, &capabilities, plan.backend)?;
    }
    if plan.steps.is_empty() {
        return Err(ControlError::InvalidPlan {
            message: "model plan has no steps".to_string(),
        });
    }
    let mut step_ids = HashSet::new();
    for step in &plan.steps {
        if step.id.trim().is_empty() {
            return Err(ControlError::InvalidPlan {
                message: "step id must not be empty".to_string(),
            });
        }
        if !step_ids.insert(step.id.as_str()) {
            return Err(ControlError::InvalidPlan {
                message: format!("duplicate step id: {}", step.id),
            });
        }
        if !unit_ids.contains(step.unit.as_str()) {
            return Err(ControlError::InvalidPlan {
                message: format!(
                    "step {} references unknown compute unit {}",
                    step.id, step.unit
                ),
            });
        }
        if step.action.trim().is_empty() {
            return Err(ControlError::InvalidPlan {
                message: format!("step {} has an empty action", step.id),
            });
        }
        if !capabilities
            .unit_actions
            .iter()
            .any(|action| action == &step.action)
        {
            return Err(ControlError::UnsupportedControl {
                backend: plan.backend,
                control: format!("unit_action:{}", step.action),
                message: format!(
                    "{} declares unit actions {:?}",
                    plan.backend, capabilities.unit_actions
                ),
            });
        }
    }
    let mut indegree: HashMap<&str, usize> = plan
        .steps
        .iter()
        .map(|step| (step.id.as_str(), 0))
        .collect();
    let mut dependents: HashMap<&str, Vec<&str>> = HashMap::new();
    for step in &plan.steps {
        for dependency in &step.depends_on {
            if !step_ids.contains(dependency.as_str()) {
                return Err(ControlError::InvalidPlan {
                    message: format!("step {} depends on unknown step {dependency}", step.id),
                });
            }
            *indegree.entry(step.id.as_str()).or_insert(0) += 1;
            dependents
                .entry(dependency.as_str())
                .or_default()
                .push(step.id.as_str());
        }
    }
    let mut queue: VecDeque<&str> = VecDeque::new();
    for step in &plan.steps {
        if indegree.get(step.id.as_str()).copied().unwrap_or(0) == 0 {
            queue.push_back(step.id.as_str());
        }
    }
    let mut order = Vec::with_capacity(plan.steps.len());
    while let Some(current) = queue.pop_front() {
        order.push(current.to_string());
        if let Some(next_items) = dependents.get(current) {
            for next in next_items {
                if let Some(entry) = indegree.get_mut(next) {
                    *entry -= 1;
                    if *entry == 0 {
                        queue.push_back(next);
                    }
                }
            }
        }
    }
    if order.len() != plan.steps.len() {
        return Err(ControlError::InvalidPlan {
            message: "step dependency graph contains a cycle".to_string(),
        });
    }
    Ok(order)
}

pub(crate) fn invalid_native_config(message: impl Into<String>) -> ControlError {
    ControlError::InvalidNativeConfig {
        message: message.into(),
    }
}

pub(crate) fn unsupported_control(
    backend: BackendId,
    control: &str,
    message: impl Into<String>,
) -> ControlError {
    ControlError::UnsupportedControl {
        backend,
        control: control.to_string(),
        message: message.into(),
    }
}

pub(crate) fn config_object<'a>(
    config: &'a mut Value,
    context: &str,
) -> Result<&'a mut serde_json::Map<String, Value>, ControlError> {
    config
        .as_object_mut()
        .ok_or_else(|| invalid_native_config(format!("{context} must be a JSON object")))
}

/// Load, validate and control all six native bridge DLLs.
#[derive(Clone)]
pub struct BackendController {
    runtime_dir: PathBuf,
}

impl BackendController {
    pub fn new(runtime_dir: impl Into<PathBuf>) -> Self {
        let runtime_dir = runtime_dir.into();
        Self {
            runtime_dir: runtime_dir.canonicalize().unwrap_or(runtime_dir),
        }
    }

    pub fn runtime_dir(&self) -> &Path {
        &self.runtime_dir
    }

    pub fn descriptor(&self, id: BackendId) -> Result<BackendDescriptor, ControlError> {
        let library = self.load_library(id)?;
        Ok(BackendDescriptor {
            id,
            module_dir: id.module_dir().to_string(),
            library: id.library().to_string(),
            abi_version: library.abi_version,
            reported_name: library.reported_name.clone(),
            reported_version: library.reported_version.clone(),
            capabilities: adapter(id).capabilities(),
            inference: library.inference_capabilities(),
            native_parameters: library.native_contract.parameters.clone(),
            automatic_placement: Self::supports_automatic_placement(id)
                && library.devices.is_some(),
            device_inventory: library.devices.is_some(),
        })
    }

    pub fn descriptors(&self) -> Result<Vec<BackendDescriptor>, ControlError> {
        BackendId::ALL
            .iter()
            .map(|backend| self.descriptor(*backend))
            .collect()
    }

    /// Optional native model-contract probe. The ONNX bridge exports an
    /// ABI-compatible `atelier_backend_describe_model` symbol that returns
    /// input/output names, shapes and dtypes without retaining a session.
    pub fn describe_native_model(
        &self,
        backend: BackendId,
        model_path: &Path,
    ) -> Result<Value, ControlError> {
        let library = self.load_library(backend)?;
        let describe =
            library
                .describe_model
                .ok_or_else(|| ControlError::UnsupportedModelContract {
                    backend,
                    message: "adapter does not export atelier_backend_describe_model".to_string(),
                })?;
        let path_text = model_path.to_string_lossy();
        let path_c = CString::new(path_text.as_bytes()).map_err(|_| {
            ControlError::UnsupportedModelContract {
                backend,
                message: "model path contains a NUL byte".to_string(),
            }
        })?;
        let mut output: *mut c_char = ptr::null_mut();
        let rc = unsafe { describe(path_c.as_ptr(), &mut output) };
        library.read_output(rc, output).map_err(|message| {
            if output.is_null() {
                ControlError::Library { message }
            } else {
                ControlError::UnsupportedModelContract { backend, message }
            }
        })
    }

    pub fn catalog_json(&self) -> Value {
        let mut entries = Vec::new();
        for &id in BackendId::ALL {
            match self.descriptor(id) {
                Ok(descriptor) => {
                    let mut entry = json!(descriptor);
                    entry["present"] = json!(true);
                    entries.push(entry);
                }
                Err(error) => entries.push(json!({
                    "id": id.label(),
                    "module_dir": id.module_dir(),
                    "library": id.library(),
                    "present": false,
                    "error": error.to_string(),
                })),
            }
        }
        json!({
            "runtime_dir": self.runtime_dir.to_string_lossy(),
            "control_interface_version": CONTROL_INTERFACE_VERSION,
            "backends": entries,
        })
    }

    pub fn prepare(&self, plan: ModelPlan) -> Result<ExecutionSession, ControlError> {
        Ok(self.open_plan(PreparedPlan::new(plan)?))
    }

    pub(crate) fn open_plan(&self, prepared: PreparedPlan) -> ExecutionSession {
        ExecutionSession {
            controller: self.clone(),
            plan: prepared.plan,
            order: prepared.order,
            sessions: HashMap::new(),
            completed: HashSet::new(),
            outputs: HashMap::new(),
            closed: false,
        }
    }

    fn library_path(&self, id: BackendId) -> PathBuf {
        self.runtime_dir.join(id.library())
    }

    fn load_library(&self, id: BackendId) -> Result<Arc<BackendLibrary>, ControlError> {
        // Some upstream libraries register process-wide worker state. The
        // Windows CPU bridges can fault in FreeLibrary after a successful run.
        // Keep one DLL per path for the process lifetime. Native model handles
        // still run destroy when their unit or lease is released.
        static LIBRARIES: OnceLock<Mutex<HashMap<PathBuf, Arc<BackendLibrary>>>> = OnceLock::new();
        let path =
            std::path::absolute(self.library_path(id)).map_err(|error| ControlError::Library {
                message: error.to_string(),
            })?;
        let mut libraries = LIBRARIES.get_or_init(Mutex::default).lock().unwrap();
        if let Some(library) = libraries.get(&path) {
            return Ok(Arc::clone(library));
        }
        let library = Arc::new(
            BackendLibrary::load(&path).map_err(|message| ControlError::Library { message })?,
        );
        libraries.insert(path, Arc::clone(&library));
        Ok(library)
    }

    pub fn inference_capabilities(
        &self,
        backend: BackendId,
    ) -> Result<InferenceCapabilities, ControlError> {
        Ok(self.load_library(backend)?.inference_capabilities())
    }

    pub fn supports_automatic_placement(backend: BackendId) -> bool {
        adapter(backend).placement_policy().is_some()
    }

    pub fn select_placement(&self, backend: BackendId) -> Result<Placement, ControlError> {
        let policy = adapter(backend).placement_policy().ok_or_else(|| {
            unsupported_control(
                backend,
                "automatic_placement",
                "adapter has no automatic device policy",
            )
        })?;
        let devices = self.live_devices(backend)?.ok_or_else(|| {
            unsupported_control(
                backend,
                "automatic_placement",
                "bridge has no live device inventory",
            )
        })?;
        policy(&devices)
    }

    pub fn live_devices(
        &self,
        backend: BackendId,
    ) -> Result<Option<Vec<DeviceMemory>>, ControlError> {
        let library = self.load_library(backend)?;
        let Some(devices) = library.devices else {
            return Ok(None);
        };
        let mut output = ptr::null_mut();
        let code = unsafe { devices(&mut output) };
        let result = library
            .read_output(code, output)
            .map_err(|message| ControlError::Library { message })?;
        serde_json::from_value(result)
            .map(Some)
            .map_err(|error| ControlError::Library {
                message: error.to_string(),
            })
    }
}

#[derive(Clone)]
pub(crate) struct PreparedPlan {
    plan: Arc<ModelPlan>,
    order: Arc<[String]>,
}

impl PreparedPlan {
    pub(crate) fn new(plan: ModelPlan) -> Result<Self, ControlError> {
        let order = validate_model_plan(&plan)?;
        Ok(Self {
            plan: Arc::new(plan),
            order: order.into(),
        })
    }

    pub(crate) fn model_plan(&self) -> &ModelPlan {
        &self.plan
    }
}

/// State machine for one `ModelPlan` instance.
///
/// The caller (scheduler) decides when to call `load_unit`, `run_step` and
/// `unload_unit`; the session only enforces dependency/residency invariants.
pub struct ExecutionSession {
    controller: BackendController,
    plan: Arc<ModelPlan>,
    order: Arc<[String]>,
    sessions: HashMap<String, NativeSession>,
    completed: HashSet<String>,
    outputs: HashMap<String, Value>,
    closed: bool,
}

impl ExecutionSession {
    pub fn model_plan(&self) -> &ModelPlan {
        &self.plan
    }

    pub fn step_order(&self) -> &[String] {
        &self.order
    }

    fn unit(&self, id: &str) -> Result<&ComputeUnitSpec, ControlError> {
        self.plan
            .units
            .iter()
            .find(|unit| unit.id == id)
            .ok_or_else(|| ControlError::UnknownUnit {
                unit: id.to_string(),
            })
    }

    pub(crate) fn step(&self, id: &str) -> Result<&StepSpec, ControlError> {
        self.plan
            .steps
            .iter()
            .find(|step| step.id == id)
            .ok_or_else(|| ControlError::UnknownStep {
                step: id.to_string(),
            })
    }

    pub fn unit_state(&self, id: &str) -> Result<UnitState, ControlError> {
        self.unit(id)?;
        if self.sessions.contains_key(id) {
            Ok(UnitState::Loaded)
        } else {
            Ok(UnitState::Unloaded)
        }
    }

    pub fn step_completed(&self, id: &str) -> Result<bool, ControlError> {
        self.step(id)?;
        Ok(self.completed.contains(id))
    }

    pub fn loaded_units(&self) -> Vec<String> {
        self.plan
            .units
            .iter()
            .filter(|unit| self.sessions.contains_key(&unit.id))
            .map(|unit| unit.id.clone())
            .collect()
    }

    /// Load one compute unit's native session. Units are independent; loading
    /// one unit does not load or reserve any other unit.
    pub fn load_unit(&mut self, id: &str) -> Result<(), ControlError> {
        self.load_unit_at(id, None)
    }

    pub(crate) fn load_unit_at(
        &mut self,
        id: &str,
        placement: Option<&Placement>,
    ) -> Result<(), ControlError> {
        if self.closed {
            return Err(ControlError::Closed);
        }
        if self.sessions.contains_key(id) {
            return Ok(());
        }
        let unit = self.unit(id)?;
        let library = self.controller.load_library(self.plan.backend)?;
        let mut config = unit.native_config.clone();
        adapter(self.plan.backend)
            .apply_placement(placement.unwrap_or(&unit.placement), &mut config)?;
        let session = library
            .open(&config)
            .map_err(|message| ControlError::Native {
                backend: self.plan.backend,
                unit: Some(unit.id.clone()),
                step: None,
                message,
            })?;
        self.sessions.insert(id.to_string(), session);
        Ok(())
    }

    /// Run a step that references a currently loaded unit. `input` is the
    /// backend-native payload for this invocation; if omitted, the step's
    /// `input_binding` template is resolved against completed step outputs;
    /// otherwise its `native_input` is used.
    pub fn run_step(
        &mut self,
        id: &str,
        input: Option<&Value>,
    ) -> Result<StepOutput, ControlError> {
        self.run_step_controlled(id, input, None)
    }

    pub(crate) fn run_step_controlled(
        &mut self,
        id: &str,
        input: Option<&Value>,
        control: Option<&mut RunControl<'_>>,
    ) -> Result<StepOutput, ControlError> {
        if self.closed {
            return Err(ControlError::Closed);
        }
        let step = self.step(id)?.clone();
        for dependency in &step.depends_on {
            if !self.completed.contains(dependency) {
                return Err(ControlError::DependencyNotCompleted {
                    step: step.id.clone(),
                    dependency: dependency.clone(),
                });
            }
        }
        let request = match input {
            Some(input) => std::borrow::Cow::Borrowed(input),
            None => match (&step.input_binding, &step.native_input) {
                (Some(binding), _) => {
                    std::borrow::Cow::Owned(resolve_input_binding(binding, &self.outputs)?)
                }
                (None, Some(native_input)) => std::borrow::Cow::Borrowed(native_input),
                (None, None) => {
                    return Err(ControlError::MissingStepInput {
                        step: id.to_string(),
                    })
                }
            },
        };
        let session =
            self.sessions
                .get_mut(&step.unit)
                .ok_or_else(|| ControlError::UnitNotLoaded {
                    unit: step.unit.clone(),
                })?;
        let request = adapter(self.plan.backend).invocation(&step.action, &request)?;
        let data = match session.invoke(&request, control) {
            Err(RunFailure::Cancelled) => return Err(ControlError::Cancelled),
            Err(RunFailure::ObserverPanicked) => return Err(ControlError::ObserverPanicked),
            Err(RunFailure::Native(message)) => {
                return Err(ControlError::Native {
                    backend: self.plan.backend,
                    unit: Some(step.unit.clone()),
                    step: Some(step.id.clone()),
                    message,
                })
            }
            Ok(data) => data,
        };
        self.completed.insert(step.id.clone());
        if self
            .plan
            .steps
            .iter()
            .any(|dependent| dependent.input_binding.is_some())
        {
            self.outputs.insert(step.id.clone(), data.clone());
        }
        Ok(StepOutput {
            step_id: step.id,
            unit_id: step.unit,
            action: step.action,
            data,
        })
    }

    /// Release one unit's native model/session. Step completion is retained;
    /// the caller may reload the unit later and its session starts fresh.
    pub fn unload_unit(&mut self, id: &str) -> Result<(), ControlError> {
        if self.closed {
            return Err(ControlError::Closed);
        }
        self.unit(id)?;
        self.sessions.remove(id);
        Ok(())
    }

    /// Drop every loaded unit and close this model execution session.
    pub fn release(&mut self) {
        self.sessions.clear();
        self.reset_steps();
        self.closed = true;
    }

    pub(crate) fn reset_steps(&mut self) {
        self.completed.clear();
        self.outputs.clear();
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn loaded_unit_count(&self) -> usize {
        self.sessions.len()
    }
}

fn resolve_input_binding(
    template: &Value,
    outputs: &HashMap<String, Value>,
) -> Result<Value, ControlError> {
    match template {
        Value::String(text) if text.starts_with('$') => {
            let reference = &text[1..];
            let (step_id, path) =
                reference
                    .split_once('.')
                    .ok_or_else(|| ControlError::InvalidBinding {
                        message: format!("binding {text} must be $<step>.<path>"),
                    })?;
            let mut current = outputs
                .get(step_id)
                .ok_or_else(|| ControlError::InvalidBinding {
                    message: format!(
                        "binding references step {step_id}, which has no completed output"
                    ),
                })?;
            for segment in path.split('.') {
                let next = if let Ok(index) = segment.parse::<usize>() {
                    current.get(index)
                } else {
                    current.get(segment)
                };
                current = next.ok_or_else(|| ControlError::InvalidBinding {
                    message: format!("binding path {text} not found at segment {segment}"),
                })?;
            }
            Ok(current.clone())
        }
        Value::Array(items) => items
            .iter()
            .map(|item| resolve_input_binding(item, outputs))
            .collect::<Result<Vec<_>, _>>()
            .map(Value::Array),
        Value::Object(fields) => fields
            .iter()
            .map(|(key, value)| {
                resolve_input_binding(value, outputs).map(|value| (key.clone(), value))
            })
            .collect::<Result<serde_json::Map<String, Value>, _>>()
            .map(Value::Object),
        _ => Ok(template.clone()),
    }
}

// ---------------------------------------------------------------------------
// Native bridge DLL loader (ABI v1) — the thin transport used by a unit's
// native session. It exposes only the common native execution contract.
// ---------------------------------------------------------------------------

type AbiFn = unsafe extern "C" fn() -> u32;
type TextFn = unsafe extern "C" fn() -> *const c_char;
type CreateFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type InferFn = unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_char) -> c_int;
type DestroyFn = unsafe extern "C" fn(*mut c_void);
type FreeFn = unsafe extern "C" fn(*mut c_char);
type LastErrorFn = unsafe extern "C" fn() -> *const c_char;
type DescribeModelFn = unsafe extern "C" fn(*const c_char, *mut *mut c_char) -> c_int;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceMemory {
    pub name: String,
    pub free_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
pub enum InferenceEvent<'a> {
    Tokens { generated: u64, limit: u64 },
    Percent(u64),
    Bytes(&'a [u8]),
}

enum RunFailure {
    Native(String),
    Cancelled,
    ObserverPanicked,
}

pub(crate) struct RunControl<'a> {
    pub cancelled: &'a AtomicBool,
    pub invalidated: &'a AtomicBool,
    pub observe: &'a mut dyn FnMut(InferenceEvent<'_>),
    pub panicked: AtomicBool,
}

impl RunControl<'_> {
    fn stopped(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
            || self.invalidated.load(Ordering::Relaxed)
            || self.panicked.load(Ordering::Relaxed)
    }
}

#[repr(C)]
struct FfiControl {
    user: *mut c_void,
    stop: unsafe extern "C" fn(*mut c_void) -> c_int,
    emit: unsafe extern "C" fn(*mut c_void, u32, u64, u64, *const u8, u64),
}

type ControlledInferFn =
    unsafe extern "C" fn(*mut c_void, *const c_char, *mut *mut c_char, *const FfiControl) -> c_int;
type JsonOutputFn = unsafe extern "C" fn(*mut *mut c_char) -> c_int;

unsafe extern "C" fn stop_callback(user: *mut c_void) -> c_int {
    // Workers may poll during emit. Only touch disjoint atomic state.
    let control = user.cast::<RunControl<'_>>();
    c_int::from(
        (*(*control).cancelled).load(Ordering::Relaxed)
            || (*(*control).invalidated).load(Ordering::Relaxed)
            || (*control).panicked.load(Ordering::Relaxed),
    )
}

unsafe extern "C" fn emit_callback(
    user: *mut c_void,
    kind: u32,
    completed: u64,
    total: u64,
    data: *const u8,
    size: u64,
) {
    // The bridge invokes emit serially on the calling thread.
    let control = user.cast::<RunControl<'_>>();
    if stop_callback(user) != 0 {
        return;
    }
    let event = match kind {
        1 => InferenceEvent::Tokens {
            generated: completed,
            limit: total,
        },
        2 => InferenceEvent::Percent(completed),
        3 if size == 0 => InferenceEvent::Bytes(&[]),
        3 => InferenceEvent::Bytes(std::slice::from_raw_parts(data, size as usize)),
        _ => return,
    };
    if catch_unwind(AssertUnwindSafe(|| ((*control).observe)(event))).is_err() {
        (*control).panicked.store(true, Ordering::Relaxed);
    }
}

struct BackendLibrary {
    _library: Library,
    abi_version: u32,
    reported_name: String,
    reported_version: String,
    create: CreateFn,
    infer: InferFn,
    infer_controlled: Option<ControlledInferFn>,
    devices: Option<JsonOutputFn>,
    native_contract: NativeContract,
    destroy: DestroyFn,
    free: FreeFn,
    last_error: LastErrorFn,
    describe_model: Option<DescribeModelFn>,
}

unsafe fn owned_text(value: *const c_char) -> String {
    if value.is_null() {
        String::new()
    } else {
        CStr::from_ptr(value).to_string_lossy().into_owned()
    }
}

fn load_native_library(path: &Path) -> Result<Library, String> {
    if !path.is_file() {
        return Err(format!("backend library not found: {}", path.display()));
    }
    #[cfg(windows)]
    {
        use libloading::os::windows::{
            Library as WindowsLibrary, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
        };
        let library = unsafe {
            WindowsLibrary::load_with_flags(
                path,
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
            )
        }
        .map_err(|error| format!("LoadLibraryExW failed for {}: {error:?}", path.display()))?;
        Ok(Library::from(library))
    }
    #[cfg(not(windows))]
    {
        unsafe { Library::new(path) }
            .map_err(|error| format!("LoadLibrary failed for {}: {error}", path.display()))
    }
}

impl BackendLibrary {
    fn load(path: &Path) -> Result<Self, String> {
        let library = load_native_library(path)?;
        unsafe {
            let abi: AbiFn = *library
                .get(b"atelier_backend_abi_version\0")
                .map_err(|error| format!("missing atelier_backend_abi_version: {error}"))?;
            let name: TextFn = *library
                .get(b"atelier_backend_name\0")
                .map_err(|error| format!("missing atelier_backend_name: {error}"))?;
            let version: TextFn = *library
                .get(b"atelier_backend_version\0")
                .map_err(|error| format!("missing atelier_backend_version: {error}"))?;
            let create: CreateFn = *library
                .get(b"atelier_backend_create\0")
                .map_err(|error| format!("missing atelier_backend_create: {error}"))?;
            let infer: InferFn = *library
                .get(b"atelier_backend_infer\0")
                .map_err(|error| format!("missing atelier_backend_infer: {error}"))?;
            let destroy: DestroyFn = *library
                .get(b"atelier_backend_destroy\0")
                .map_err(|error| format!("missing atelier_backend_destroy: {error}"))?;
            let free: FreeFn = *library
                .get(b"atelier_backend_free\0")
                .map_err(|error| format!("missing atelier_backend_free: {error}"))?;
            let last_error: LastErrorFn = *library
                .get(b"atelier_backend_last_error\0")
                .map_err(|error| format!("missing atelier_backend_last_error: {error}"))?;
            let describe_model: Option<DescribeModelFn> = library
                .get(b"atelier_backend_describe_model\0")
                .ok()
                .map(|symbol| *symbol);
            let abi_version = abi();
            if abi_version != BACKEND_ABI_VERSION {
                return Err(format!(
                    "backend ABI mismatch in {}: host={} library={}",
                    path.display(),
                    BACKEND_ABI_VERSION,
                    abi_version
                ));
            }
            let contract: JsonOutputFn = *library
                .get(b"atelier_backend_contract\0")
                .map_err(|error| format!("missing atelier_backend_contract: {error}"))?;
            let mut output = ptr::null_mut();
            let rc = contract(&mut output);
            let value = read_backend_output(rc, output, free, last_error)?;
            let native_contract: NativeContract = serde_json::from_value(value)
                .map_err(|error| format!("invalid native contract: {error}"))?;
            let inference = native_contract.inference;
            let infer_controlled =
                if inference.progress || inference.cooperative_stop || inference.stream {
                    Some(
                        *library
                            .get::<ControlledInferFn>(b"atelier_backend_infer_controlled\0")
                            .map_err(|error| {
                                format!("declared inference control is unavailable: {error}")
                            })?,
                    )
                } else {
                    None
                };
            Ok(Self {
                infer_controlled,
                devices: library
                    .get::<JsonOutputFn>(b"atelier_backend_devices\0")
                    .ok()
                    .map(|symbol| *symbol),
                native_contract,
                _library: library,
                abi_version,
                reported_name: owned_text(name()),
                reported_version: owned_text(version()),
                create,
                infer,
                destroy,
                free,
                last_error,
                describe_model,
            })
        }
    }

    fn inference_capabilities(&self) -> InferenceCapabilities {
        self.native_contract.inference
    }

    fn last_error(&self) -> String {
        let message = unsafe { (self.last_error)() };
        unsafe { owned_text(message) }
    }

    fn open(self: &Arc<Self>, config: &Value) -> Result<NativeSession, String> {
        let config_text = serde_json::to_string(config)
            .map_err(|error| format!("serialize backend config: {error}"))?;
        let config_c = CString::new(config_text)
            .map_err(|_| "backend config contains a NUL byte".to_string())?;
        let handle = unsafe { (self.create)(config_c.as_ptr()) };
        if handle.is_null() {
            let message = self.last_error();
            return Err(if message.is_empty() {
                "backend create returned a null handle".to_string()
            } else {
                message
            });
        }
        Ok(NativeSession {
            library: Arc::clone(self),
            handle,
        })
    }
}

struct NativeSession {
    library: Arc<BackendLibrary>,
    handle: *mut c_void,
}

unsafe impl Send for NativeSession {}

impl NativeSession {
    fn invoke(
        &mut self,
        request: &Value,
        control: Option<&mut RunControl<'_>>,
    ) -> Result<Value, RunFailure> {
        let request_text = serde_json::to_string(request)
            .map_err(|error| RunFailure::Native(format!("serialize backend request: {error}")))?;
        let request_c = CString::new(request_text)
            .map_err(|_| RunFailure::Native("backend request contains a NUL byte".into()))?;
        let mut output = ptr::null_mut();
        if let (Some(infer), Some(control)) = (self.library.infer_controlled, control) {
            if control.stopped() {
                return Err(RunFailure::Cancelled);
            }
            let ffi = FfiControl {
                user: ptr::from_mut(control).cast(),
                stop: stop_callback,
                emit: emit_callback,
            };
            let rc = unsafe { infer(self.handle, request_c.as_ptr(), &mut output, &ffi) };
            let result = self.library.read_output(rc, output);
            if control.panicked.load(Ordering::Relaxed) {
                return Err(RunFailure::ObserverPanicked);
            }
            if control.stopped() {
                return Err(RunFailure::Cancelled);
            }
            return result.map_err(RunFailure::Native);
        }
        let rc = unsafe { (self.library.infer)(self.handle, request_c.as_ptr(), &mut output) };
        self.library
            .read_output(rc, output)
            .map_err(RunFailure::Native)
    }
}

impl BackendLibrary {
    fn read_output(&self, rc: c_int, output: *mut c_char) -> Result<Value, String> {
        read_backend_output(rc, output, self.free, self.last_error)
    }
}

fn read_backend_output(
    rc: c_int,
    output: *mut c_char,
    free: FreeFn,
    last_error: LastErrorFn,
) -> Result<Value, String> {
    let raw_output = if output.is_null() {
        None
    } else {
        let text = unsafe { CStr::from_ptr(output) }
            .to_string_lossy()
            .into_owned();
        unsafe { free(output) };
        Some(text)
    };
    if rc != 0 {
        if let Some(raw) = raw_output {
            if let Ok(value) = serde_json::from_str::<Value>(&raw) {
                if let Some(message) = value.get("error").and_then(Value::as_str) {
                    return Err(message.to_string());
                }
            }
            if !raw.is_empty() {
                return Err(raw);
            }
        }
        let message = unsafe { owned_text(last_error()) };
        return Err(if message.is_empty() {
            format!("backend infer failed with code {rc}")
        } else {
            message
        });
    }
    let raw = raw_output.ok_or_else(|| "backend returned a null result".to_string())?;
    let value: Value = serde_json::from_str(&raw)
        .map_err(|error| format!("backend returned invalid JSON: {error}"))?;
    if value.get("ok").and_then(Value::as_bool) == Some(false) {
        let message = value
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("backend reported ok=false");
        return Err(message.to_string());
    }
    Ok(value)
}

impl Drop for NativeSession {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.library.destroy)(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(id: &str) -> ComputeUnitSpec {
        ComputeUnitSpec {
            id: id.to_string(),
            placement: Placement::default(),
            native_config: json!({}),
            estimated_bytes: None,
        }
    }

    fn step(id: &str, unit: &str, depends_on: &[&str]) -> StepSpec {
        StepSpec {
            id: id.to_string(),
            unit: unit.to_string(),
            action: "infer".to_string(),
            depends_on: depends_on.iter().map(|value| value.to_string()).collect(),
            native_input: Some(json!({})),
            input_binding: None,
        }
    }

    fn model(backend: BackendId, units: Vec<ComputeUnitSpec>, steps: Vec<StepSpec>) -> ModelPlan {
        ModelPlan {
            model_id: "test-model".to_string(),
            backend,
            units,
            steps,
        }
    }

    #[test]
    fn backend_ids_round_trip() {
        for &id in BackendId::ALL {
            assert_eq!(BackendId::parse(id.label()), Some(id));
            assert_eq!(id.module_dir().parse::<BackendId>().unwrap(), id);
        }
        assert_eq!(BackendId::parse("diffusion"), Some(BackendId::Diffusion));
        assert_eq!(BackendId::parse("onnx"), Some(BackendId::Onnx));
        assert_eq!(BackendId::parse("unknown"), None);
    }

    #[test]
    fn model_plan_requires_unique_units_and_valid_step_references() {
        assert!(validate_model_plan(&model(
            BackendId::Llama,
            vec![],
            vec![step("infer", "native", &[])]
        ))
        .is_err());
        let duplicate_units = model(
            BackendId::Llama,
            vec![unit("a"), unit("a")],
            vec![step("infer", "a", &[])],
        );
        assert!(matches!(
            validate_model_plan(&duplicate_units),
            Err(ControlError::UnsupportedControl { .. })
        ));
        let single = model(
            BackendId::Llama,
            vec![unit("a")],
            vec![step("infer", "missing", &[])],
        );
        assert!(validate_model_plan(&single).is_err());
        let bad_dependency = model(
            BackendId::Llama,
            vec![unit("a")],
            vec![step("infer", "a", &["missing"])],
        );
        assert!(validate_model_plan(&bad_dependency).is_err());
    }

    #[test]
    fn model_plan_topologically_orders_steps_and_rejects_cycles() {
        let plan = model(
            BackendId::Onnx,
            vec![unit("a"), unit("b")],
            vec![step("second", "b", &["first"]), step("first", "a", &[])],
        );
        assert_eq!(validate_model_plan(&plan).unwrap(), vec!["first", "second"]);
        let cycle = model(
            BackendId::Onnx,
            vec![unit("a"), unit("b")],
            vec![
                step("first", "a", &["second"]),
                step("second", "b", &["first"]),
            ],
        );
        assert!(validate_model_plan(&cycle).is_err());
    }

    #[test]
    fn multi_unit_plan_uses_backend_capability_flag() {
        let units = vec![unit("encoder"), unit("transformer")];
        let steps = vec![
            step("infer", "encoder", &[]),
            step("generate", "transformer", &[]),
        ];
        let llama_plan = model(BackendId::Llama, units.clone(), steps.clone());
        assert!(matches!(
            validate_model_plan(&llama_plan),
            Err(ControlError::UnsupportedControl { .. })
        ));
        let onnx_plan = model(BackendId::Onnx, units, steps);
        assert_eq!(
            validate_model_plan(&onnx_plan).unwrap(),
            vec!["infer", "generate"]
        );
    }

    #[test]
    fn unit_placement_is_validated_before_native_load() {
        let device = |index: u32| DeviceRef::new("cuda", index);
        let mut unit_a = unit("a");
        unit_a.placement = Placement {
            devices: vec![device(0), device(1)],
            shard: Some(ShardPlan {
                mode: ShardMode::Layer,
                tensor_split: vec![0.5, 0.5],
                main_device: Some(0),
                native: Value::Null,
            }),
        };
        let plan = model(
            BackendId::Llama,
            vec![unit_a.clone()],
            vec![step("infer", "a", &[])],
        );
        assert_eq!(validate_model_plan(&plan).unwrap(), vec!["infer"]);
        let unsupported = model(
            BackendId::Audio,
            vec![unit_a],
            vec![step("infer", "a", &[])],
        );
        assert!(matches!(
            validate_model_plan(&unsupported),
            Err(ControlError::UnsupportedControl { .. })
        ));
    }

    #[test]
    fn unknown_action_is_reported_as_unsupported() {
        let mut bad = step("generate", "a", &[]);
        bad.action = "generate".to_string();
        let plan = model(BackendId::Llama, vec![unit("a")], vec![bad]);
        assert!(matches!(
            validate_model_plan(&plan),
            Err(ControlError::UnsupportedControl { .. })
        ));
    }

    #[test]
    fn unit_control_capabilities_cover_all_six_backends_explicitly() {
        for (backend, multi_unit) in [
            (BackendId::Llama, false),
            (BackendId::Diffusion, true),
            (BackendId::Audio, false),
            (BackendId::Whisper, false),
            (BackendId::Vision, false),
            (BackendId::Onnx, true),
        ] {
            let caps = adapter(backend).capabilities();
            assert_eq!(caps.unit_control, multi_unit, "{backend}");
            assert_eq!(caps.unit_actions, vec!["infer".to_string()], "{backend}");
            let plan = model(
                backend,
                vec![unit("first"), unit("second")],
                vec![step("one", "first", &[]), step("two", "second", &[])],
            );
            match validate_model_plan(&plan) {
                Ok(order) if multi_unit => assert_eq!(order, ["one", "two"]),
                Err(ControlError::UnsupportedControl { .. }) if !multi_unit => {}
                result => panic!("{backend}: unexpected validation result {result:?}"),
            }
        }
    }

    #[test]
    fn input_binding_resolves_previous_step_outputs() {
        let outputs = HashMap::from([(
            "features".to_string(),
            json!({"outputs": [{"name": "t", "shape": [1, 2], "values": [1.0, 2.0]}]}),
        )]);
        let template = json!({
            "input_name": "$features.outputs.0.name",
            "shape": "$features.outputs.0.shape",
            "data": "$features.outputs.0.values"
        });
        let resolved = resolve_input_binding(&template, &outputs).unwrap();
        assert_eq!(resolved["input_name"], "t");
        assert_eq!(resolved["shape"], json!([1, 2]));
        assert_eq!(resolved["data"], json!([1.0, 2.0]));
        assert!(resolve_input_binding(&json!("$missing.outputs"), &outputs).is_err());
    }
}
